use super::{Arena, Loss, Optimizer, TrainingModel, TrainingState, training_stages};
use crate::{Device, Error, Result, Submission, Tensor, plan::Replay, tensor::Staging};
use std::ops::Range;

/// A fixed-shape trainer with a pinned dataset and independent model state, covering
/// every model, loss and optimizer combination the streaming path supports.
/// The device cursor resumes at `updates % batches_per_epoch` in the supplied partition.
pub struct ResidentTraining {
    replay: Replay,
    arena: Tensor,
    control: Tensor,
    status_slot: Staging,
    dims: [usize; 4],
    model: TrainingModel,
    loss: Loss,
    optimizer: Optimizer,
    parameters: usize,
    moments_start: usize,
    trainable: usize,
    scheduled: u32,
}

/// Cumulative progress. A rejection freezes training at the last accepted step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentState {
    /// Updates accepted so far, including any completed before `bind`.
    pub accepted_steps: u32,
    /// First step whose loss, gradient or update was non-finite; `None` while finite.
    pub first_rejected_step: Option<u32>,
}

impl ResidentTraining {
    /// Updates per recorded block; a window is whole blocks plus one optional tail.
    pub const BLOCK_SIZE: u32 = 32;
    /// Maximum updates in one submitted window.
    pub const MAX_WINDOW: u32 = 10_000;
    const MAX_BLOCKS: usize = Self::MAX_WINDOW.div_ceil(Self::BLOCK_SIZE) as usize;

    /// Upload the initial model and bind an immutable training partition.
    /// Record the reusable block. No training is submitted by this call.
    pub fn bind(
        device: &Device,
        initial: &TrainingState,
        input: &Tensor,
        target: &Tensor,
        partition: Range<usize>,
        learning_rate: f32,
    ) -> Result<Self> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(Error::InvalidTraining(
                "learning rate must be finite and positive",
            ));
        }
        initial.validate()?;
        input.on(&device.0)?;
        target.on(&device.0)?;
        let (rows, cols) = input.shape().matrix()?;
        if cols != initial.inputs {
            return Err(Error::Shape(
                "resident dataset does not match training dimensions",
            ));
        }
        let target_matches = match initial.loss {
            Loss::Mse => target.shape().as_ref() == [rows, initial.outputs],
            Loss::CrossEntropy => target.shape().as_ref() == [rows],
        };
        if !target_matches {
            return Err(Error::Shape(
                "resident target does not match the configured loss",
            ));
        }
        if partition.is_empty() || partition.end > rows {
            return Err(Error::InvalidTraining(
                "resident partition must be nonempty and in bounds",
            ));
        }
        input.input_ready()?;
        target.input_ready()?;
        let dims = [
            initial.batch_size,
            initial.inputs,
            initial.hidden,
            initial.outputs,
        ];
        let [batch, inputs, hidden, outputs] = dims;
        let layout = Arena::layout(
            device,
            initial.model,
            batch,
            inputs,
            hidden,
            outputs,
            initial.optimizer,
        )?;
        let arena = layout.upload(device, &initial.parameters, Some(initial))?;
        // Two exact 16-bit lanes per counter avoid rounding and FP32 denormal handling.
        let step = initial.updates;
        let control = device.upload([4], &[(step & 0xffff) as f32, (step >> 16) as f32, 0., 0.])?;
        let status_slot = Staging::new(device, control.shape().bytes())?;
        let stages = training_stages(
            &arena,
            &layout,
            dims,
            initial.model,
            initial.loss,
            initial.optimizer,
            true,
        );
        let dynamic = [
            partition.start as u32,
            partition.len() as u32,
            0,
            partition.len().div_ceil(batch) as u32,
            learning_rate.to_bits(),
            0,
            0,
            2, // Resident replay: rows and bias correction come from the device.
            0,
            0,
        ];
        let replay = Replay::new(input, target, &control, stages, dynamic, Self::BLOCK_SIZE)?;
        Ok(Self {
            replay,
            arena,
            control,
            status_slot,
            dims,
            model: initial.model,
            loss: initial.loss,
            optimizer: initial.optimizer,
            parameters: layout.parameters,
            moments_start: layout.moments_start,
            trainable: layout.trainable,
            scheduled: step,
        })
    }

    fn window_end(&self, steps: u32) -> Result<u32> {
        if steps == 0 || steps > Self::MAX_WINDOW {
            return Err(Error::InvalidTraining(
                "resident window must contain 1 to 10000 updates",
            ));
        }
        self.scheduled
            .checked_add(steps)
            .ok_or(Error::ResourceLimit("training step counter exhausted"))
    }

    /// Prepare the optional tail outside the measured window. At most one
    /// tail variant is cached; replacing it while a submission is live is Busy.
    pub fn prepare_steps(&mut self, steps: u32) -> Result<()> {
        self.window_end(steps)?;
        self.replay.prepare_tail(steps % Self::BLOCK_SIZE)
    }

    /// Queue a prepared window, returning a completion-only ticket.
    /// The trainer retains the work if the ticket is dropped early.
    pub fn submit_steps(&mut self, steps: u32) -> Result<Submission> {
        let end = self.window_end(steps)?;
        let ticket = self.replay.submit::<{ ResidentTraining::MAX_BLOCKS }>(
            (steps / Self::BLOCK_SIZE) as usize,
            steps % Self::BLOCK_SIZE,
        )?;
        self.scheduled = end;
        Ok(ticket)
    }

    /// Read the 16-byte control record. This is separate from completion.
    pub fn status(&mut self) -> Result<ResidentState> {
        self.replay.wait()?;
        let mut words = [0.; 4];
        self.status_slot.read(&self.control, 0, &mut words)?;
        let accepted = words[0] as u32 | ((words[1] as u32) << 16);
        let rejected = words[2] as u32 | ((words[3] as u32) << 16);
        Ok(ResidentState {
            accepted_steps: accepted,
            first_rejected_step: (rejected != 0).then_some(rejected),
        })
    }

    /// Export completed parameters and update count in the existing checkpoint format.
    /// A rejected update makes the export fail.
    pub fn training_state(&mut self) -> Result<TrainingState> {
        let status = self.status()?;
        if let Some(step) = status.first_rejected_step {
            return Err(Error::NonFiniteTraining { step });
        }
        if status.accepted_steps != self.scheduled {
            return Err(Error::InvalidTraining(
                "resident window did not finish all scheduled updates",
            ));
        }
        let [batch_size, inputs, hidden, outputs] = self.dims;
        let parameters = self.arena.download_range(0..self.parameters)?;
        let (first_moments, second_moments) = if matches!(self.optimizer, Optimizer::AdamW(_)) {
            let middle = self.moments_start + self.trainable;
            (
                self.arena.download_range(self.moments_start..middle)?,
                self.arena.download_range(middle..middle + self.trainable)?,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(TrainingState {
            model: self.model,
            batch_size,
            inputs,
            hidden,
            outputs,
            loss: self.loss,
            optimizer: self.optimizer,
            parameters,
            first_moments,
            second_moments,
            updates: status.accepted_steps,
        })
    }
}
