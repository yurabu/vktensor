use crate::{
    Device, Error, Result, Shape, Submission, Tensor,
    plan::{Dispatch, Work},
};

#[cfg(test)]
mod tests;

/// Minimum effective width (`softplus(raw) + WIDTH_FLOOR`) for trainable RBFs.
pub const WIDTH_FLOOR: f32 = 1e-4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainingModel {
    Mlp,
    FixedRbf,
    TrainableRbf,
}

/// Gather `valid` rows from a resident dataset, wrapping at its end.
/// Row `i` is `(start + i * stride) % dataset_rows`.
#[derive(Clone, Copy, Debug)]
pub struct Batch {
    pub start: usize,
    pub stride: usize,
    pub valid: usize,
}

pub struct TrainingPlan {
    work: Work,
    arena: Tensor,
    batch_size: usize,
    inputs: usize,
    outputs: usize,
    parameter_count: usize,
    trainable_count: usize,
    iterations: u32,
}

impl TrainingPlan {
    /// Compile one fixed-shape training and prediction plan.
    ///
    /// Parameters are packed as hidden weights `[D,H]` and bias `[H]` for
    /// MLP, or centers `[H,D]` and widths `[H]` for RBF, then head weights
    /// `[H,O]` and bias `[O]`. Trainable RBF accepts *raw* widths.
    pub fn new(
        device: &Device,
        model: TrainingModel,
        batch_size: usize,
        inputs: usize,
        hidden: usize,
        outputs: usize,
        parameters: &[f32],
    ) -> Result<Self> {
        let hidden_weights = Shape::new(&[inputs, hidden])?.len();
        let head_weights = Shape::new(&[hidden, outputs])?.len();
        let x = Shape::new(&[batch_size, inputs])?.len();
        let y = Shape::new(&[batch_size, outputs])?.len();
        let features = Shape::new(&[batch_size, hidden])?.len();
        let sum = |sizes: &[usize]| {
            sizes.iter().try_fold(0usize, |total, size| {
                total
                    .checked_add(*size)
                    .ok_or(Error::ResourceLimit("training arena size overflows"))
            })
        };
        let prefix = sum(&[hidden_weights, hidden])?;
        let parameter_count = sum(&[prefix, head_weights, outputs])?;
        let arena_len = sum(&[
            parameter_count,
            parameter_count,
            2,
            x,
            y,
            features,
            y,
            features,
        ])?;
        let arena_shape = Shape::new(&[arena_len])?;
        if parameters.len() != parameter_count {
            return Err(Error::Shape(
                "packed training parameter count does not match model dimensions",
            ));
        }
        if parameters.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidTraining("parameters must be finite"));
        }
        if model == TrainingModel::FixedRbf {
            for (index, &sigma) in parameters[hidden_weights..prefix].iter().enumerate() {
                let inverse = (0.5 / f64::from(sigma).powi(2)) as f32;
                if sigma <= 0.0 || inverse <= 0.0 || !inverse.is_finite() {
                    return Err(Error::InvalidWidth { index });
                }
            }
        }
        if arena_shape.bytes() > u64::from(device.0.limits.max_storage_buffer_range)
            || arena_shape.bytes() > device.0.max_buffer_size
            || arena_shape.bytes() > device.0.max_allocation_size
        {
            return Err(Error::ResourceLimit(
                "training arena exceeds Vulkan storage limits",
            ));
        }
        let mut initial = vec![0.0; arena_len];
        initial[..parameter_count].copy_from_slice(parameters);
        let arena = device.upload(arena_shape, &initial)?;
        let stage = |op, rows, cols| {
            Dispatch::training(
                rows,
                cols,
                [
                    op,
                    inputs as u32,
                    hidden as u32,
                    outputs as u32,
                    batch_size as u32,
                    match model {
                        TrainingModel::Mlp => 0,
                        TrainingModel::FixedRbf => 1,
                        TrainingModel::TrainableRbf => 2,
                    },
                ],
                &arena,
            )
        };
        let gradient_cols = parameter_count.min(256);
        let gradient_rows = parameter_count.div_ceil(gradient_cols);
        let mut stages = vec![
            stage(0, batch_size, inputs.max(outputs)),
            stage(1, batch_size, hidden),
            stage(2, batch_size, outputs),
        ];
        if model != TrainingModel::FixedRbf {
            stages.push(stage(3, batch_size, hidden));
        }
        stages.extend([
            stage(4, gradient_rows, gradient_cols),
            stage(5, 1, 1),
            stage(6, gradient_rows, gradient_cols),
        ]);
        Ok(Self {
            work: Work::new(device, None, stages)?,
            arena,
            batch_size,
            inputs,
            outputs,
            parameter_count,
            trainable_count: if model == TrainingModel::FixedRbf {
                parameter_count - prefix
            } else {
                parameter_count
            },
            iterations: 0,
        })
    }

    pub fn parameter_count(&self) -> usize {
        self.parameter_count
    }

    pub fn trainable_count(&self) -> usize {
        self.trainable_count
    }

    /// Logical bytes used by the dense gradient workspace, including frozen slots.
    pub fn gradient_bytes(&self) -> u64 {
        self.parameter_count as u64 * 4
    }

    /// Logical scratch bytes, excluding the dataset, parameters and gradients.
    pub fn scratch_bytes(&self) -> u64 {
        self.arena.shape().bytes() - 2 * self.gradient_bytes()
    }

    /// Submit one SGD update. `loss` is a `[1]` destination for the pre-update MSE.
    /// Use [`Self::check_finite`] at an explicit reporting boundary to detect rejected updates.
    pub fn step(
        &mut self,
        input: &Tensor,
        targets: &Tensor,
        batch: Batch,
        learning_rate: f32,
        loss: &mut Tensor,
    ) -> Result<Submission> {
        let (rows, cols) = input.shape().matrix()?;
        if cols != self.inputs
            || targets.shape().as_ref() != [rows, self.outputs]
            || loss.shape().as_ref() != [1]
        {
            return Err(Error::Shape(
                "training inputs, targets or loss do not match the plan",
            ));
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(Error::InvalidTraining(
                "learning rate must be finite and positive",
            ));
        }
        if batch.stride == 0
            || batch.start >= rows
            || batch.valid == 0
            || batch.valid > self.batch_size
            || batch.valid > rows / gcd(batch.stride, rows)
        {
            return Err(Error::InvalidTraining(
                "batch must address distinct resident rows and fit the plan",
            ));
        }
        let stride = batch.stride % rows;
        if stride as u64 * (batch.valid - 1) as u64 + batch.start as u64 > u64::from(u32::MAX) {
            return Err(Error::ResourceLimit("batch indexing exceeds 32 bits"));
        }
        let step = self
            .iterations
            .checked_add(1)
            .ok_or(Error::ResourceLimit("training step counter exhausted"))?;
        let submission = self.work.submit(
            input,
            Some(targets),
            loss,
            0..self.work.stage_count(),
            [
                batch.start as u32,
                stride as u32,
                rows as u32,
                batch.valid as u32,
                learning_rate.to_bits(),
                step & 0xffff,
                step >> 16,
                1,
            ],
        )?;
        self.iterations = step;
        Ok(submission)
    }

    /// Evaluate consecutive resident rows without updating the model. The output
    /// must be `[batch_size,O]`; any rows past `valid` are written as zero.
    pub fn predict(
        &self,
        input: &Tensor,
        start: usize,
        valid: usize,
        output: &mut Tensor,
    ) -> Result<Submission> {
        let (rows, cols) = input.shape().matrix()?;
        if cols != self.inputs || output.shape().as_ref() != [self.batch_size, self.outputs] {
            return Err(Error::Shape(
                "prediction input or output does not match the plan",
            ));
        }
        if valid == 0 || valid > self.batch_size || start >= rows || valid > rows - start {
            return Err(Error::InvalidTraining(
                "prediction must address a nonempty in-bounds batch",
            ));
        }
        self.work.submit(
            input,
            None,
            output,
            0..3,
            [start as u32, 1, rows as u32, valid as u32, 0, 0, 0, 0],
        )
    }

    /// Read the first rejected step, if any. Once a step fails, the plan freezes
    /// its parameters; later submissions cannot change the last finite state.
    pub fn check_finite(&self) -> Result<()> {
        self.work.wait()?;
        let status = 2 * self.parameter_count;
        let words = self.arena.download_range(status..status + 2)?;
        let step = words[0] as u32 | ((words[1] as u32) << 16);
        if step == 0 {
            Ok(())
        } else {
            Err(Error::NonFiniteTraining { step })
        }
    }

    /// Download the packed parameters for a checkpoint. Fails if training failed.
    pub fn parameters(&self) -> Result<Vec<f32>> {
        self.check_finite()?;
        self.arena.download_range(0..self.parameter_count)
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}
