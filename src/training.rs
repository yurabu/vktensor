use crate::{
    Device, Error, Result, Shape, Submission, Tensor,
    plan::{Dispatch, Work},
};

#[cfg(test)]
mod tests;

mod resident;
pub use resident::{ResidentState, ResidentTraining};

/// Minimum effective width (`softplus(raw) + WIDTH_FLOOR`) for trainable RBFs.
pub const WIDTH_FLOOR: f32 = 1e-4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// The model a training plan fits.
pub enum TrainingModel {
    /// One-hidden-layer MLP with ReLU.
    Mlp,
    /// Gaussian RBF with frozen centers and widths; only the head trains.
    FixedRbf,
    /// Gaussian RBF with trainable centers and widths plus the head.
    TrainableRbf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    /// Mean squared error over the valid rows and all output columns.
    Mse,
    /// Multiclass cross-entropy over valid rows; predictions remain raw logits.
    CrossEntropy,
}

#[derive(Clone, Copy, Debug, PartialEq)]
/// The update rule. SGD has no persistent state; AdamW keeps two moments per
/// trainable parameter on the GPU.
pub enum Optimizer {
    /// Stochastic gradient descent with a fixed learning rate.
    Sgd,
    /// Adam with decoupled weight decay (see [`AdamW`]).
    AdamW(AdamW),
}

#[derive(Clone, Copy, Debug, PartialEq)]
/// AdamW hyperparameters. `decay` applies only to linear weight matrices, not
/// to biases, centers or widths.
pub struct AdamW {
    /// First-moment exponential decay rate.
    pub beta1: f32,
    /// Second-moment exponential decay rate.
    pub beta2: f32,
    /// Numerical stabilizer added to the second-moment denominator.
    pub epsilon: f32,
    /// Decoupled decay for linear weight matrices only.
    pub decay: f32,
}

impl Default for AdamW {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            decay: 0.01,
        }
    }
}

/// Validated, resident unsigned class indices. Only the device can construct these.
pub struct ClassTargets {
    pub(crate) classes: usize,
    pub(crate) tensor: Tensor,
}

impl Device {
    pub fn upload_class_targets(&self, classes: usize, labels: &[u32]) -> Result<ClassTargets> {
        if !(2..=u32::MAX as usize).contains(&classes)
            || labels.iter().any(|&label| label as usize >= classes)
        {
            return Err(Error::InvalidTraining(
                "class indices must be in range for at least two classes",
            ));
        }
        // The transfer copies bits unchanged; the shader reads this binding as uint.
        let bits: Vec<_> = labels.iter().copied().map(f32::from_bits).collect();
        Ok(ClassTargets {
            classes,
            tensor: self.upload([labels.len()], &bits)?,
        })
    }
}
/// Complete host-side training state: configuration, packed parameters,
/// optimizer moments and the accepted update count. Produced by
/// [`TrainingPlan::state`] and consumed by [`TrainingPlan::from_state`] and
/// checkpoints.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingState {
    /// Model layout.
    pub model: TrainingModel,
    /// Fixed batch size the plan was compiled for.
    pub batch_size: usize,
    /// Feature count `D`.
    pub inputs: usize,
    /// Hidden unit (center) count `H`.
    pub hidden: usize,
    /// Output count `O`.
    pub outputs: usize,
    /// Loss function.
    pub loss: Loss,
    /// Optimizer and its hyperparameters.
    pub optimizer: Optimizer,
    /// Packed model parameters.
    pub parameters: Vec<f32>,
    /// In packed trainable-parameter order; empty for SGD.
    pub first_moments: Vec<f32>,
    /// In packed trainable-parameter order; empty for SGD.
    pub second_moments: Vec<f32>,
    /// Number of accepted updates; a rejected update does not advance it.
    pub updates: u32,
}

impl TrainingState {
    /// Check parameter counts, moment layout and finiteness. Returns
    /// [`crate::Error::InvalidTraining`] on any mismatch.
    pub fn validate(&self) -> Result<()> {
        let (count, trainable) = validate_model(
            self.model,
            self.batch_size,
            self.inputs,
            self.hidden,
            self.outputs,
            &self.parameters,
            self.loss,
            self.optimizer,
        )?;
        debug_assert_eq!(count, self.parameters.len());
        let expected = if matches!(self.optimizer, Optimizer::AdamW(_)) {
            trainable
        } else {
            0
        };
        if self.first_moments.len() != expected
            || self.second_moments.len() != expected
            || self.first_moments.iter().any(|v| !v.is_finite())
            || self
                .second_moments
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
            || (self.updates == 0
                && self
                    .first_moments
                    .iter()
                    .chain(&self.second_moments)
                    .any(|&v| v != 0.))
        {
            return Err(Error::InvalidTraining(
                "invalid checkpoint optimizer moments",
            ));
        }
        Ok(())
    }
}

fn sum(sizes: &[usize]) -> Result<usize> {
    sizes.iter().try_fold(0usize, |total, size| {
        total
            .checked_add(*size)
            .ok_or(Error::ResourceLimit("training arena size overflows"))
    })
}

pub(crate) struct Arena {
    pub(crate) shape: Shape,
    pub(crate) parameters: usize,
    pub(crate) trainable: usize,
    moments_start: usize,
    gradient_rows: usize,
    gradient_cols: usize,
}

impl Arena {
    pub(crate) fn layout(
        device: &Device,
        model: TrainingModel,
        batch: usize,
        inputs: usize,
        hidden: usize,
        outputs: usize,
        optimizer: Optimizer,
    ) -> Result<Self> {
        let (parameters, trainable) = counts(model, inputs, hidden, outputs)?;
        let x = Shape::new(&[batch, inputs])?.len();
        let y = Shape::new(&[batch, outputs])?.len();
        let features = Shape::new(&[batch, hidden])?.len();
        let moments_start = sum(&[parameters, parameters, 2, x, y, features, y, features])?;
        let len = match optimizer {
            Optimizer::Sgd => moments_start,
            Optimizer::AdamW(_) => sum(&[
                moments_start,
                trainable,
                trainable,
                trainable,
                trainable,
                trainable,
            ])?,
        };
        let shape = Shape::new(&[len])?;
        if shape.bytes() > u64::from(device.0.limits.max_storage_buffer_range)
            || shape.bytes() > device.0.max_buffer_size
            || shape.bytes() > device.0.max_allocation_size
        {
            return Err(Error::ResourceLimit(
                "training arena exceeds Vulkan storage limits",
            ));
        }
        let gradient_cols = parameters.min(256);
        let gradient_rows = parameters.div_ceil(gradient_cols);
        let limits = device.0.limits.max_compute_work_group_count;
        let tile = crate::device::TILE as usize;
        if inputs
            .max(hidden)
            .max(outputs)
            .max(gradient_cols)
            .div_ceil(tile)
            > limits[0] as usize
            || batch.max(gradient_rows).div_ceil(tile) > limits[1] as usize
        {
            return Err(Error::ResourceLimit(
                "dispatch exceeds maxComputeWorkGroupCount",
            ));
        }
        Ok(Self {
            shape,
            parameters,
            trainable,
            moments_start,
            gradient_rows,
            gradient_cols,
        })
    }

    fn upload(
        &self,
        device: &Device,
        parameters: &[f32],
        state: Option<&TrainingState>,
    ) -> Result<Tensor> {
        let mut initial = vec![0.; self.shape.len()];
        initial[..self.parameters].copy_from_slice(parameters);
        if let Some(state) = state.filter(|s| matches!(s.optimizer, Optimizer::AdamW(_))) {
            let middle = self.moments_start + self.trainable;
            initial[self.moments_start..middle].copy_from_slice(&state.first_moments);
            initial[middle..middle + self.trainable].copy_from_slice(&state.second_moments);
        }
        device.upload(self.shape, &initial)
    }
}

fn training_stages(
    arena: &Tensor,
    layout: &Arena,
    [batch, inputs, hidden, outputs]: [usize; 4],
    model: TrainingModel,
    loss: Loss,
    optimizer: Optimizer,
    resident: bool,
) -> Vec<Dispatch> {
    let adam = match optimizer {
        Optimizer::Sgd => None,
        Optimizer::AdamW(a) => Some(a),
    };
    let values = adam
        .map(|a| [a.beta1, a.beta2, a.epsilon, a.decay].map(f32::to_bits))
        .unwrap_or([0; 4]);
    let stage = |op, rows, cols| {
        Dispatch::training(
            rows,
            cols,
            [
                op,
                inputs as u32,
                hidden as u32,
                outputs as u32,
                batch as u32,
                match model {
                    TrainingModel::Mlp => 0,
                    TrainingModel::FixedRbf => 1,
                    TrainingModel::TrainableRbf => 2,
                },
                u32::from(loss == Loss::CrossEntropy),
                u32::from(adam.is_some()),
                values[0],
                values[1],
                values[2],
                values[3],
            ],
            arena,
            resident,
        )
    };
    let mut stages = vec![
        stage(0, batch, inputs.max(outputs)),
        stage(1, batch, hidden),
        stage(2, batch, outputs),
    ];
    if loss == Loss::CrossEntropy {
        stages.push(stage(7, batch, 1));
    }
    if model != TrainingModel::FixedRbf {
        stages.push(stage(3, batch, hidden));
    }
    let (rows, cols) = (layout.gradient_rows, layout.gradient_cols);
    stages.push(stage(4, rows, cols));
    if adam.is_some() {
        stages.push(stage(8, rows, cols));
    }
    stages.extend([stage(5, 1, 1), stage(6, rows, cols)]);
    if resident {
        stages.push(stage(9, 1, 1));
    }
    stages
}

fn counts(
    model: TrainingModel,
    inputs: usize,
    hidden: usize,
    outputs: usize,
) -> Result<(usize, usize)> {
    let prefix = sum(&[Shape::new(&[inputs, hidden])?.len(), hidden])?;
    let head = sum(&[Shape::new(&[hidden, outputs])?.len(), outputs])?;
    let count = sum(&[prefix, head])?;
    Shape::new(&[count])?;
    Ok((
        count,
        if model == TrainingModel::FixedRbf {
            head
        } else {
            count
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn validate_model(
    model: TrainingModel,
    batch_size: usize,
    inputs: usize,
    hidden: usize,
    outputs: usize,
    parameters: &[f32],
    loss: Loss,
    optimizer: Optimizer,
) -> Result<(usize, usize)> {
    Shape::new(&[batch_size, inputs])?;
    Shape::new(&[batch_size, outputs])?;
    Shape::new(&[batch_size, hidden])?;
    let (count, trainable) = counts(model, inputs, hidden, outputs)?;
    if parameters.len() != count {
        return Err(Error::Shape(
            "packed training parameter count does not match model dimensions",
        ));
    }
    if parameters.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidTraining("parameters must be finite"));
    }
    if loss == Loss::CrossEntropy && outputs < 2 {
        return Err(Error::InvalidTraining(
            "classification requires at least two classes",
        ));
    }
    if let Optimizer::AdamW(a) = optimizer
        && (!(0. ..1.).contains(&a.beta1)
            || !(0. ..1.).contains(&a.beta2)
            || !a.epsilon.is_finite()
            || a.epsilon <= 0.
            || !a.decay.is_finite()
            || a.decay < 0.)
    {
        return Err(Error::InvalidTraining("invalid AdamW hyperparameters"));
    }
    if model == TrainingModel::FixedRbf {
        let weights = inputs * hidden;
        let prefix = weights + hidden;
        for (index, &sigma) in parameters[weights..prefix].iter().enumerate() {
            let inverse = (0.5 / f64::from(sigma).powi(2)) as f32;
            if sigma <= 0.0 || inverse <= 0.0 || !inverse.is_finite() {
                return Err(Error::InvalidWidth { index });
            }
        }
    }
    Ok((count, trainable))
}

/// Gather `valid` rows from a resident dataset, wrapping at its end.
/// Row `i` is `(start + i * stride) % dataset_rows`.
#[derive(Clone, Copy, Debug)]
pub struct Batch {
    /// First row of the resident dataset to visit.
    pub start: usize,
    /// Row advance between visits; 1 visits consecutive rows.
    pub stride: usize,
    /// Rows to use; rows past the dataset end wrap around.
    pub valid: usize,
}

/// A compiled, fixed-batch training and prediction plan. Parameters,
/// gradients and optimizer moments live in one device arena; `step` submits
/// one update and `predict` evaluates without updating.
pub struct TrainingPlan {
    work: Work,
    arena: Tensor,
    batch_size: usize,
    inputs: usize,
    hidden: usize,
    outputs: usize,
    model: TrainingModel,
    loss: Loss,
    optimizer: Optimizer,
    moments_start: usize,
    parameter_count: usize,
    trainable_count: usize,
    iterations: u32,
}

impl TrainingPlan {
    pub(crate) fn enable_timing(&mut self) -> Result<()> {
        self.work.enable_timing()
    }

    pub(crate) fn elapsed(&self) -> Result<Option<Vec<f64>>> {
        self.work.elapsed()
    }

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
        Self::with_options(
            device,
            model,
            batch_size,
            inputs,
            hidden,
            outputs,
            parameters,
            Loss::Mse,
            Optimizer::Sgd,
        )
    }

    /// Compile with an explicit loss and optimizer, using the same parameter
    /// layout as [`Self::new`]. AdamW starts with zero moments.
    #[allow(clippy::too_many_arguments)]
    pub fn with_options(
        device: &Device,
        model: TrainingModel,
        batch_size: usize,
        inputs: usize,
        hidden: usize,
        outputs: usize,
        parameters: &[f32],
        loss: Loss,
        optimizer: Optimizer,
    ) -> Result<Self> {
        Self::build(
            device, model, batch_size, inputs, hidden, outputs, parameters, loss, optimizer, None,
        )
    }

    /// Recreate a plan from validated parameters and optimizer state.
    pub fn from_state(device: &Device, state: &TrainingState) -> Result<Self> {
        state.validate()?;
        Self::build(
            device,
            state.model,
            state.batch_size,
            state.inputs,
            state.hidden,
            state.outputs,
            &state.parameters,
            state.loss,
            state.optimizer,
            Some(state),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        device: &Device,
        model: TrainingModel,
        batch_size: usize,
        inputs: usize,
        hidden: usize,
        outputs: usize,
        parameters: &[f32],
        loss: Loss,
        optimizer: Optimizer,
        state: Option<&TrainingState>,
    ) -> Result<Self> {
        let (parameter_count, trainable_count) = validate_model(
            model, batch_size, inputs, hidden, outputs, parameters, loss, optimizer,
        )?;
        let layout = Arena::layout(
            device, model, batch_size, inputs, hidden, outputs, optimizer,
        )?;
        let arena = layout.upload(device, parameters, state)?;
        let stages = training_stages(
            &arena,
            &layout,
            [batch_size, inputs, hidden, outputs],
            model,
            loss,
            optimizer,
            false,
        );
        Ok(Self {
            work: Work::new(device, None, stages)?,
            arena,
            batch_size,
            inputs,
            hidden,
            outputs,
            model,
            loss,
            optimizer,
            moments_start: layout.moments_start,
            parameter_count,
            trainable_count,
            iterations: state.map_or(0, |s| s.updates),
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
        self.arena.shape().bytes() - 2 * self.gradient_bytes() - self.optimizer_bytes()
    }

    /// Logical bytes used by persistent optimizer moments, excluding scratch.
    pub fn optimizer_bytes(&self) -> u64 {
        if matches!(self.optimizer, Optimizer::AdamW(_)) {
            self.trainable_count as u64 * 8
        } else {
            0
        }
    }

    /// Submit one regression update. `loss` is a `[1]` destination for the pre-update MSE.
    /// Use [`Self::check_finite`] at an explicit reporting boundary to detect rejected updates.
    pub fn step(
        &mut self,
        input: &Tensor,
        targets: &Tensor,
        batch: Batch,
        learning_rate: f32,
        loss: &mut Tensor,
    ) -> Result<Submission> {
        if self.loss != Loss::Mse {
            return Err(Error::InvalidTraining(
                "cross-entropy requires class index targets",
            ));
        }
        let (rows, cols) = input.shape().matrix()?;
        if cols != self.inputs
            || targets.shape().as_ref() != [rows, self.outputs]
            || loss.shape().as_ref() != [1]
        {
            return Err(Error::Shape(
                "training inputs, targets or loss do not match the plan",
            ));
        }
        self.update(input, targets, batch, learning_rate, loss, rows)
    }

    /// Submit one classification update with a `[1]` destination for the pre-update loss.
    pub fn step_classes(
        &mut self,
        input: &Tensor,
        targets: &ClassTargets,
        batch: Batch,
        learning_rate: f32,
        loss: &mut Tensor,
    ) -> Result<Submission> {
        if self.loss != Loss::CrossEntropy || targets.classes != self.outputs {
            return Err(Error::InvalidTraining(
                "class targets do not match the compiled classification loss",
            ));
        }
        let (rows, cols) = input.shape().matrix()?;
        if cols != self.inputs
            || targets.tensor.shape().as_ref() != [rows]
            || loss.shape().as_ref() != [1]
        {
            return Err(Error::Shape(
                "classification inputs, class targets or loss do not match the plan",
            ));
        }
        self.update(input, &targets.tensor, batch, learning_rate, loss, rows)
    }

    fn update(
        &mut self,
        input: &Tensor,
        targets: &Tensor,
        batch: Batch,
        learning_rate: f32,
        loss: &mut Tensor,
        rows: usize,
    ) -> Result<Submission> {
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
        let correction = |beta: f32| (1.0 - f64::from(beta).powf(f64::from(step))) as f32;
        let corrections = match self.optimizer {
            Optimizer::Sgd => [0; 2],
            Optimizer::AdamW(a) => [correction(a.beta1).to_bits(), correction(a.beta2).to_bits()],
        };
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
                corrections[0],
                corrections[1],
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
            [start as u32, 1, rows as u32, valid as u32, 0, 0, 0, 0, 0, 0],
        )
    }

    /// Read the first rejected step, if any. Once a step fails, the plan freezes
    /// its parameters; later submissions cannot change the last finite state.
    pub fn check_finite(&self) -> Result<()> {
        self.work.wait()?;
        let status = 2 * self.parameter_count;
        let words = self.arena.download_range(status..status + 2)?;
        Self::check_status(&words)
    }

    pub(crate) fn check_with_staging(&self, staging: &mut crate::tensor::Staging) -> Result<()> {
        self.work.wait()?;
        let mut words = [0.0; 2];
        staging.read(&self.arena, 2 * self.parameter_count, &mut words)?;
        Self::check_status(&words)
    }

    fn check_status(words: &[f32]) -> Result<()> {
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

    /// Wait for pending work and download a completed, finite training state.
    pub fn state(&self) -> Result<TrainingState> {
        let parameters = self.parameters()?;
        let (first_moments, second_moments) = if self.optimizer_bytes() != 0 {
            let middle = self.moments_start + self.trainable_count;
            (
                self.arena.download_range(self.moments_start..middle)?,
                self.arena
                    .download_range(middle..middle + self.trainable_count)?,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(TrainingState {
            model: self.model,
            batch_size: self.batch_size,
            inputs: self.inputs,
            hidden: self.hidden,
            outputs: self.outputs,
            loss: self.loss,
            optimizer: self.optimizer,
            parameters,
            first_moments,
            second_moments,
            updates: self.iterations,
        })
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}
