//! `vktensor` is a Rust library for GPU-resident FP32 neural-network inference
//! and training. It drives Vulkan 1.3 compute through the `ash` bindings: one
//! compute queue, one shared timeline, fixed-shape plans over row-major tensors.
//!
//! # Capabilities
//!
//! - Inference: [`Mlp`] and [`RbfNet`] (Gaussian radial basis functions) compile
//!   to plans submitted with [`Plan::submit`] and completed via [`Submission::wait`].
//! - Training: [`TrainingPlan`] fits an MLP, a fixed-width RBF, or a trainable RBF
//!   with [`Loss::Mse`] or [`Loss::CrossEntropy`] and [`Optimizer::Sgd`] or
//!   [`Optimizer::AdamW`], keeping parameters and optimizer moments on the GPU.
//! - Datasets: [`dataset::Dataset`] reads CSV tables, UCI HIGGS and official MNIST
//!   IDX pairs with fitted normalization and repeatable splits.
//! - Workflow: [`workflow::Config::fit`] trains with per-epoch validation, early
//!   stopping, versioned checkpoints and resume; [`workflow::Config::evaluate`]
//!   scores a saved run; [`workflow::Predictor`] predicts from a checkpoint
//!   without the original dataset.
//! - Resident execution: [`ResidentTraining`] replays bounded windows of a pinned
//!   dataset with one queue submission per window.
//!
//! # Requirements
//!
//! A Vulkan 1.3 loader and a compute-capable device with timeline semaphores and
//! synchronization2. No display is required; a software device is accepted only
//! with [`DeviceOptions::allow_software`].
//!
//! # Stability
//!
//! The API is frozen at the M8 synchronization point. Everything re-exported from
//! the crate root, plus the public items in the [`checkpoint`], [`dataset`] and
//! [`workflow`] modules, is the stable surface: adding items is compatible;
//! changing or removing them requires a major version bump. Modules that are not
//! re-exported here are internal implementation and may change without notice.
//! The `1.0.0` version assignment, tag and publication are deferred.
//!
//! # Error contract
//!
//! Every fallible operation returns [`Result<T>`] and rejects invalid input with
//! an error instead of panicking. [`Error`] variants and when they are returned:
//!
//! - [`Error::Data`]: a dataset row, split, label or evaluation result is invalid.
//! - [`Error::Loader`]: the Vulkan loader is missing or fails to load.
//! - [`Error::Unsupported`]: no eligible device (Vulkan 1.3, compute queue,
//!   timeline semaphores, synchronization2) or the requested validation layer.
//! - [`Error::Shape`]: a tensor or plan dimension is invalid.
//! - [`Error::InvalidWidth`]: an RBF Gaussian width is non-finite or non-positive.
//! - [`Error::DeviceMismatch`]: tensors or plans from different devices combined.
//! - [`Error::ResourceLimit`]: a size, count or index overflows or exceeds a
//!   Vulkan limit, or the update/epoch counter is exhausted.
//! - [`Error::Busy`]: a pending upload, readback or submission still owns the
//!   buffer or slot; wait for its [`Submission`] first.
//! - [`Error::Uninitialized`]: a tensor from [`Device::empty`] is used before
//!   anything writes it.
//! - [`Error::InvalidTraining`]: a training configuration, batch, checkpoint or
//!   resume state does not match the plan, dataset, order or epoch budget.
//! - [`Error::NonFiniteTraining`]: a loss, gradient or update was non-finite; the
//!   plan froze at the last finite state and reports the first failing step.
//! - [`Error::Allocation`], [`Error::Submission`] and [`Error::Vulkan`]: the
//!   underlying Vulkan call failed. Out-of-resource allocation results map to
//!   [`Error::Allocation`]; other submission/timeline failures map to
//!   [`Error::Submission`]; everything else maps to [`Error::Vulkan`].
//! - [`Error::DeviceLost`]: the driver reported that the device was lost.

pub mod checkpoint;
pub mod dataset;
mod device;
mod initialization;
mod model;
mod plan;
mod random;
mod tensor;
mod training;
mod transfer;
pub mod workflow;

pub use device::{Counters, Device, DeviceInfo, DeviceOptions};
pub use model::{GaussianRbf, Linear, Mlp, RbfNet};
pub use plan::{Plan, Submission};
pub use tensor::{Shape, Tensor};
pub use training::{
    AdamW, Batch, ClassTargets, Loss, Optimizer, ResidentState, ResidentTraining, TrainingModel,
    TrainingPlan, TrainingState, WIDTH_FLOOR,
};

use ash::vk;
use std::{error, fmt};

/// The crate result type: `Ok` carries the value, `Err` an [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    /// A dataset, split, label or evaluation result is invalid.
    Data(String),
    /// The Vulkan loader is missing or failed to load.
    Loader(String),
    /// No eligible device or required Vulkan layer.
    Unsupported(String),
    /// A tensor or plan dimension is invalid.
    Shape(&'static str),
    /// An RBF Gaussian width is non-finite or non-positive.
    InvalidWidth {
        /// Zero-based index of the offending width.
        index: usize,
    },
    /// Tensors or plans from different devices were combined.
    DeviceMismatch,
    /// A size, count or index overflows or exceeds a Vulkan limit.
    ResourceLimit(&'static str),
    /// A pending upload, readback or submission still owns the buffer or slot.
    Busy,
    /// A tensor from [`Device::empty`] was used before anything wrote it.
    Uninitialized,
    /// A training configuration, batch, checkpoint or resume state is invalid.
    InvalidTraining(&'static str),
    /// A loss, gradient or update was non-finite; training froze.
    NonFiniteTraining {
        /// First step at which a non-finite value was detected.
        step: u32,
    },
    /// A Vulkan allocation failed with an out-of-resource result.
    Allocation {
        /// The operation that attempted the allocation.
        operation: &'static str,
        /// The Vulkan result code.
        code: vk::Result,
    },
    /// A Vulkan submission or timeline call failed.
    Submission {
        /// The operation that was submitted or waited on.
        operation: &'static str,
        /// The Vulkan result code.
        code: vk::Result,
    },
    /// The driver reported that the device was lost.
    DeviceLost,
    /// A Vulkan call failed with a non-allocation result.
    Vulkan {
        /// The operation that failed.
        operation: &'static str,
        /// The Vulkan result code.
        code: vk::Result,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Data(message) => write!(f, "data error: {message}"),
            Self::Loader(message) => write!(f, "Vulkan loader: {message}"),
            Self::Unsupported(message) => write!(f, "unsupported Vulkan configuration: {message}"),
            Self::Shape(message) => write!(f, "invalid shape: {message}"),
            Self::InvalidWidth { index } => write!(f, "invalid Gaussian width at index {index}"),
            Self::DeviceMismatch => f.write_str("tensors and plan must belong to the same device"),
            Self::ResourceLimit(message) => write!(f, "resource limit: {message}"),
            Self::Busy => f.write_str("the previous GPU write or plan submission is still pending"),
            Self::Uninitialized => f.write_str("tensor has not been initialized"),
            Self::InvalidTraining(message) => {
                write!(f, "invalid training configuration: {message}")
            }
            Self::NonFiniteTraining { step } => write!(
                f,
                "non-finite loss, gradient or update at training step {step}"
            ),
            Self::DeviceLost => f.write_str("Vulkan device lost"),
            Self::Allocation { operation, code }
            | Self::Submission { operation, code }
            | Self::Vulkan { operation, code } => write!(f, "{operation}: {code:?}"),
        }
    }
}

impl error::Error for Error {}

impl Error {
    fn vulkan(operation: &'static str, code: vk::Result) -> Self {
        if code == vk::Result::ERROR_DEVICE_LOST {
            Self::DeviceLost
        } else if matches!(
            code,
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                | vk::Result::ERROR_OUT_OF_HOST_MEMORY
                | vk::Result::ERROR_TOO_MANY_OBJECTS
                | vk::Result::ERROR_OUT_OF_POOL_MEMORY
        ) {
            Self::Allocation { operation, code }
        } else {
            Self::Vulkan { operation, code }
        }
    }

    fn submission(operation: &'static str, code: vk::Result) -> Self {
        match Self::vulkan(operation, code) {
            Self::Vulkan { .. } => Self::Submission { operation, code },
            error => error,
        }
    }
}
