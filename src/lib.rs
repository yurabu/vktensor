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

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    Data(String),
    Loader(String),
    Unsupported(String),
    Shape(&'static str),
    InvalidWidth {
        index: usize,
    },
    DeviceMismatch,
    ResourceLimit(&'static str),
    Busy,
    Uninitialized,
    InvalidTraining(&'static str),
    NonFiniteTraining {
        step: u32,
    },
    Allocation {
        operation: &'static str,
        code: vk::Result,
    },
    Submission {
        operation: &'static str,
        code: vk::Result,
    },
    DeviceLost,
    Vulkan {
        operation: &'static str,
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
