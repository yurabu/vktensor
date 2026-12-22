# vktensor

`vktensor` is a Rust library for neural-network inference and training on GPU-resident
FP32 tensors. It uses the Vulkan compute API through the `ash` Rust bindings.
The current release supports two fixed-shape models: a one-hidden-layer MLP
with ReLU and a Gaussian radial basis function (RBF) network with a linear
output. Both accept caller-supplied parameters for inference. A fixed-shape
training plan fits either model on Vulkan with MSE or multiclass cross-entropy
and SGD or AdamW.

## Getting started

Build with a Rust toolchain supporting edition 2024. Cargo compiles and
embeds the compute shaders; no separate GLSL compiler is needed.
Running inference requires a Vulkan 1.3 loader and a compute-capable GPU
with synchronization2 and timeline semaphores. No display is required.

```rust
use vktensor::{Device, DeviceOptions, Linear, Mlp, Result};

fn main() -> Result<()> {
    let device = Device::new(DeviceOptions::default())?;
    let hidden = Linear::new(device.upload([2, 1], &[1., -1.])?,
                             device.upload([1], &[0.])?)?;
    let head = Linear::new(device.upload([1, 1], &[2.])?,
                           device.upload([1], &[0.5])?)?;
    let plan = Mlp::new(hidden, head)?.compile(&device, 2)?;
    let input = device.upload([2, 2], &[3., 1., 1., 3.])?;
    let mut output = device.empty(plan.output_shape())?;
    plan.submit(&input, &mut output)?.wait()?;
    assert_eq!(output.download()?, vec![4.5, 0.5]);
    Ok(())
}
```

Reuse the plan and compatible device tensors for repeated passes. Waiting
for completion does not transfer the output; `download()` does.

## Training

`TrainingPlan` owns the parameters and scratch for one fixed batch size.
Upload features and targets once, then call `step` with a `Batch` describing
which rows to gather on-device. Choose `Mlp`, `FixedRbf` (train the head only),
or `TrainableRbf` (also learn centers and widths). `predict` evaluates the
same parameters and `parameters` exports a checkpoint. Call `check_finite`
at a reporting boundary to detect rejected updates without a readback on
every step.

```rust
use vktensor::{Batch, Device, DeviceOptions, Result, TrainingModel, TrainingPlan};

fn main() -> Result<()> {
    let device = Device::new(DeviceOptions::default())?;
    let x = device.upload([2, 1], &[1., 2.])?;
    let targets = device.upload([2, 1], &[2., 4.])?;
    // Hidden weight and bias, then head weight and bias.
    let mut train = TrainingPlan::new(&device, TrainingModel::Mlp, 2, 1, 1, 1,
                                      &[1., 0., 1., 0.])?;
    let mut loss = device.empty([1])?;
    train.step(&x, &targets, Batch { start: 0, stride: 1, valid: 2 },
               0.01, &mut loss)?.wait()?;
    train.check_finite()?;
    println!("Pre-update MSE: {}", loss.download()?[0]);
    Ok(())
}
```

Try a short, synthetic comparison without downloading any datasets:

```powershell
cargo run --release --example m2_benchmark -- --out .\target\m2-demo --synthetic --epochs 20 --seeds 1
```

Add `--resume` with the same arguments to continue an interrupted benchmark.
The runner retains complete runs, removes partial epoch/trial rows, and
rebuilds aggregate and metadata outputs.

See the [M2 specification](docs/specs/m2-training.md#running-the-checks) for
real-data inputs, report columns, and GPU correctness checks.

## Classification and checkpointing

The [M3 workflow](docs/specs/m3-classification-and-checkpoints.md) adds
multiclass cross-entropy, AdamW, classification metrics, and versioned
checkpoints for the same three model configurations. The command-line
example can train, resume at an epoch boundary, and predict from a
checkpoint without the training dataset.

```powershell
cargo run --release --example m3 -- train --dataset smoke --out .\target\m3-demo --epochs 10
```

## Bounded training

Use the [M4 workflow](examples/m4/README.md) to train on numeric CSV or
in-memory rows, estimate buffer sizes, and resume from a completed epoch.
The model and optimizer stay on the GPU. Streaming reuses a single upload
slot; `--shuffle` shuffles within chunks, not across the full dataset.

```powershell
cargo run --release --example m4 -- train --dataset smoke --chunk 7 --shuffle --batch 8 --epochs 4 --no-test --out .\target\m4-demo
cargo run --release --example m4 -- resume --dataset smoke --chunk 7 --shuffle --batch 8 --epochs 10 --out .\target\m4-demo
```

For Rust applications, construct a [dataset](src/dataset.rs) and use
[Config](src/workflow.rs) to estimate memory, fit and evaluate a model.
[Predictor](src/workflow/prediction.rs) accepts raw features and emits
predictions one row at a time without needing the original dataset.
See the [M4 specification](docs/specs/m4-scalable-training.md) for the
MNIST pilot and HIGGS evidence. Release is deferred.

## Verification and documentation

- `cargo test --lib` builds the crate and runs host tests without a Vulkan runtime.
- On a Vulkan GPU, follow the [M1 acceptance procedure](docs/specs/m1-forward-inference.md#acceptance-and-reporting)
  for numerical, synchronization, and residency checks.
- [Crate specification](docs/specs/README.md): supported behavior, limits, and how to change the contract.
- [Architecture and roadmap](docs/architecture.md): design rationale and proposed capabilities.
- [Example guide](examples/README.md): how the runtime works, the datasets it is verified on, and how to download, store and run them.
