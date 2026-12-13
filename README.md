# vktensor

`vktensor` is a Rust library for neural-network inference on GPU-resident
FP32 tensors. It uses the Vulkan compute API through the `ash` Rust bindings.
The current release supports two fixed-shape models: a one-hidden-layer MLP
with ReLU and a Gaussian radial basis function (RBF) network with a linear
output. Both accept caller-supplied parameters; neither trains them.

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

## Verification and documentation

- `cargo test --lib` builds the crate and runs host tests without a Vulkan runtime.
- On a Vulkan GPU, follow the [M1 acceptance procedure](docs/specs/m1-forward-inference.md#acceptance-and-reporting)
  for numerical, synchronization, and residency checks.
- [Crate specification](docs/specs/README.md): supported behavior, limits, and how to change the contract.
- [Architecture and roadmap](docs/architecture.md): design rationale and proposed capabilities.
