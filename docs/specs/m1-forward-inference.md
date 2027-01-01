# M1 specification: Vulkan forward inference

**Status:** Implemented as the first working slice of the
[vktensor architecture](../architecture.md). See the verification commands
and hardware result below.

## Outcome

Given FP32 matrices and explicitly supplied model parameters, evaluate one
hidden-layer MLP and one Gaussian RBF network on a real Vulkan GPU. Reuse
the same linear kernel and execution machinery for both. Upload parameters
once, execute repeatedly, and download only requested outputs. Verify results
against a small, independent CPU FP64 reference.

**Not in M1:** training, random initialization, dataset downloads, general
autodiff, graph optimization, autotuning, mixed precision, multiple queues,
dynamic shapes or performance claims. Do not build a general graph compiler
before these two fixed sequences work.

## Adaptive training compatibility (planned)

[STAT-09](adaptive-training.md) scores labeled rows outside the forward
plan. Keep raw predictions and logits unchanged. On the same snapshot,
compare outputs with and without scoring enabled and rerun RUN-01 with
scoring disabled. No labels, threshold state or readback in inference.

## Public contract

The following is API notation, not compilable Rust.

```text
Device::new(options)                       -> Result<Device>
device.upload(shape, &[f32])               -> Result<Tensor>
device.empty(shape)                        -> Result<Tensor>
Linear::new(weights, bias)                 -> Result<Linear>
GaussianRbf::new(centers, widths)           -> Result<GaussianRbf>
Mlp::new(hidden_linear, output_linear)      -> Result<Mlp>
RbfNet::new(gaussian, output_linear)        -> Result<RbfNet>
model.compile(&device, batch_size)          -> Result<Plan>
plan.submit(&input, &mut output)            -> Result<Submission>
submission.wait()                         -> Result<()>
tensor.download()                         -> Result<Vec<f32>>
```

- Tensors are contiguous row-major FP32, rank 1 or 2. Widths are supplied
  as a host slice at construction for validation before upload. Other model
  parameters are device tensors. Shapes are fixed at compile time.
- Dimensions must be positive. Check element counts, byte sizes, device
  limits and index arithmetic before allocating or recording. Reject, rather
  than truncate, workloads too large for the first kernels.
- All tensors in a plan belong to one device. Weights are `[in,out]`, bias
  is `[out]`, centers are `[M,D]`, and widths have length `M`. Reject
  non-finite or non-positive widths and any inverse scale that cannot be
  represented as a finite positive FP32 value. Compute inverse scales in
  FP64 before converting once to FP32.
- A plan owns one scratch slot. Reject concurrent reuse with `Busy` until
  completion. Never read uninitialized `empty` storage: reject download or
  input use before a successful write. Prevent conflicting output access.
  Download waits for the relevant producer. Dropping a handle is not a
  cancellation or permission to recycle storage early. Dropping the last
  owner of a pending submission may wait for its GPU work.
- Distinguish device/feature errors, shape errors, invalid widths, device
  mismatches, resource limits, allocation failures and submission failures.
  Never return zeros or a CPU result as a substitute for GPU execution.

## Implementation sequence

| Step | Deliverable | Exit check |
|---|---|---|
| 1 | Rust 2024 library, `ash` dynamic loading, device selection and one compute queue | Print device name, type, driver and enabled features; reject unsupported devices |
| 2 | FP32 buffers, staging upload/download, timeline completion and safe cleanup | Exact round trip, including odd lengths and early handle drops |
| 3 | Build GLSL into embedded SPIR-V, create reusable pipelines and descriptors | Dispatch a rectangular affine transform and validate bias orientation |
| 4 | Add ReLU and compose the MLP plan | Match test M below, including negative and zero preactivations |
| 5 | Add direct squared-distance Gaussian kernel and reuse the linear head | Match tests G and R; no distance tensor allocation |
| 6 | Preallocate scratch, track transfers and allocations, repeat both plans | Pass lifecycle, numerical and steady-state checks below |

Suggested initial layout: `src/lib.rs` for exports, `src/device.rs` for
Vulkan context and submission lifetime, `src/tensor.rs` for storage and
transfers, `src/plan.rs` for the two dispatch sequences, `src/model.rs` for
shape contracts, `shaders/` for compute shaders, and `tests/` for fixtures
and hardware integration tests. Keep raw Vulkan calls behind internal
interfaces. Use `build.rs` with a pinned build-time shader compiler and
report shader source paths on compilation errors.

## Kernel contract

Use FP32 storage buffers and push constants for dimensions. Start with a
simple portable workgroup, for example `8 x 8`, and validate device limits.
Map invocation X to column and Y to row. Use ceiling division and bounds
guards for partial groups. M1 kernels need no workgroup barriers.

| Kernel | Per invocation | Destination |
|---|---|---|
| Linear | `bias[j] + sum_k X[i,k] * W[k,j]` | `Y[i,j]` |
| ReLU | `max(A[i,j], 0)` | Same element in private plan scratch |
| Gaussian | `exp(-beta[j] * sum_k (X[i,k]-C[j,k])^2)` | `Phi[i,j]` |

The Gaussian kernel accumulates squared differences in a register. Do not
compute a square root or write individual differences, squared distances,
or intermediate features to the host.

```text
MLP: input -> Linear -> scratch[B,H] -> ReLU in place -> Linear -> output
RBF: input -> Gaussian -> scratch[B,M]                -> Linear -> output
```

One compute submission per forward pass, excluding explicit transfers.
Synchronize upload writes before shader reads, shader writes before dependent
shader reads or writes, and output writes before readback. Make readback
visible to the host, wait for completion and invalidate non-coherent mapped
ranges. Handle reuse hazards across submissions; queue order alone is not
a memory dependency. Keep bindings alive until the timeline signals completion.

## Test specifications

No downloads or random generators are required for these fixtures. In the
test harness, compute references using ordinary FP64 loops over the original
FP32 input values. Do not call the GPU implementation to build expectations.
Use the literal Gaussian formula with `sigma`, not the production beta helper.

Require finite results. For the small numerical fixtures, compare every
element with `abs(actual - expected) <= 1e-6 + 1e-5 * abs(expected)`.
For byte round trips use bitwise equality. Always check shape and element
count first. On mismatch report the device, operation, index, expected value,
actual value and tolerance.

### T: transfer and validation

- Upload `[1, -2, 0, 0.5, 7, 8]` as `[2,3]`; download exactly the same bits.
  Repeat with 257 elements to exercise an odd byte-range boundary.
- Reject shape `[2,3]` with five elements, zero dimensions, overflowing
  products, wrong inner dimensions, incorrect bias lengths, and a mismatched
  output shape before dispatch.
- Reject width values `0`, `-1`, `NaN`, `+infinity`, missing widths and
  one extra width. Reject incompatible devices when a second context exists.

### M: two-layer MLP

```text
X  = [[1, 2], [-1, 0], [0, 0]]
W1 = [[1, -1, 2], [1, 1, -1]]
b1 = [0, 0, 0]
W2 = [[2, 1], [-1, 3], [1, -2]]
b2 = [0.5, -0.5]

Expected hidden preactivation = [[3, 1, 0], [-1, 1, -2], [0, 0, 0]]
Expected after ReLU           = [[3, 1, 0], [0, 1, 0], [0, 0, 0]]
Expected output [3,2]         = [[5.5, 5.5], [-0.5, 2.5], [0.5, -0.5]]
```

Check intermediate values in isolated kernel tests, not by enabling extra
readbacks in the end-to-end plan. The negative output catches an unintended
ReLU on the output layer.

### G: Gaussian features

```text
X      = [[0, 0], [3, 4], [0, 4]]
C      = [[0, 0], [3, 4]]
sigma  = [1, 2]

Expected squared distances = [[0, 25], [25, 0], [16, 9]]
Expected Phi [3,2]         = [[1,          exp(-25/8)],
                              [exp(-25/2), 1         ],
                              [exp(-8),    exp(-9/8) ]]
```

For the small nonzero activation `exp(-25/2)`, additionally require relative
error at most `1e-4` so an overly loose absolute tolerance cannot hide errors.
Repeat after adding `8192` to both coordinates of every input and center.
Distances must be unchanged. This catches cancellation in future norm-based
implementations.

### R: Gaussian RBF with a linear head

Reuse G. Set `W = [[2], [-1]]` and `b = [0.5]`. Require shape `[3,1]`.

```text
Expected Y = [[2.5 - exp(-25/8)],
              [2 * exp(-25/2) - 0.5],
              [2 * exp(-8) - exp(-9/8) + 0.5]]
```

Permute centers, widths and corresponding weight rows together. Output must
remain unchanged within tolerance. This detects incorrect center indexing.

### E: edge shapes and resource lifetime

- Evaluate both networks with `B=17, D=3, H=M=11, O=5`. Fill each matrix
  in row-major order with `((index % 13) - 6) / 8` using signed arithmetic,
  biases with `0.125`, and widths with `1 + index / 16` in floating point.
  Compare every output with the independent CPU reference. Repeat for `B=1`.
- Drop input and submission handles immediately after submission, retain
  the output, then download and compare. Repeat under Vulkan validation
  with synchronization validation enabled.
- Exercise a pending plan's busy path with controlled completion in a
  runtime test. Once complete, reuse the slot with different inputs and
  verify no stale results. Do not assume a small GPU workload stays pending
  long enough for a timing-dependent assertion.

## Acceptance and reporting

Prepare two distinct resident inputs of the same shape and one output for
each plan. Warm up each binding before measurement. Alternate inputs for
100 sequential submissions per model, waiting for slot availability. Run
the numerical checks separately, with both inputs, then check the final
output after measurement. Count operations inside the measured region only.

| Counter per model over 100 forward passes | Required |
|---|---:|
| Compute submissions | 100 |
| Vulkan device memory allocations | 0 |
| Pipeline creations | 0 |
| Host-to-device or device-to-host tensor bytes | 0 |
| Host waits between kernels within a pass | 0 |
| Device-wide idle calls | 0 |

Record GPU name, device type, driver, Vulkan version, validation configuration,
maximum numerical error, and counters. Validation must report no API or
synchronization errors. Report elapsed time separately; M1 has no throughput
threshold. A software Vulkan driver may help debug but does not establish
hardware acceleration.

Build with a Rust 2024 toolchain. Cargo builds the GLSL shaders using pinned
Naga; a system GLSL compiler is not required. Running the GPU tests needs a
Vulkan 1.3-capable GPU and loader. No Vulkan runtime is needed for the
default library tests:

```text
cargo test --lib
cargo test --test vulkan_forward -- --nocapture
cargo test --lib -- --ignored --nocapture
```

The last command runs the isolated kernels and gates the compute queue with
a host-signaled semaphore to verify `Busy` without relying on GPU timing.
For acceptance, install or expose `VK_LAYER_KHRONOS_validation` to the
loader and set `VKTENSOR_VALIDATION=1` before both GPU suites. Each GPU
suite fails if an eligible physical GPU or the requested validation layer
is unavailable. Record an unavailable hardware run as blocked, not passed.
Track other vendors separately.

### Verified hardware result

Windows, Intel Arc Pro B50 (discrete), driver 101.9175, Vulkan 1.4.359.
Host, isolated-kernel, controlled-lifetime, and end-to-end tests passed.
Khronos synchronization validation reported no API or synchronization
errors. Maximum absolute output error against the FP64 reference was
`1.344432445e-7`.

Each model recorded 100 compute submissions and zero for every other
counter above. In this validation-enabled debug run, 100 passes took
11.13 ms for the MLP and 10.50 ms for the RBF. These are observations, not
throughput targets. Other GPU vendors have not been verified.
