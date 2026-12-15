# vktensor architecture

**Status:** The [first milestone](specs/m1-forward-inference.md) implements fixed-shape MLP and
Gaussian RBF inference through Vulkan Compute and `ash`. The
[second milestone](specs/m2-training.md) adds fixed-shape MSE/SGD training
and comparative benchmarks. [M3](specs/m3-classification-and-checkpoints.md)
adds classification, AdamW and checkpointed training. Graph compilation
and later milestones remain proposed.
See the [crate specification](specs/README.md) for current requirements.

## Design goal

Keep large datasets and model state on the GPU across repeated operations.
Support both multilayer perceptrons (MLPs) and Gaussian radial basis function
(RBF) networks without making either one the execution model. Both transform
a batch into features and apply a linear output layer. The difference is how
they compute features and how their parameters can be fitted.

Target desktop NVIDIA, AMD, and Intel GPUs. Start with FP32, one GPU per
plan, Vulkan 1.3, synchronization2, and timeline semaphores. Check and enable
features explicitly. Require neither graphics nor a window system. CPU
reference calculations belong in tests, not a silent runtime fallback.

## Boundaries

```text
Application
  |-- Dataset: resident batches or bounded streaming
  |-- Model: Linear, ReLU, GaussianRbf, Sequential, functional graph
  |-- Training strategy: gradient, fixed-feature regression, hybrid
  v
Typed operations and parameter identities
  v
Plan compiler: validate -> differentiate if needed -> optimize
               -> select kernels -> place buffers -> schedule dependencies
  v
Execution plan + parameter store + per-submission workspace
  v
Vulkan runtime: allocations, pipelines, descriptors, queues, completion
  v
ash -> Vulkan driver -> GPU
```

Start with one crate. Keep these responsibilities separate, adding modules
only as features arrive:

| Component | Owns | Must not own |
|---|---|---|
| `tensor` | Shapes, strides, typed storage handles, views | Implicit host access |
| `ops` | Shape rules, operation semantics, derivative rules | Command submission |
| `nn` | Layers, named parameters, initialization | Vulkan handles |
| `training` | Loss, fitting strategy, optimizer state | Device allocation policy |
| `graph` | Symbolic values, transformations, memory lifetimes | Live mutable weights |
| `kernels` | SPIR-V variants, layout requirements, scratch sizes | Model semantics |
| `runtime` | Bindings, execution slots, dependency tracking | Dataset policies |
| `backend::vulkan` | `ash` objects, unsafe calls, memory and queue management | Learning algorithms |
| `data` | Batching, shuffling, normalization, streaming | Per-layer execution |

## Rust API and ownership

Proposed concepts, not fixed signatures:

- `Device` selects a physical device and owns the runtime. Expose the device
  name, driver, available features, limits, and memory usage estimates.
- `Tensor<T>` holds shared device storage plus shape, strides, and offset.
  `Value<T>` is a symbolic graph output. A `Parameter` has stable identity
  independent of the tensor currently storing its numerical values.
- `Device::upload` and `Tensor::download` are explicit transfer boundaries.
  No host indexing or implicit tensor printing. A legal slice or transpose
  changes metadata only; unsupported layouts require explicit packing.
- `Model::compile` returns a reusable, shape-specific `ExecutionPlan`.
  `plan.submit` binds compatible tensors and returns a `Submission`. Waiting
  observes completion, not an automatic download. Predictions remain tensors.
- A training plan and evaluator may share one parameter store. The runtime
  orders conflicting access to it. An evaluator must see a complete parameter
  update, never a partially updated model.

Use checked shape, stride, range and dispatch arithmetic. Reject wrong-device
bindings, unsupported layouts, illegal aliases, or invalid parameters before
submission. Report allocation failures, unsupported features and device loss
as distinct errors. Retain all resources until GPU completion even when
callers drop tensors or submission handles.

## Models

Use row-major matrices, batch dimension first. Let `B` be batch size, `D`
input features, `H` hidden units, `M` centers, and `O` outputs. Bias vectors
broadcast across rows. A linear output returns raw values: regression needs
no activation and classification can use a stable loss directly on logits.

### MLP

```text
X[B,D] -> Linear(D,H) -> ReLU -> Linear(H,O) -> Y[B,O]

Z = X @ W1 + b1       W1[D,H], b1[H]
A = max(Z, 0)
Y = A @ W2 + b2       W2[H,O], b2[O]
```

Stack hidden blocks to increase depth. For an affine layer with upstream
gradient `G`, use `dW = X^T @ G`, `db = row_sum(G)` (sum over batch), and
`dX = G @ W^T`. The ReLU derivative is zero at and below zero. Use transpose
flags in GEMM instead of physical transposes when possible.

### Gaussian RBF

```text
X[B,D] -> GaussianRbf(D,M) -> Linear(M,O) -> Y[B,O]

C[M,D]                         centers
sigma[M] > 0                   per-center widths
beta[j] = 1 / (2 * sigma[j]^2)
R[i,j] = sum_d (X[i,d] - C[j,d])^2
Phi[i,j] = exp(-beta[j] * R[i,j])
Y = Phi @ W + b                W[M,O], b[O]
```

The Gaussian is unnormalized: a sample at a center has activation 1. Width
means standard deviation, not its square or the inverse scale `beta`.
Start with fixed per-center widths. Later support shared widths and learnable
widths via `sigma = softplus(raw) + minimum_width` with a positive floor.

**Never allocate `[B,M,D]` differences.** Choose a kernel by shape and
accuracy requirements:

1. Direct squared differences, accumulated over features and immediately
   transformed by `exp`. This is the baseline and avoids subtracting large
   near-equal squared norms.
2. For large dense shapes, evaluate `||x||^2 + ||c||^2 - 2*x @ c^T` with
   a GEMM epilogue. Clamp roundoff below zero before `exp`. Clamping cannot
   restore lost precision; retain the direct path for cancellation-sensitive
   inputs. Invalidate cached center norms after center updates.
3. For memory-limited inference, tile over centers, accumulate `Phi_tile @
   W_tile` into the output, and add bias once after all tiles. Compare with
   a full feature matrix before enabling this optimization.

At `B=4096, M=8192, D=128`, FP32 broadcast differences would require 16 GiB.
The feature matrix alone is 128 MiB. A tile of 256 centers takes 4 MiB,
excluding weights, inputs and accumulators.

### Training is separate from model evaluation

| Strategy | Parameters changed | Required operations |
|---|---|---|
| Gradient training | Any unfrozen MLP or RBF parameters | Reverse graph, loss, SGD or AdamW |
| Two-stage RBF | Initialize centers and widths, then fit output | Sampling or K-means, distance statistics, output fitting |
| Fixed-feature ridge | Output weights and intercept only | Feature generation, reductions, linear solve |

For Gaussian gradients let `G = dL/dPhi` and `Q = G * Phi`. Accumulate
`dC[j] = sum_i 2*beta[j]*Q[i,j]*(X[i]-C[j])`. The input gradient sums the
opposite contributions over centers. For widths use
`dSigma[j] = sum_i Q[i,j]*R[i,j]/sigma[j]^3`, then apply the chain rule to
the raw width. Reduce contributions without storing a 3D tensor.

For streaming ridge regression, append a constant column to each feature
batch `F = [Phi, 1]`. Accumulate `A += F^T @ F` and `T += F^T @ targets`.
Solve `(A + lambda * diag(1,...,1,0)) @ coefficients = T` without forming an
inverse. The last coefficient is the unpenalized bias. Keep centers, widths
and preprocessing fixed throughout accumulation. This saves dataset-sized
features but still costs quadratic storage in the center count. Normal
equations worsen conditioning; detect solver failure and consider QR or
iterative alternatives before relying on FP32 for ill-conditioned problems.

## Compilation and execution

Start with fixed forward and backward sequences. Generalize to a typed graph
when model composition or branching requires it. Validate shapes; append
gradients and updates only for gradient training; remove dead work; fuse legal operations; select
kernels; assign storage; finally derive barriers from actual buffer accesses.
Preserve stateful updates and all values required by the backward pass.

Cache plans by device, operation structure, execution mode, shape, dtype and
layout, not numerical weight values. Keep pipeline variants and tuning data
separate from model checkpoints. Prefer build-time GLSL to SPIR-V compilation
and embedded shader assets. Benchmark tiled GEMM, fused activation epilogues,
and subgroup variants before selection. Never assume subgroup width 32.

### Memory and synchronization

- Persistent device-local blocks hold dataset, parameters and optimizer
  state. Execution slots hold activations, gradients and reusable scratch.
  Respect descriptor ranges, alignment, allocation counts and indexing limits.
- Plan lifetimes after fusion. Reuse a region only after the last reader,
  including aliased views and outstanding submissions. Shared memory is
  workgroup-local scratch, not persistent tensor storage.
- Use mapped staging rings on discrete GPUs. On unified memory, evaluate
  direct host-visible device-local allocations. Flush and invalidate
  non-coherent mappings with the required atom alignment. Device-local
  placement is a preference, not a guarantee against driver eviction.
- Start with one compute queue. Track transfer, compute and host hazards.
  Use synchronization2 barriers within submissions and timeline values for
  retirement. Reuse command buffers only when recorded bindings are valid.
  Avoid device-wide idle waits in the processing loop.
- Add transfer queues only when overlap is measured. Handle ownership
  transfers between queue families and bound the number of in-flight chunks.

### High-volume data

In resident mode upload once, shuffle indices on-device, and gather or
preprocess batches on the GPU. In streaming mode use bounded chunks and
backpressure. Make chunk-local versus global shuffling explicit. Normalize
using training statistics only. Handle tail batches with a smaller plan or
masked padding and aggregate metrics by valid sample count.

Before allocation, report estimated parameter, dataset, workspace and staging
bytes. Use memory-budget information when available. Offer a smaller batch,
center tiling or streaming when the estimate exceeds the budget. Do not
silently substitute a CPU implementation.

## Evolution and verification

1. [M1: real Vulkan forward passes](specs/m1-forward-inference.md) for both models, independent CPU
   references and repeated execution with explicit transfers.
2. [M2: GPU training and comparative benchmarks](specs/m2-training.md).
   Verify MSE and SGD against FP64, first for the shared head, then for
   hidden parameters. Compare MLP, fixed RBF and trainable RBF on generated
   fixtures, Concrete Strength, Wine Quality and real image reconstruction.
   Measure held-out error, updates and time to target, and device memory.
3. [M3: classification, AdamW and resumable training](specs/m3-classification-and-checkpoints.md).
   Compare SGD and AdamW on Iris and Concrete Strength. Verify checkpoint
   reload for prediction and training continuation. Defer MNIST, Fashion-MNIST,
   K-means and fixed-feature regression until after this workflow is verified.
4. M4: add bounded dataset streaming. Verify sample coverage against resident
   batching and measure throughput on [HIGGS](https://archive.ics.uci.edu/dataset/280/higgs).
5. M5: explore shared embeddings and bidirectional image-text retrieval.
6. M6: extend retrieval to synchronized video, audio and subtitles.

Use measured bottlenecks to prioritize reusable arenas, tiled GEMM and
Gaussian kernels. Compare traffic, peak workspace, GPU time and end-to-end
throughput against the corresponding unoptimized plans.
Record hardware, driver, dimensions, warm-up and data-transfer costs. Do not
claim cross-vendor validation until measured on each target vendor.

## References

- [ash API](https://docs.rs/ash/latest/ash/)
- [Vulkan memory allocation guide](https://docs.vulkan.org/guide/latest/memory_allocation.html)
- [Vulkan synchronization examples](https://docs.vulkan.org/guide/latest/synchronization_examples.html)
