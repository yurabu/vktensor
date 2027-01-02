# vktensor architecture

**Status:** The [first milestone](specs/m1-forward-inference.md) implements fixed-shape MLP and
Gaussian RBF inference through Vulkan Compute and `ash`. The
[second milestone](specs/m2-training.md) adds fixed-shape MSE/SGD training
and comparative benchmarks. [M3](specs/m3-classification-and-checkpoints.md)
adds classification, AdamW and checkpointed training.
[M4](specs/m4-scalable-training.md) adds a public training workflow,
single-slot streaming and optional K-means++ initialization. The M4
reference benchmarks passed on Intel Arc Pro B50; release is deferred.
The [M5 vertical slice](specs/m5-gpu-resident-execution.md#implemented-vertical-slice)
replays bounded windows of a bound dataset for every model, loss and optimizer
combination the streaming path supports. It keeps Vulkan replay and retirement
separate from training policy, and shares the M4 training kernels and state layout.
[M6](specs/m6-kernel-optimization.md) adds per-stage timestamp
instrumentation and the parallel loss/finiteness reduction;
[M7](specs/m7-async-overlap.md) bounds host-device transfers in an
asynchronous staging ring. Both are verified on the same Intel Arc Pro B50
reference GPU. [M8](specs/m8-real-world-demo.md) freezes the public API and
lands the end-to-end demonstration; the version assignment is deferred.
See the [crate specification](specs/README.md) for current requirements.

## Design goal

Prioritize reliable adaptive training and continuation with new data.
Use GPU-local processing and measured reductions in data movement
and host synchronization to serve that workflow, not as release gates. Keep model
state on the GPU across repeated operations. Upload datasets once
when they fit the memory budget; otherwise stream them through bounded buffers.
Support both multilayer perceptrons (MLPs) and Gaussian radial basis function
(RBF) networks without making either one the execution model. Both transform
a batch into features and apply a linear output layer. The difference is how
they compute features and how their parameters can be fitted.

Target desktop NVIDIA, AMD, and Intel GPUs. Start with FP32, one GPU per
plan, Vulkan 1.3, synchronization2, and timeline semaphores. Check and enable
features explicitly. Require neither graphics nor a window system. CPU
reference calculations belong in tests, not a silent runtime fallback.

## Implemented boundaries

```text
Application -> Dataset -> Training workflow -> Fixed-shape TrainingPlan
Application -> MLP or Gaussian RBF -> Fixed-shape inference Plan
  v
Vulkan runtime: tensors, transfers, pipelines, synchronization
  v
ash -> Vulkan driver -> GPU
```

| Component | Responsibility |
|---|---|
| [Dataset](../src/dataset.rs) | Input schema, split identity, training-only normalization and row order |
| [Training workflow](../src/workflow.rs) | Initialization, batch assembly, memory budgeting, evaluation and checkpoint continuation |
| [Training plan](../src/training.rs) and [inference plan](../src/plan.rs) | Fixed dispatch sequences and reusable scratch; backward dispatches and optimizer updates for training |
| [Device](../src/device.rs), [tensors](../src/tensor.rs) and [transfers](../src/transfer.rs) | Vulkan memory, explicit data movement and submission lifetimes |

### Rust API and ownership

- `Device` selects a physical device by default and exposes device and
  driver information and allocation counters.
- `Tensor` represents contiguous, row-major FP32 storage. Classification
  labels use a separate unsigned `ClassTargets` type.
- `Device::upload` and `Tensor::download` are explicit transfer boundaries.
  Waiting for a `Submission` observes completion, not an automatic download.
- Each plan has a fixed batch shape and one scratch slot. Training and
  evaluation on a `TrainingPlan` use the same parameters; a rejected
  non-finite update does not partially change them.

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

The current MLP has one hidden block. Deeper networks are a possible
future workload, not a prerequisite for execution optimization.
For an affine layer with upstream gradient `G`, use `dW = X^T @ G`,
`db = row_sum(G)` (sum over batch), and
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
Fixed RBF keeps centers and per-center widths frozen and trains only the
linear head. Trainable RBF also learns the centers and widths, using
`sigma = softplus(raw) + minimum_width` to enforce a positive floor.
Shared widths are not implemented.

Initialization is a training choice, not a change to the forward model.
By default, the workflow samples centers from training rows with replacement
and estimates widths from nearest distinct centers. It can optionally seed
centers with K-means++ and run three refinement passes on a deterministic
sample of at most 2,048 training rows. A width scale applies before the
minimum width is enforced. The [frozen MNIST benchmark](specs/m4-scalable-training.md#class-04-mnist-classification)
uses clustered centers and scale 0.5 for both RBF variants; these settings
do not replace the general defaults.

**Never allocate `[B,M,D]` differences.** The current direct kernel
accumulates squared differences over features and immediately applies
`exp`, avoiding cancellation from subtracting nearly equal squared norms.
Two possible optimizations, not implemented:

1. For large dense shapes, evaluate `||x||^2 + ||c||^2 - 2*x @ c^T` with
   a GEMM epilogue. Clamp roundoff below zero before `exp`. Clamping cannot
   restore lost precision; retain the direct path for cancellation-sensitive
   inputs. Invalidate cached center norms after center updates.
2. For memory-limited inference, tile over centers, accumulate `Phi_tile @
   W_tile` into the output, and add bias once after all tiles. Compare with
   a full feature matrix before enabling this optimization.

At `B=4096, M=8192, D=128`, FP32 broadcast differences would require 16 GiB.
The feature matrix alone is 128 MiB. A tile of 256 centers takes 4 MiB,
excluding weights, inputs and accumulators.

### Training is separate from model evaluation

| Strategy | Parameters changed | Required operations |
|---|---|---|
| MLP and trainable RBF | All model parameters | Fixed backward sequence, MSE or cross-entropy, SGD or AdamW |
| Fixed RBF | Linear head only after initialization | Gaussian features, MSE or cross-entropy, SGD or AdamW |
| Fixed-feature ridge (proposed) | Linear head only | Feature generation, reductions, linear solve |

For Gaussian gradients let `G = dL/dPhi` and `Q = G * Phi`. Accumulate
`dC[j] = sum_i 2*beta[j]*Q[i,j]*(X[i]-C[j])`. The input gradient sums the
opposite contributions over centers. For widths use
`dSigma[j] = sum_i Q[i,j]*R[i,j]/sigma[j]^3`, then apply the chain rule to
the raw width. Reduce contributions without storing a 3D tensor.

For a future streaming ridge solver, append a constant column to each feature
batch `F = [Phi, 1]`. Accumulate `A += F^T @ F` and `T += F^T @ targets`.
Solve `(A + lambda * diag(1,...,1,0)) @ coefficients = T` without forming an
inverse. The last coefficient is the unpenalized bias. Keep centers, widths
and preprocessing fixed throughout accumulation. This saves dataset-sized
features but still costs quadratic storage in the center count. Normal
equations worsen conditioning; detect solver failure and consider QR or
iterative alternatives before relying on FP32 for ill-conditioned problems.

## Compilation and execution

Plans validate shapes and use fixed forward and backward sequences with
embedded SPIR-V compiled at build time. They do not use general autodiff.

### Proposed graph compilation

Generalize to a typed graph when model composition or branching requires it.
Keep symbolic values and stable parameter identities separate from live
storage and Vulkan submission. Validate shapes; append
gradients and updates only for gradient training; remove dead work; fuse legal operations; select
kernels; assign storage; finally derive barriers from actual buffer accesses.
Preserve stateful updates and all values required by the backward pass.

Cache future graph plans by device, operation structure, execution mode,
shape, dtype and layout, not numerical weight values. Keep pipeline variants
and tuning data separate from model checkpoints. Benchmark tiled GEMM, fused
activation epilogues, and subgroup variants before selection. Never assume
subgroup width 32.

### Memory and synchronization

- Persistent device-local blocks hold dataset, parameters and optimizer
  state. Execution slots hold activations, gradients and reusable scratch.
  Respect descriptor ranges, alignment, allocation counts and indexing limits.
- For future fused plans, derive lifetimes after fusion. Reuse a region only
  after the last reader, including aliased views and outstanding submissions. Shared memory is
  workgroup-local scratch, not persistent tensor storage.
- Consider staging rings if transfer overlap proves useful. On unified
  memory, evaluate direct host-visible device-local allocations. Flush and invalidate
  non-coherent mappings with the required atom alignment. Device-local
  placement is a preference, not a guarantee against driver eviction.
  (M7 SYNC-07a implemented the ring: up to eight slots, default one.)
- Use one compute queue. Track transfer, compute and host hazards.
  Use synchronization2 barriers within submissions and timeline values for
  retirement. Reuse command buffers only when recorded bindings are valid.
  Avoid device-wide idle waits in the processing loop.
- Add transfer queues only when overlap is measured. Handle ownership
  transfers between queue families and bound the number of in-flight chunks.

### High-volume data

The M4 resident workflow uploads the prepared dataset once and visits each
partition in source order. The low-level training API also supports
gathering resident rows with a caller-supplied batch start and stride.

Streaming reads bounded chunks and uses one synchronous upload slot. It
waits for the slot before reusing its buffers. Optional training shuffling
is deterministic and chunk-local, not a global permutation. Batches can
span chunks; only the final partial batch is masked. Both modes normalize
with training statistics and weight metrics by valid rows. Parameters and
optimizer state stay GPU-resident during training. Checkpoints resume at
epoch boundaries with the same dataset and order settings.

The workflow estimates model, dataset, scratch, and staging bytes and
rejects configurations that exceed the host or device dataset budget.
It does not silently change the batch size, execution mode, or device.

## Primary workflow: adaptive training

The [F9 implementation plan](specs/adaptive-training.md) adds a host
controller above the existing training plans, not a third optimizer.
[`workflow::fit`](../src/workflow/adaptive/runner.rs) starts or resumes a
durable adaptive run. The fixed-rate runner remains as a benchmark baseline,
not an architectural requirement. Prioritize verified adaptive restart and
new training data over replay, asynchronous overlap, kernel optimization,
new models, and a general-purpose release. Retain those features where they
support or measure the primary workflow; do not gate adaptive delivery on them.

| Owner | Input and responsibility |
|---|---|
| Dataset | Verify the original split and transforms on resume. Explicit extension appends immutable CSV training shards without refitting transforms or changing held-out membership. |
| Evaluation | Stream valid labeled rows through current and anchor snapshots. Compute a model-specific error fence and paired progress statistics without retaining per-row history. |
| Controller | Choose the next epoch's rate or stop. Keep the progress anchor separate from the lowest-loss model. |
| Persistence | Publish the decision and latest, best and anchor references together. Resume the same generation or fork best into a new one. |
| Execution | Run one fixed-rate epoch at a time. Keep optimizer age global and batch position local to the generation. |

The ordering is train, verify completion, validate, decide, publish, then
notify. Epoch zero skips training. A failure before publication must leave
the previous restart point intact. No per-update statistics readback or
new inference dependency is required. The first implementation pays for
a second validation forward pass; measure that cost separately from
training and include both snapshots in admission checks.

The run directory owns restart state; a standalone model file does not.
Latest, best and anchor are independent roles, even when they reference the
same epoch. A manifest selects the published state; unpublished files do
not drive recovery. Resident data and bounded streaming share this policy.
GPU replay is deferred until extension defines a generation-local cursor.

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
   reload for prediction and training continuation.
4. [M4: scalable training and practical usability](specs/m4-scalable-training.md).
   Implemented public training, bounded streaming and optional K-means++
   initialization. Verified MNIST accuracy gates, full HIGGS processing
   and restart, memory limits, and throughput against resident execution.
   Release timing remains separate.
5. [M5: GPU-resident execution](specs/m5-gpu-resident-execution.md).
   Reuse recorded work across ordered updates, keep batch state and
   reductions on the GPU, and synchronize at explicit reporting boundaries.
6. [M6: kernel optimization](specs/m6-kernel-optimization.md).
   Per-stage timestamps, a parallel loss/finiteness reduction, and measured
   work-group / backward / forward changes. Selected from M5 measurements.
7. [M7: asynchronous execution and transfer overlap](specs/m7-async-overlap.md).
   Bound and overlap host-device transfers with compute and remove per-update host
   waits where paired measurements justify the additional buffering.
8. [M8: real-world demonstration and v1.0 release](specs/m8-real-world-demo.md).
   Demonstrate a real GPU-local processing workload, stabilize the public API and
   publish a v1.0 release. Multimedia retrieval is a possible demonstration, not a
   requirement for a general-purpose framework.

Use measured bottlenecks to prioritize reusable arenas, tiled GEMM and
Gaussian kernels. Compare traffic, peak workspace, GPU time and end-to-end
throughput against the corresponding unoptimized plans.
Record hardware, driver, dimensions, warm-up and data-transfer costs. Do not
claim cross-vendor validation until measured on each target vendor.

## References

- [Next development steps](specs/roadmap.md): the ordered post-v1.0 plan (close the
  resident-execution gap, tiled GEMM, deeper MLP/autoencoder or a small CNN vertical,
  then video and 3D), the extension menu (layer/model ops, tensor representation,
  precision/kernels, scheduling, data I/O, training quality, verification/CI),
  application fit (tabular, image, video, 3D, real-time, scientific RBF) and the
  explicit non-goals.
- [ash API](https://docs.rs/ash/latest/ash/)
- [Vulkan memory allocation guide](https://docs.vulkan.org/guide/latest/memory_allocation.html)
- [Vulkan synchronization examples](https://docs.vulkan.org/guide/latest/synchronization_examples.html)
