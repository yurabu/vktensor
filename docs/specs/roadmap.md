# Next development steps (roadmap)

**Status:** Planning. Converted from the extension and application research review: the
as-is analysis became the [starting point](#starting-point), and the feasible
directions became [ordered development steps](#ordered-development-steps). It is not a
requirement change and does not alter any milestone's acceptance criteria. Each step
becomes its own milestone specification with a stable ID, an observable acceptance
criterion and explicit exclusions before implementation, per the
[crate specification](README.md) process. [M8](m8-real-world-demo.md) is the next
milestone; the steps after it are ordered here. Re-score this plan when the OBS-06
per-op map and the M7 overlap measurements land on the reference GPU.

**Re-score note (reference GPU):** the OBS-06 per-stage map has been captured on the
Intel Arc Pro B50 reference GPU together with the KERN-06d verification (M6). On the
test fixture every training op costs 4-8 microseconds per update and no op dominates, so
the per-op map does not change the ordering: tiled GEMM / the general compute
abstraction (C1) stays after the public-surface and release work (M8), and M7 overlap
(07b/07c/07d) remains unmeasured because those items are not implemented.

## Starting point

The source of truth is the code and the [architecture](../architecture.md); this
summary is the base the steps are defined against.

- Fixed-shape **compute plans** over **rank 1/2 FP32 row-major** tensors; one compute
  queue and one shared timeline; one scratch slot per plan (pending reuse returns
  `Busy`); the [M5 resident scheduler](m5-gpu-resident-execution.md) replays recorded
  blocks so a window is one `vkQueueSubmit2` and one host wait.
- Inference: [`Mlp`](../../src/model.rs), [`RbfNet`](../../src/model.rs); training:
  `Mlp`, `FixedRbf`, `TrainableRbf` with `Mse`/`CrossEntropy` and `Sgd`/`AdamW`; a
  monolithic training kernel runs the op-0..9 forward/backward/optimizer stages in one
  buffer, and non-finite updates are rejected without partially changing state.
- Explicit host<->device movement through a bounded **staging ring** (up to 8 slots,
  default 1); the [workflow](../../src/workflow.rs) runs a dataset resident (upload
  once) or streamed (bounded chunk); preprocessing (training-fit normalization) is on
  the host; checkpoints (v1) resume at epoch boundaries, and a
  [`Predictor`](../../src/workflow/prediction.rs) does dataset-independent batched
  inference.
- Measured baseline (evidence, not a guarantee): the [M1 RUN-01](m1-forward-inference.md)
  hot region uses 100 compute submissions with zero transfer bytes, allocations,
  pipeline creations, host waits between kernels, and device-idle calls;
  [M5](m5-gpu-resident-execution.md) measured ~1,540 vs ~1,304 updates/s (M4) for batch
  32, width 128, 1,000-update windows on an Intel Arc Pro B50 (driver 101.9175).

The current hard constraints that shape the ordering (H1-H9; renumbered so they do not
collide with the step IDs in the [step menu](#step-menu-candidate-extensions)):

| # | Constraint | Source of constraint |
|---|---|---|
| H1 | Rank 1/2, FP32, dense, row-major tensors only | `Shape`, `Tensor` |
| H2 | One hidden block in the MLP; no depth, residual, or normalization | `Mlp::compile` |
| H3 | Per-element GEMM; no shared-memory tiling, no tensor cores | `linear.comp`, `training.comp` |
| H4 | One GPU, one compute queue, one shared timeline | `Context` |
| H5 | Fixed batch shape per plan; partial batch masked | `Plan`, `TrainingPlan` |
| H6 | Preprocessing (normalization) on the host | `Dataset::visit` |
| H7 | No convolution, pooling, attention, recurrence, or embedding | `Kernel` set |
| H8 | Synchronous workflow (per-update wait); M7 07b deferred, 07c/07d pending | [M7 07b/c/d](m7-async-overlap.md) |
| H9 | `maxStorageBufferRange` bounds the parameter/activation arena | `Buffer::requirements` |

## Ordered development steps

Respecting the project's stated philosophy - optimize the execution of what exists
before adding model breadth ("deeper networks are a possible future workload, not a
prerequisite for execution optimization") - and the fact that the tiled GEMM gates most
matrix-heavy work:

### Step 1 - Close the M6/M7 evidence and land M8 (v1.0)

- Verify [M6](m6-kernel-optimization.md) OBS-06 per-stage timings and the parallel
  loss/finiteness reduction on the reference GPU; take the remaining kernel items only
  where the per-op map justifies them, one at a time.
- [M7](m7-async-overlap.md): SYNC-07a is implemented and pending GPU verification; 07b
  is deferred by a written decision; 07c/07d are the only open overlap items and are
  not required for M8 (they matter for large streamed training).
- [M8](m8-real-world-demo.md): STAB-08a/b, DEMO-08, API-08 and RELEASE-08, the v1.0
  release. It is independent of the extension steps below.

### Step 2 - C1: tiled GEMM with fused bias/activation (foundational)

- Shared-memory (local-memory) tiled GEMM in the `Linear` kernel and the training
  forward, with bias + activation fused in the epilogue (**A3**). The current kernels
  ([`linear.comp`](../../shaders/linear.comp), [`training.comp`](../../shaders/training.comp))
  are bandwidth- and occupancy-limited rather than FLOP-limited at the shapes in use;
  the tiled GEMM is the single change that improves every matrix-heavy workload, and it
  is the prerequisite the [architecture](../architecture.md#compilation-and-execution)
  has already named.
- Accept only on a matched before/after per-op time from OBS-06 with unchanged M2/M3
  tolerances.
- Then **C2**: work-group sizing tuned per op from measurements; then **C3**: FP16/BF16
  storage with FP32 accumulate (`shaderFloat16`), re-checking every op against the FP64
  reference (the cancellation-sensitive ops-1/forward and the Gaussian distance are the
  risk points).

### Step 3 - Pick one application vertical

- **A1: deeper MLP / autoencoder.** Cheapest new model shape: stacked `Linear`+`ReLU`
  blocks need a small fixed pool of per-layer activation buffers (multi-scratch, not
  general storage), which removes H2 without a graph compiler, and no GEMM. A decoder is
  a mirrored MLP, so autoencoders are the same step. Proves the multi-scratch plan
  before the larger CNN work.
- **B1 + A4 + A5 + E2: a small CNN on an image dataset.** Highest breadth (image +
  video): rank-4 shapes, a direct small-kernel convolution (3x3, 3x3x3, bandwidth-
  friendly, avoiding the `im2col` intermediate and keeping the `[B,M,D]`-avoidance
  discipline already applied to the RBF), pooling/normalization, and host decode to a
  device tensor. Reuses the streaming bounded-buffer model.
- Whichever is picked, it is accepted against the M2/M3 FP64 references at the
  documented tolerance, and it validates the extension machinery for the steps below.

### Step 4 - Grow into the vertical

- **E3: video frame pipeline** (decode on the host, a frame is a bounded chunk, the
  staging ring bounds in-flight frames, timeline-defined ordering) once the CNN exists.
- **B1/B2: 3D point/voxel/mesh kernels** (kNN, voxelization, farthest-point sampling,
  radial features, marching-cubes-style table lookups) as a second, RBF-adjacent
  vertical.
- **Real-time inference rates** measured per model on the reference GPU: small models
  are plausible today (the [M4 PERF-04](m4-scalable-training.md#perf-04-measurements)
  sweep measured over 290,000 resident training rows/s for all three models at batch
  1,024, and a forward pass is cheaper than that training step); larger models depend on
  C1/C3. A hard real-time guarantee additionally needs a measured bounded worst-case
  (queue depth, in-flight transfers), which the bounded staging ring and timeline
  already support.

### Deferred until a concrete need

- **A7** attention: needs C1 plus FP32 precision care; only with a concrete small-
  attention workload.
- **A8** recurrent: the time dimension is sequential and stateful, which fights the
  fixed-shape, parallel-dispatch model; short bounded sequences only.
- **D3** typed graph compiler: only when a model needs composition/branching the fixed
  dispatch list cannot express.
- **D1** (M7 07c/07d): only for large streamed training.

## Step menu (candidate extensions)

The ordered steps above are the plan; these tables are the full menu they draw from.
Each item is an observable change to a named component with its dependencies and the
measurement that would justify it. "Payoff" is breadth of application unlocked, not raw
speed; effort is relative to the existing surface, not absolute.

### Axis A - Layer and model-family operations

| ID | Extension | Feasible? | Effort / payoff | Depends on |
|---|---|---|---|---|
| A1 | Deeper MLP (stacked `Linear`+`ReLU`, N blocks) | Yes | Low / Medium | Multi-scratch plan (removes H2) |
| A2 | More activations (GELU, SiLU, tanh, sigmoid) as GEMM epilogues | Yes | Low / Low-Medium | A3 (fusion) |
| A3 | Fuse bias+activation into the `Linear` epilogue | Yes | Medium / Medium | Land with C1 |
| A4 | Convolution (conv2d/conv3d, small kernels) | Yes | Medium-High / High | B1; C1 for large K |
| A5 | Pooling (max/avg) and normalization (Batch/Layer/Group) | Yes | Medium / Medium | B1; a parallel reduction (M6 pattern) |
| A6 | Embedding lookup (gather from a table) | Yes | Low / Low | - |
| A7 | Attention block (`softmax(QK^T)V`) | Yes, with caveats | High / Medium | C1; FP32 precision care |
| A8 | Recurrent cell (GRU/LSTM) over short sequences | Yes, awkward | High / Low | A1; host- or unrolled loop |

Notes.
- **A4** is the single highest-breadth item because it opens image and video. For small
  kernels (3x3, 3x3x3) a **direct convolution kernel** (each output pixel accumulates
  over the kernel window times channels) is bandwidth-friendly and matches the existing
  `8 x 8` tiled pattern; `im2col`-to-GEMM is simpler to verify but materializes a large
  intermediate and is the wrong shape for the `[B,M,D]`-avoidance discipline already
  applied to the RBF. Conv is also the main consumer of **C1**: a tiled GEMM and a
  direct conv are the two kernels that must be efficient before CNNs are worth it.
- **A7** is feasible but the worst throughput-per-effort here: two GEMMs and a softmax,
  memory quadratic in sequence length, and a high FP32 cost without tensor cores. Only
  justified by a concrete small-attention workload.
- **A8** is structurally awkward in a fixed-shape plan (time is a sequential, stateful
  dimension); supported only for short, bounded sequences, low payoff.

### Axis B - Tensor representation

| ID | Extension | Feasible? | Effort / payoff | Depends on |
|---|---|---|---|---|
| B1 | Rank 3/4 shapes (e.g. `[N,C,H,W]`) with row-major strides | Yes | Medium / High (prerequisite) | - |
| B2 | Strided views and slicing (crops, windows, channel slices) | Yes | Medium / Medium | B1 |
| B3 | Sparse or semi-structured storage | Marginal | High / Low | - |

Notes.
- **B1** is the prerequisite for A4/A5 and for any image, video, or 3D workload. It is
  a contained change to [`Shape`](../../src/tensor.rs) (generalize `[usize; 2]` to a
  small fixed rank with a stride/offset) plus the kernel index math; it does not change
  the transfer path (bytes are still contiguous).
- **B2** enables moving crops/windows to the GPU and avoids host copies for
  sliding-window features; optional until a workload needs it.
- **B3** is not recommended: sparsity pays off only at scale and complicates the
  verification model; the RBF already captures the radial/sparse-ish niche without it.

### Axis C - Precision and kernel efficiency

| ID | Extension | Feasible? | Effort / payoff | Depends on |
|---|---|---|---|---|
| C1 | Shared-memory (local-memory) **tiled GEMM** with fused bias/activation | Yes | Medium / High (foundational) | OBS-06 per-op map |
| C2 | Work-group sizing tuned per op from measurements | Yes | Low / Medium | OBS-06 ([M6 KERN-06a](m6-kernel-optimization.md#kern-06a-work-group-configuration)) |
| C3 | FP16/BF16 storage with FP32 accumulate (`shaderFloat16`) | Yes | Medium / Medium | C1; per-op tolerance re-check |
| C4 | Tensor cores via `VK_NV_cooperative_matrix` | No (vendor-specific) | - / - | Out of scope (see [non-goals](#non-goals)) |

Notes.
- **C3** halves activation/weight traffic. It requires enabling the `shaderFloat16`
  device feature and re-checking every op against the FP64 reference at the documented
  tolerance. It is a follow-on to C1, not a substitute.
- **C4** is deliberately out of scope: NVIDIA-specific, experimental, and conflicts
  with the cross-vendor target; the tiled GEMM reaches a large fraction of the benefit
  on any vendor.

### Axis D - Execution and scheduling

| ID | Extension | Feasible? | Effort / payoff | Depends on |
|---|---|---|---|---|
| D1 | Overlap transfer with compute (streaming) | Yes | Medium / Medium | [M7 07c/07d](m7-async-overlap.md) |
| D2 | Double/triple-buffered compute across plans | Yes | Medium / Low-Medium | M5 scheduler |
| D3 | Typed graph compiler (fusion, storage reuse, derived barriers) | Yes | High / Medium | C1; see [architecture](../architecture.md#proposed-graph-compilation) |
| D4 | Multiple plans resident and interleaved on one device | Yes | Medium / Low-Medium | Descriptor set pooling |
| D5 | Multi-GPU data/model parallelism | No (no collectives) | - / - | Out of scope (see [non-goals](#non-goals)) |

Notes.
- **D1** is already scoped as [M7 07b/c/d](m7-async-overlap.md): 07b is deferred by a
  written decision until 07c or 07d lands; it matters mainly for large streamed
  training, not for inference.
- **D3** is the long-term generalization the architecture already proposes; high effort
  and only worth it once a concrete model needs composition/branching that the fixed
  dispatch list cannot express. It is not a prerequisite for A1-A5.
- **D5** is out of scope: Vulkan has no built-in GPU-GPU collectives, so real multi-GPU
  would mean explicit buffer copies and reductions with poor bandwidth, which conflicts
  with the "minimal host-device transfer" goal.

### Axis E - Data and I/O

| ID | Extension | Feasible? | Effort / payoff | Depends on |
|---|---|---|---|---|
| E1 | Move preprocessing (normalize, scale, channel order) to a GPU kernel | Yes | Low-Medium / Medium | B1 (for image tensors) |
| E2 | Image decode + upload path (host decoder to a device tensor) | Yes | Low-Medium / Medium | B1 |
| E3 | Video frame pipeline (decode -> preprocess -> feature) | Yes | Medium / High | B1, E1, A4 |
| E4 | Direct host-visible (coherent) upload path for small/bounded writes | Yes | Low / Low | Existing staging already suffices |

Notes.
- Vulkan has no image-decode API, so **E2/E3** keep decoding on the host (a standard
  decoder) and treat the decoded frame as a bounded tensor upload. The existing bounded
  staging ring and the streaming chunk model are a natural frame pipeline: one frame is
  a chunk, slots are bounded, and the transfer/compute ordering is already
  timeline-defined.
- **E1** removes the host preprocessing pass (H6) once image tensors exist; until then
  host preprocessing is fine and cheaper to verify.

## What gates what

```text
OBS-06 per-op map (M6)
    \
     C1 tiled GEMM  ---->  C3 FP16 storage
          |
          +--> A1 deeper MLP (cheap, via multi-scratch, no GEMM needed)
          |
          +--> B1 rank-4 shapes --> A4 conv / A5 pool+norm --> E2/E3 image+video
          |
          +--> A7 attention (only with a concrete workload)

M7 07c/07d (D1) is independent and matters for large streamed training.
```

The single most important ordering fact: **C1 (tiled GEMM) is the prerequisite for
almost every matrix-heavy application.** A1 (deeper MLP) and the RBF head benefit from
it; A4 (conv) and A7 (attention) depend on it; B1 (rank-4) is the representation
prerequisite for conv/pool/image/video. Everything else is either cheap and independent
(A1, A6, A2) or out of scope (C4, D5, B3).

## Application fit

Why the verticals are ordered the way they are. Verdicts: **Now** (works today),
**Near** (one cheap enabler), **Enabled** (needs a named step), **Out** (not a fit /
out of scope).

| Application | Verdict | Enablers needed |
|---|---|---|
| Tabular regression/classification | Now | - |
| Deep MLP / autoencoder | Near | A1 (+ C1) |
| CNN / image classification | Enabled | B1, A4, A5, C1, E2 |
| Small transformer / attention | Enabled (cautious) | A7, C1 |
| Recurrent (GRU/LSTM) | Enabled (low fit) | A8 |
| Video (frame features / flow) | Enabled | B1, A4, (A5/C1), E2/E3 |
| 3D point/voxel/mesh ops | Enabled | B1, (B2) |
| 3D SfM / bundle adjustment | Out | - |
| Real-time inference (small) | Now | - (C1 for larger) |
| Scientific surrogates / RBF | Now | - |
| Embedding generation | Now | - |

- **Tabular regression/classification - Now.** The current sweet spot, already verified:
  HIGGS (10M rows), Concrete Strength, Wine Quality, Iris, MNIST-as-784-d
  ([M2](m2-training.md), [M3](m3-classification-and-checkpoints.md),
  [M4](m4-scalable-training.md)). MLP and RBF with MSE/CE and SGD/AdamW, resident or
  streamed, with checkpoints and a `Predictor`. No extension needed; this is the v1.0
  story.
- **Deep MLP / autoencoder - Near.** A1 (multi-scratch), benefits from C1. The M2
  "real image reconstruction" fixture is an autoencoder over flattened pixels; a
  decoder is a mirrored MLP.
- **CNN / image classification - Enabled.** B1 + A4 + A5 + C1 + E2. The natural next
  model family and the main new vertical after v1.0; the bounded-buffer,
  explicit-transfer, measured-correctness model transfers directly to image batches.
- **Small transformer / attention - Enabled (cautious).** A7 on top of C1 with careful
  FP32 precision; the worst throughput-per-effort on this list without tensor cores.
  Only with a concrete workload; do not build attention speculatively.
- **Recurrent (GRU/LSTM) - Enabled (low fit).** A8; the time dimension fights the
  fixed-shape, parallel-dispatch model; short bounded sequences only, not recommended
  absent a specific need.
- **Video - Enabled.** A frame is a chunk; the staging ring bounds in-flight frames;
  ordering is timeline-defined. Per-frame feature extraction (a small CNN) is the
  primary use; frame differencing / optical-flow primitives need B1/A4 without a deep
  net; short-clip classification is the weakest fit. Decode stays on the host.
- **3D reconstruction and point/mesh work - Mixed.** Point-cloud/voxel ops (kNN,
  voxelization, farthest-point sampling, radii/radial features) are a strong,
  RBF-adjacent fit needing B1 (+B2 for windows); meshing (marching cubes) and
  surface/edge ops are good fits as compute kernels needing B1; monocular depth /
  feature matching via a small CNN reduces to the CNN item at low resolution;
  SfM/bundle adjustment is a poor fit (iterative nonlinear least squares with irregular
  structure and per-iteration control flow) and out of scope.
- **Real-time inference - Now (small), Enabled (larger).** The steady-state inference
  path already has the core real-time properties (fixed-shape plans, GPU-resident
  parameters, zero-transfer hot region per [M1 RUN-01](m1-forward-inference.md)), and
  the `Predictor` does batched checkpoint-driven inference. For small models the
  ceiling is the per-element GEMM and FP32, not transfers or synchronization; for
  larger models it is C1/C3. The synchronous training workflow (H8) is irrelevant to
  inference latency; real-time use is not blocked by M7 07c/07d.
- **Scientific surrogates / RBF - Now.** A first-class Gaussian radial-basis feature
  map with data-fitted centers/widths is unusual in mainstream frameworks: surrogate /
  metamodeling of expensive simulations, interpolation and scattered-data fitting, and
  anomaly scoring via reconstruction error or RBF density. A credible niche identity
  alongside tabular ML.
- **Embedding / similarity - Now (feature side).** Producing fixed-size embeddings is
  supported today; nearest-neighbor search is a host concern, the runtime's role being
  fast, GPU-resident embedding generation.

## Non-goals

- **General-purpose framework / autodiff.** The runtime keeps fixed dispatch sequences
  and checked shapes; a general graph is only a future option (D3) if a concrete model
  needs it.
- **Multi-GPU / distributed (D5).** No Vulkan collectives; explicit copies would
  violate the minimal-transfer goal.
- **Tensor-core path (C4).** Vendor-specific and experimental; the tiled GEMM reaches
  most of the benefit cross-vendor.
- **Sparsity (B3).** Not worth the verification cost at current scale.
- **Large language / heavy FP32 training workloads.** Out of reach without tensor cores
  and multi-GPU; not a target.
- **SfM / bundle-adjustment and other iterative nonlinear optimizers.** Poor structural
  fit.

## Step acceptance policy

Consistent with the milestones: a step is accepted only with a matched before/after on
the reference GPU, correctness against the M2/M3 FP64 references at the documented
tolerance, and unchanged [M1 RUN-01](m1-forward-inference.md) hot-path counters where
the inference path is touched. Record hardware, driver, dimensions, warm-up and
transfer costs. Report unavailable hardware or an unmeasured result as **unverified**,
never as passed. This plan makes no performance claims; the C1/C3/A4 expectations are
hypotheses to be confirmed by OBS-06 and the reference-GPU measurements.

## References

- [Architecture](../architecture.md) - normative design and the proposed graph/precision
  directions.
- [M1](m1-forward-inference.md) / [M2](m2-training.md) / [M3](m3-classification-and-checkpoints.md) /
  [M4](m4-scalable-training.md) - current model, training, dataset and workflow surface.
- [M5](m5-gpu-resident-execution.md) - resident scheduler and measured M4/M5 throughput.
- [M6](m6-kernel-optimization.md) - per-stage instrumentation (OBS-06) and kernel work items.
- [M7](m7-async-overlap.md) - transfer overlap (07a done; 07b deferred; 07c/07d pending).
- [M8](m8-real-world-demo.md) - v1.0 and end-to-end demonstration (next milestone).