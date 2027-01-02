# Next development steps (roadmap)

**Status:** Planning. Converted from the extension and application research review: the
as-is analysis became the [starting point](#starting-point), and the feasible
directions became [ordered development steps](#ordered-development-steps). It is not a
requirement change and does not alter any milestone's acceptance criteria. Each step
becomes its own milestone specification with a stable ID, an observable acceptance
criterion and explicit exclusions before implementation, per the
[crate specification](README.md) process. Adaptive training now takes
precedence over [M8](m8-real-world-demo.md), replay, and model expansion.
The numbered steps below are secondary tracks, not gates for adaptive
delivery. Re-score them against the adaptive workload.

**Re-score note (reference GPU):** the OBS-06 per-stage map has been captured on the
Intel Arc Pro B50 reference GPU together with the KERN-06d verification (M6). On the
test fixture every training op costs 4-8 microseconds per update and no op dominates, so
the per-op map does not change the ordering: tiled GEMM / the general compute
abstraction (C1) stays after the public-surface and release work (M8), and M7 overlap
(07b/07c/07d) remains unmeasured because those items are not implemented. The second
pass below revises part of this conclusion.

**Re-score note (code and feature review, second pass):** a review of the implemented
surface (`src/`, `shaders/`, the M5-M8 specs) and of the Khronos feature structs changed
the plan in four ways, each recorded where it lands. (1) The original
single-combination resident path now covers all twelve combinations and
is reachable from the workflow; compact metrics remain open. (2) The OBS-06 map that
justifies C1 was captured on a small fixture, so C1 is now gated on a production-shape
re-measurement rather than on the fixture map alone. (3) The precision items are
feature-gated rather than extension-gated, but 16-bit storage is optional until Vulkan
1.4 and BF16 is not core in 1.2, 1.3 or 1.4 - it is still `VK_KHR_shader_bfloat16`
(axis C). (4) The repository has no CI, no license file and no changelog, which is now
a named item rather than an assumption (axis G). The ordering of the application
verticals is unchanged.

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

The current hard constraints that shape the ordering (H1-H12; renumbered so they do not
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
| H10 | At most four storage-buffer bindings per dispatch, and the training dispatch uses all four | [`Dispatch::slots`](../../src/plan.rs), `Device::new` limit check |
| H11 | Closed: resident execution covers all 12 model/loss/optimizer combinations and is reachable from the workflow via `Config::resident_replay` | [`ResidentTraining::bind`](../../src/training/resident.rs), [`workflow::Config`](../../src/workflow.rs) |
| H12 | Only `timelineSemaphore` and `synchronization2` are enabled; optional 1.2/1.3 features are probed, not enabled | `Device::new`, `DeviceInfo::enabled_features` |

## Ordered development steps

### Primary track - Adaptive training

1. Land and verify same-dataset resume with resident data and bounded
   streaming. Publish the optimizer state and controller decision before
   notifying callers.
2. Explicit extension with training-only shards and frozen parent transforms
   is implemented. Compare against retraining from scratch before claiming a
   quality or cost advantage.
3. The [first real-data benchmark](adaptive-training.md#real-data-benchmark)
   compares extension with retraining. Next, benchmark a genuine incoming
   cohort with an independent audit split. Bring replay and compact metrics
   back only if profiling justifies them. The fixed-rate runner remains a
   comparison, not a compatibility gate.

See [STAT-09 through DEMO-09](adaptive-training.md) for acceptance checks.

Respecting the project's stated philosophy - optimize the execution of what exists
before adding model breadth ("deeper networks are a possible future workload, not a
prerequisite for execution optimization") - and the two measured facts that order the
work: the resident-execution path that removes the per-update host wait is implemented
and reachable from the workflow (H11 closed), and the tiled GEMM gates most matrix-heavy
work once it is worth building:

### Step 1 - Close the M6/M7 evidence and land M8 (v1.0)

- Verify [M6](m6-kernel-optimization.md) OBS-06 per-stage timings and the parallel
  loss/finiteness reduction on the reference GPU; take the remaining kernel items only
  where the per-op map justifies them, one at a time.
- [M7](m7-async-overlap.md): SYNC-07a is implemented and pending GPU verification; 07b
  is deferred by a written decision; 07c/07d are the only open overlap items and are
  not required for M8 (they matter for large streamed training).
- [M8](m8-real-world-demo.md): STAB-08a/b, DEMO-08, API-08 and RELEASE-08, the v1.0
  release. It is independent of the extension steps below.
- The two written decisions that change what the frozen API claims are now resolved: the
  M5 closeout scope extends the resident path beyond MLP/MSE/SGD (STATE-05), and the
  resident path is reachable from the workflow (FLOW-05). Record them as written decisions
  **before** STAB-08a freezes the surface; M6's entry gate already demands the first decision.
- Fold the release hygiene M8 does not yet name into RELEASE-08: a `LICENSE` file, a
  `CHANGELOG.md`, and a CI lane. The CPU gate is already green (14 host tests pass, the
  13 GPU tests are `#[ignore]`d), and `DeviceOptions::allow_software` makes a
  software-Vulkan CI lane possible without dedicated hardware.

### Step 2 - Adaptive training, compact metrics and production measurements

- **F9: [Adaptive training and additional data](adaptive-training.md).**
  Start with host error statistics and paired progress decisions, then
  durable restart and explicit extension from best. Integrate replay only
  after local batch position is independent of optimizer age. Finish with
  matched regression and classification trials. This track needs neither
  C1 nor a device-side schedule; it does not block production profiling.
  Evaluate quality and total cost separately from kernel speedups.

- **Why ahead of C1:** the resident scheduler is the only mechanism that removes the
  per-update host wait (H8), and it is the cheapest large win available - the training
  kernel already takes the model, loss, optimizer and stage layout as constants, so
  parity is binding and arena-layout work rather than new kernels. It also unblocks M7
  SYNC-07c, which the M7 spec scopes against FLOW-05.
- **STATE-05 parity** (done): `ResidentTraining::bind` now covers every model, loss and
  optimizer combination the streaming path supports, so the default `Config` (MLP + AdamW)
  trains through the resident path.
- **METRIC-05:** a compact device-side metric summary so a window of updates does not
  download per-step losses.
- **FLOW-05** (done): the resident path is reachable from `Config::fit` behind the
  `resident_replay` option, so the workflow can submit a whole window with one
  `vkQueueSubmit2` and one host wait.
  Resolve the naming collision in the docs while doing it: the workflow's `Mode::Resident`
  means *dataset* residency, not M5 replay.
- **Re-measure OBS-06 at production shapes** (HIGGS/MNIST dimensions, batch 1,024+)
  before committing to C1 or C3. The existing map is a 512-row, 32-hidden, 2-output
  fixture on which every op costs 4-8 microseconds and none dominates, which cannot rank
  the options. This measurement is the gate for Step 3.
- **Cheap training-quality items** that improve the existing v1.0 story without new
  breadth (axis F): a device-side learning-rate schedule (the resident path binds one
  constant LR for the whole window), gradient clipping, and SGD momentum.
- Accept on a matched before/after throughput and latency measurement on the reference
  GPU, with unchanged M2/M3 tolerances and unchanged M1 RUN-01 hot-path counters.

### Step 3 - C1: tiled GEMM with fused bias/activation (foundational)

- Shared-memory (local-memory) tiled GEMM in the `Linear` kernel and the training
  forward, with bias + activation fused in the epilogue (**A3**). The current kernels
  ([`linear.comp`](../../shaders/linear.comp), [`training.comp`](../../shaders/training.comp))
  are bandwidth- and occupancy-limited rather than FLOP-limited at the shapes in use;
  the tiled GEMM is the single change that improves every matrix-heavy workload, and it
  is the prerequisite the [architecture](../architecture.md#compilation-and-execution)
  has already named.
- **Prerequisite for the verticals below:** a `Dispatch` carries at most four
  storage-buffer bindings (H10) and one arena per plan is bounded by
  `maxStorageBufferRange` (H9). Lifting either needs `descriptorIndexing` or
  `bufferDeviceAddress`, both core Vulkan 1.2 and therefore feature-gated rather than
  extension-gated (H12). Decide which before A1/A4, not during.
- Accept only on a matched before/after per-op time from a **production-shape** OBS-06
  map (Step 2) with unchanged M2/M3 tolerances. If that map shows launch overhead or
  transfer rather than the GEMM dominating, do the fusion and batching work (A3, M7
  07c) first and re-score this step.
- Then **C2** only where the production-shape map shows a specific op dominating: with
  every op at 4-8 microseconds on the measured fixture, per-op work-group tuning cannot
  reorder the plan, so C2 is a targeted fix rather than a step. Then **C3**: FP16
  storage with FP32 accumulate, probe-gated (see axis C), re-checking every op against
  the FP64 reference (the cancellation-sensitive op-1/forward and the Gaussian distance
  are the risk points).

### Step 4 - Pick one application vertical

- **A1: deeper MLP / autoencoder.** Cheapest new model shape: stacked `Linear`+`ReLU`
  blocks need a small fixed pool of per-layer activation buffers (multi-scratch, not
  general storage), which removes H2 without a graph compiler, and no GEMM. A decoder is
  a mirrored MLP, so autoencoders are the same step. Proves the multi-scratch plan
  before the larger CNN work. It needs the H10/H9 binding and arena bound lifted first
  (Step 3), because a stacked model with per-layer activations exceeds four storage-buffer
  bindings per dispatch.
- **B1 + A4 + A5 + E2: a small CNN on an image dataset.** Highest breadth (image +
  video): rank-4 shapes, a direct small-kernel convolution (3x3, 3x3x3, bandwidth-
  friendly, avoiding the `im2col` intermediate and keeping the `[B,M,D]`-avoidance
  discipline already applied to the RBF), pooling/normalization, and host decode to a
  device tensor. Reuses the streaming bounded-buffer model. A conv dispatch needs input,
  weights, bias, output and an accumulator, so it also depends on the H10 lift.
- Whichever is picked, it is accepted against the M2/M3 FP64 references at the
  documented tolerance, and it validates the extension machinery for the steps below.

### Step 5 - Grow into the vertical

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
- **C5** INT8/quantized inference: cross-vendor standard and core in Vulkan 1.3, but it
  changes numerics and needs a calibration story plus a tolerance re-check; only with a
  concrete bandwidth-bound workload.
- **BF16** storage: `VK_KHR_shader_bfloat16` (registered extension 142, ratified
  2024-04-09), which adds `VkPhysicalDeviceShaderBfloat16FeaturesKHR` with
  `shaderBFloat16Type`, `shaderBFloat16DotProduct` and `shaderBFloat16CooperativeMatrix`.
  It is not promoted into Vulkan 1.4 core, so it stays an extension to request by name on
  top of `SPV_KHR_bfloat16`. FP16 (C3) comes first: it needs no new extension.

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
| C3 | FP16 storage with FP32 accumulate (`shaderFloat16` + `storageBuffer16BitAccess`) | Yes, feature-gated | Medium / Medium | C1; per-op tolerance re-check; device probe with FP32 fallback |
| C4 | Tensor cores via `VK_NV_cooperative_matrix` | No (vendor-specific) | - / - | Out of scope (see [non-goals](#non-goals)) |
| C5 | INT8 weights/activations (`shaderInt8`, `storageBuffer8BitAccess`, `shaderIntegerDotProduct`) | Yes, feature-gated | Medium / Medium | C1; calibration and tolerance story |

Notes.
- **Feature availability (verified against the Khronos registry).** `shaderFloat16`,
  `shaderInt8`, `descriptorIndexing`, `storageBuffer8BitAccess`,
  `uniformAndStorageBuffer8BitAccess` and `bufferDeviceAddress` are members of
  `VkPhysicalDeviceVulkan12Features` (core Vulkan 1.2); `shaderIntegerDotProduct`,
  `subgroupSizeControl` and `computeFullSubgroups` are members of
  `VkPhysicalDeviceVulkan13Features` (core Vulkan 1.3). The crate already requires
  Vulkan 1.3, so C3, C5 and the descriptor-indexing / buffer-address options are
  **feature gating plus device-selection checks, not new extensions**. Two caveats that
  change the plan: 16-bit *storage-buffer members* need `storageBuffer16BitAccess` from
  `VkPhysicalDevice16BitStorageFeatures` (VK_KHR_16bit_storage, promoted to Vulkan 1.1),
  which is **optional** on Vulkan 1.1-1.3 and required only from Vulkan 1.4 - so C3 must
  probe it and degrade to FP32 rather than assume it; and BF16 is a member of **neither**
  the 1.2 nor the 1.3 feature struct, nor of `VkPhysicalDeviceVulkan14Features`, so it
  stays an extension: `VK_KHR_shader_bfloat16` (registered extension 142, ratified
  2024-04-09), which adds `VkPhysicalDeviceShaderBfloat16FeaturesKHR` with
  `shaderBFloat16Type`, `shaderBFloat16DotProduct` and `shaderBFloat16CooperativeMatrix`
  on top of `SPV_KHR_bfloat16`. Subgroup operations are core from Vulkan 1.1
  (`VkPhysicalDeviceSubgroupProperties`,
  `VkPhysicalDeviceVulkan11Properties::subgroupSupportedOperations`); probe
  `supportedOperations` and never assume a width or an operation set, consistent with the
  architecture's existing rule.
- **C3** halves activation/weight traffic. It requires enabling `shaderFloat16` **and**
  `storageBuffer16BitAccess` where available, and re-checking every op against the FP64
  reference at the documented tolerance. It is a follow-on to C1, not a substitute.
- **C5** cuts weight traffic further and is cross-vendor standard, but it changes
  numerics: it needs a calibration story, a tolerance re-check and a documented FP32
  fallback. Deferred until a concrete bandwidth-bound workload justifies it.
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

### Axis F - Training quality and algorithmic completeness

Work on the models and training paths that already exist. It improves the v1.0 tabular
story rather than adding breadth, which is why most of it sits in Step 2 rather than in a
later step.

| ID | Extension | Feasible? | Effort / payoff | Depends on |
|---|---|---|---|---|
| F1 | Resident-path parity: the remaining 11 model/loss/optimizer combinations | Yes | Medium / Medium | [M5 STATE-05](m5-gpu-resident-execution.md); H10/H11 |
| F2 | Resident path reachable from the workflow behind an explicit option | Yes | Low / Medium | F1; [M5 FLOW-05](m5-gpu-resident-execution.md) |
| F3 | Compact device-side metric summary (no per-step download) | Yes | Low / Medium | [M5 METRIC-05](m5-gpu-resident-execution.md); M6 reduction pattern |
| F4 | Device-side learning-rate schedule (step/epoch/plateau) | Yes | Low / Medium | - |
| F5 | Gradient clipping (global norm or per-parameter) | Yes | Low / Low-Medium | - |
| F6 | SGD momentum / Nesterov; weight-decay decoupling checks | Yes | Low / Low-Medium | - |
| F7 | More losses and metrics (Huber, MAE; accuracy/F1 on device) | Yes | Low-Medium / Medium | F3 |
| F8 | Device-side RNG, dropout, label smoothing | Yes | Medium / Low-Medium | a deterministic device RNG consistent with the host `seed` |
| F9 | [Adaptive error limits, plateau control and additional training shards](adaptive-training.md) | Proposed | Medium / High | M3 state, M4 evaluation and data; F1/F2 for replay only |

Notes.
- **F1/F2 have landed** (Step 2), closing the functional gap in the release story rather
  than adding a feature: the default `Config` is MLP + AdamW + `Mode::Resident`, and
  `ResidentTraining::bind` now accepts every model, loss and optimizer combination, so
  "GPU-resident execution" is a workflow capability, not only a low-level API one. The
  honest v1.0 claim now includes the M5 replay scheduler, not just the streamed or
  per-update-resident path.
- **F4-F6** are kernel-constant and arena-layout changes: the training kernel already
  reads the stage layout and hyperparameters as constants, and the resident control
  record already carries the learning rate as bits in a dynamic slot. They need a
  matched before/after on the M2/M3 FP64 references, not new correctness arguments.
- **F8** is a verification question before it is a performance one: a device-side RNG
  must reproduce the host `seed` contract and the checkpoint resume semantics, so it is
  only worth it once a workload needs it.

### Axis G - Verification, CI and release engineering

Not a capability axis, but the cheapest risk reduction available and a prerequisite for
honest cross-vendor claims. Verified gaps: no `LICENSE`, no `CHANGELOG.md`, no CI
configuration, `.gitignore` covers only `/target/`, and `Cargo.toml` carries no
`description`, `license`, `repository`, `keywords` or `categories`.

| ID | Extension | Feasible? | Effort / payoff | Depends on |
|---|---|---|---|---|
| G1 | CI lane: fmt, strict Clippy, CPU tests, software-Vulkan GPU tests | Yes | Low / Medium | `DeviceOptions::allow_software` |
| G2 | `LICENSE`, `CHANGELOG.md`, crate metadata, `.gitignore` coverage for generated reports | Yes | Low / Low | - |
| G3 | Property tests for the checkpoint and dataset parsers (round-trip, truncation, bad CRC) | Yes | Low / Medium | - |
| G4 | A shared host reference oracle used by tests and benches instead of per-test copies | Yes | Medium / Medium | - |
| G5 | Benchmark regression tracking: per-op and end-to-end, published per run | Yes | Medium / Medium | OBS-06 |
| G6 | Cross-vendor smoke suite (STAB-08c) made runnable, not only documented | Yes | Medium / Medium | G1; hardware |

Notes.
- **G1** is the only way to catch GPU regressions without dedicated runners: the crate
  already admits software Vulkan through `allow_software`, so a CI lane can run the
  correctness suites (slow but real) while hardware runs carry the performance gates.
  Keep software runs out of the performance gates, per VK-01 ("software Vulkan is opt-in
  for debugging, never a silent fallback").
- **G4** matters because correctness is currently re-derived per test; one oracle module
  would make the M2/M3/M5 tolerances comparable and the FP64 references auditable.
- **G5** turns the one-off OBS-06 map into a regression signal, which is what the step
  acceptance policy below already requires but nothing currently enforces.

## What gates what

```text
M3 checkpoints + M4 workflow --> STAT-09 --> CTRL-09 --> STATE-09
    STATE-09 + resident binding changes --> FLOW-09 --> DEMO-09

M5 STATE-05 / METRIC-05 / FLOW-05 (Step 2, axis F)
    |
    +--> M7 SYNC-07c (queued training at decision boundaries)
    +--> honest resident-throughput claims for the v1.0 story

OBS-06 re-measured at production shapes (Step 2)
    |
    +--> C1 tiled GEMM (+ A3 fused epilogue, A2 extra activations)
    |       |
    |       +--> C3 FP16 storage (probe-gated) --> C5 INT8 (deferred)
    |
    +--> fusion / batching first, if launch overhead dominates instead

H10 four-bindings-per-dispatch cap + H9 arena bound
    |
     +--> descriptorIndexing or bufferDeviceAddress (core Vulkan 1.2, feature-gated)
    |       |
    |       +--> A1 multi-scratch deeper MLP, A4 conv (in+weights+bias+out+acc)

B1 rank-4 shapes --> A4 conv / A5 pool+norm --> E2/E3 image+video

M7 07c/07d (D1) is independent and matters for large streamed training.
G1-G6 (CI, license, property tests, oracle, benchmarks) run alongside every step.
```

The two most important ordering facts: **the resident-execution path (H11) is the cheapest
large win and gates M7 SYNC-07c**, and **C1 (tiled GEMM) is the prerequisite for almost
every matrix-heavy application.** A1 (deeper MLP) and the RBF head benefit from C1; A4
(conv) and A7 (attention) depend on it; B1 (rank-4) is the representation prerequisite
for conv/pool/image/video; and both A1 and A4 additionally need the H10/H9 binding and
arena bound lifted. Everything else is either cheap and independent (A1, A6, A2, F3-F6)
or out of scope (C4, D5, B3).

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
  The earlier caveat that the M5 resident replay path covered only MLP/MSE/SGD and was not
  reachable from the workflow (H11) is resolved: resident replay now covers every
  combination and is reachable via `Config::resident_replay`, so the *throughput* claim for
  this row is no longer bounded by that limit.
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

Two rules added by the code and feature review:

- A performance step is accepted only against a **production-shape** measurement. The
  OBS-06 fixture (512 rows, batch 256, 32 hidden, 2 outputs) is too small to rank
  options: every op lands at 4-8 microseconds and none dominates, so it cannot justify
  C1 over C3 or fusion. Re-measure at HIGGS/MNIST dimensions and batch 1,024+ first.
- A new device capability is accepted only with a **probe and a documented fallback**,
  never assumed present. This extends the architecture's existing "never assume subgroup
  width 32" rule to every optional Vulkan 1.2/1.3 feature the crate does not enable
  today (H12), and it is what makes C3 viable on devices where `storageBuffer16BitAccess`
  is absent.

## References

- [Architecture](../architecture.md) - normative design and the proposed graph/precision
  directions.
- [M1](m1-forward-inference.md) / [M2](m2-training.md) / [M3](m3-classification-and-checkpoints.md) /
  [M4](m4-scalable-training.md) - current model, training, dataset and workflow surface.
- [M5](m5-gpu-resident-execution.md) - resident scheduler and measured M4/M5 throughput.
- [M6](m6-kernel-optimization.md) - per-stage instrumentation (OBS-06) and kernel work items.
- [M7](m7-async-overlap.md) - transfer overlap (07a done; 07b deferred; 07c/07d pending).
- [M8](m8-real-world-demo.md) - v1.0 and end-to-end demonstration (secondary track).
- Khronos registry and Vulkan reference pages, used for the feature-availability facts in
  axis C and the Step 3 binding/arena note:
  [`VkPhysicalDeviceVulkan12Features`](https://registry.khronos.org/vulkan/specs/latest/man/html/VkPhysicalDeviceVulkan12Features.html),
  [`VkPhysicalDeviceVulkan13Features`](https://registry.khronos.org/vulkan/specs/latest/man/html/VkPhysicalDeviceVulkan13Features.html),
  [`VkPhysicalDevice16BitStorageFeatures`](https://registry.khronos.org/vulkan/specs/latest/man/html/VkPhysicalDevice16BitStorageFeatures.html),
  [`VkPhysicalDeviceSubgroupProperties`](https://registry.khronos.org/vulkan/specs/latest/man/html/VkPhysicalDeviceSubgroupProperties.html),
  [`VK_KHR_shader_bfloat16`](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_shader_bfloat16.html),
  [`VkPhysicalDeviceShaderBfloat16FeaturesKHR`](https://registry.khronos.org/vulkan/specs/latest/man/html/VkPhysicalDeviceShaderBfloat16FeaturesKHR.html),
  [`VkPhysicalDeviceVulkan14Features`](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceVulkan14Features.html).
