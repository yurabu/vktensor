# M6: Kernel optimization

**Status:** Draft — corrected during development. [OBS-06](#obs-06-per-stage-instrumentation)
and [KERN-06d](#kern-06d-parallel-loss-and-finiteness) are implemented and verified on the
Intel Arc Pro B50 reference GPU (see [verification status](#verification-status)). The
remaining items are selected and sized from the M4/M5 measurements and the OBS-06
per-stage breakdown, then applied one at a time on the reference GPU.

## Outcome

Lower GPU compute time per update while preserving parameters, moments, losses and
predictions within the documented FP32 tolerance for all 12 model/loss/optimizer
combinations and for the resident path. Do not change the arena layout, stage order,
training semantics, public API or the [M5 resident scheduler](m5-gpu-resident-execution.md).
Optimizations are measured, not presumed: every accepted change requires a matched
before/after on the reference GPU and unchanged [REG-06](#reg-06-correctness-and-regressions)
results.

## Scope and boundaries

Keep FP32, the one-hidden-layer MLP, fixed and trainable RBF, MSE and cross-entropy, SGD
and AdamW, and the M5 resident scheduler. The only mutable surface is the
[training compute shader](../../shaders/training.comp) (compiled with and without
`RESIDENT`) and its work-group configuration in
[`Dispatch::groups`](../../src/plan.rs). Do not add mixed precision, a general GEMM
engine, new layers, multi-GPU, or changes to transfer and host scheduling (those are
[M7](m7-async-overlap.md)). Do not change rejection semantics: a non-finite loss,
gradient or candidate must still freeze the last finite state and latch the first failing
step.

Establish per-op cost and error tolerances **before** optimizing (OBS-06), not after a
missed gate. A change that cannot be shown faster on the reference GPU with unchanged
correctness is reverted or left out.

## Entry gate (M5 closeout)

M6 selects work from measurements, so it starts only when the vertical-slice evidence
exists and the resident path is correct enough to benchmark:

- **STATE-05 parity.** [`ResidentTraining::bind`](../../src/training/resident.rs)
  currently hard-rejects anything but `(Mlp, Mse, Sgd)`. Either (a) extend resident parity
  to all 12 combinations and record REG-05 evidence, or (b) record a written decision that
  M6 benchmarks the MLP/MSE/SGD vertical slice only and defers the rest. State which
  before KERN work is accepted.
- **METRIC-05 / FLOW-05.** The compact per-window summary and workflow integration are
  tracked separately. They are not prerequisites for kernel work but are prerequisites for
  any throughput gate that reads per-window metrics.
- **OBS-05 / PERF-05 evidence.** The paired [M4/M5 runner](../../examples/m5.rs) counters
  (host waits, submissions, payload bytes) and the [M4 PERF-04](m4-scalable-training.md#perf-04-measurements)
  rates are the denominators for the "kernel time dominates" decision below.

If a required GPU or device limit is unavailable, report the affected result
**unverified** and do not relax the gate.

## Work items

### KERN-06a: Work-group configuration

The training kernel is compiled with `local_size_x = 8, local_size_y = 8` and dispatched
at `[cols.div_ceil(8), rows.div_ceil(8)]` (`TILE = 8` in
[device.rs](../../src/device.rs)). For the regression fixture (batch 32, hidden 128)
that is 16 by 4 = 64 work groups of 64 threads. Confirm on the reference GPU whether 32-
or 64-thread groups are preferred and whether the training dispatches are under- or
over-occupied.

Tune the work-group size and the derived `groups()` **per measured per-op cost**, not a
single global value. Keep the limit checks in [`Arena::layout`](../../src/training.rs)
and [`validate_dispatches`](../../src/plan.rs) consistent. Changing the shared `TILE`
also moves the inference kernels (linear/relu/gaussian); if so, re-run M1 checks.

**Verification:** matched before/after per-op times for the three models; M1 inference
regressions if `TILE` changes; unchanged REG-06.

### KERN-06d: Parallel loss and finiteness

op-5 (`p.op == 5u`) currently runs on a **single thread** (`i == 0 && j == 0`). Every
update it serially scans `valid * o` output elements for the loss, then `count`
parameters for the candidate finiteness check. This is the largest per-step serial cost.
Parallelize it as an order-independent reduction:

- Sum the loss terms and AND the per-thread finite-flags (1 means "every parameter this
  thread touched is finite") over disjoint index ranges across a work group, combining
  them with a local-memory (shared) reduction. The combined flag is the AND of all
  threads, so the accept/reject decision (reject if any flag is 0) is order-independent
  and bit-exact. The reported loss is a fixed set of terms reduced without
  floating-point atomics; its partial-sum ordering may differ from the serial reference
  within the documented FP32 tolerance (and is discarded, not written, on the resident
  path).
- Write the loss and the rejection latch from the single root thread, preserving the
  control-record semantics: the resident path writes `Y[2]/Y[3]` only on rejection and
  never writes the accepted step (that is op-9); the non-resident path writes
  `A[status]/A[status+1]` on rejection and `Y[0] = loss` on success.

Do not use floating-point atomics (banned for reductions). Keep the same `finite()`
checks (loss, per-parameter gradient, and the AdamW moment/candidate checks including
`v >= 0`).

**Verification:** for all 12 combinations and both path variants, the per-step loss and
the rejection decision match the serial reference to the [M2](m2-training.md)/[M3](m3-classification-and-checkpoints.md)
tolerance; a forced non-finite at the first, middle and last parameter still latches the
first failing step and leaves the committed state bit-identical.

### KERN-06c: Backward reduction (op-4)

op-4 (`p.op == 4u`) computes the dense gradient as a serial reduction over `valid` rows,
with a `width = min(count, 256)` lane cap, so a single thread accumulates up to `valid`
terms. Where OBS-06 shows op-4 is a top cost, split the batch dimension with a two-stage
local reduction (no FP atomics) or a bounded partials buffer, and keep the per-class
scaling `2.0 / (valid * o)` and the Gaussian width/center derivatives bit-identical.

**Verification:** gradients match the serial reference to the M2 tolerance for all 12
combinations; no new FP atomics; unchanged REG-06.

### KERN-06b: Forward (op-1)

op-1 (`p.op == 1u`) is a naive per-thread dot product over `d` (MLP) or a per-thread
squared-distance over `d` (Gaussian). These are the only cancellation-sensitive kernels.
Only optimize (e.g. wider registers, `d`-split with local combine) when OBS-06 shows op-1
dominates, and verify against an FP64 host reference at the M2 tolerance for each model.

**Verification:** features match the FP64 reference; unchanged REG-06.

### KERN-06e: Classification (op-7) — verify only

op-7 (`p.op == 7u`) is already per-row and serial over `o` classes, which is small. Do
not optimize; record its measured share in OBS-06 so the decision is evidence-based.

## Measurement and acceptance

### OBS-06: Per-stage instrumentation

Extend the existing two-query timestamp pool (top/bottom of the whole plan) to one
before/after pair per training stage, so each submission reports the per-stage GPU
durations: op-0 gather, op-1 forward, op-2 output, op-3 hidden gradient, op-4 backward,
op-5 loss/finiteness, op-6 update, and (when present) op-7/8/9. The pool is sized to the
stage count when timing is enabled and stays off for the resident replay path (which
cannot timestamp a replayed block). Do not insert per-update host readbacks into the
optimized path; read the pool once per submission.

Report the per-stage breakdown separately for the M4 one-step plan (the measurement and
oracle vehicle) and, where supported, note that the resident path reports wall time only.
This is the data that selects the KERN work and its order.

**Verification:** the sum of per-stage times is within the device timestamp granularity
of the whole-plan time for the same submission; the breakdown is stable across repeated
submissions of identical state.

### PERF-06: Throughput and gates

On the Intel Arc Pro B50 reference (record driver, Vulkan, revision, build flags), time
release builds without validation. Warm pipelines and bindings, restore identical initial
state outside timing, then measure three complete passes. Compare the M4 one-step plan
before/after each accepted KERN change and, for the resident path, compare
updates/s against the [M5 PERF-05](m5-gpu-resident-execution.md#perf-05-hard-gates-and-benchmark-protocol)
baseline. Report median and range for per-stage GPU time, updates/s and samples/s, and
keep the M5 residency counters (zero payload bytes, at most one final wait, no
reallocations) unchanged.

This is a characterization gate, not a universal speedup claim. Do not add overlapping
intervals or label host elapsed time as GPU time. A change is accepted only when it
reduces the measured per-stage or end-to-end time with unchanged REG-06.

### REG-06: Correctness and regressions

- For each accepted KERN change, compare one step, a block, and 1,000 updates against the
  pre-change build on the same GPU: parameters, moments, losses and predictions to the
  M2/M3 tolerance, and identical rejection latches.
- Run the M1-M5 GPU correctness suites with Khronos synchronization validation.
- Preserve the M4 performance control and the M5 vertical-slice regression fixture
  (examples/m5.rs) unchanged.

## Delivery order

1. **Entry gate:** record the M5 closeout decision (STATE-05 parity scope) and the
   OBS-05/PERF-05 evidence.
2. **OBS-06:** per-stage timestamps; capture the baseline per-stage breakdown and fix the
   per-op error tolerances.
3. **KERN-06a:** work-group configuration, measured.
4. **KERN-06d:** parallel loss/finiteness (largest serial cost).
5. **KERN-06c:** backward reduction, only if op-4 is a top cost.
6. **KERN-06b:** forward, only if op-1 is a top cost.
7. **Evidence:** PERF-06 and REG-06 per change; publish the per-stage before/after.

## Verification status

Verified on the Intel Arc Pro B50 reference GPU: all 13 `#[ignore]`-d library GPU tests
pass with `--test-threads=1`, including the OBS-06 per-stage breakdown
(`m6_per_stage_breakdown`) and the KERN-06d rejection regression
(`m3_adamw_decay_and_rejected_update`), and the `vulkan_forward`, `m4_workflow` and
`m5_workflow` integration suites pass. The CPU gate (build, clippy, fmt, 14 host tests)
is clean. GPU verification exposed a real defect in the KERN-06d implementation: the
per-thread finite-flags were combined with OR instead of AND, so a single non-finite
parameter could be masked by finite threads; the fix is the AND reduction required
above, and `m3_adamw_decay_and_rejected_update` now guards it. The OBS-06 per-stage map
on the test fixture (512 rows, batch 256, 32 hidden, 2 outputs, 20 updates) is
gather 0.008 ms, forward 0.005 ms, output 0.005 ms, hidden gradient 0.004 ms, backward
0.006 ms, loss/finiteness 0.005 ms, update 0.004 ms, total 0.037 ms: no single op
dominates, and the loss/finiteness stage that KERN-06d parallelized costs on par with
the others. KERN-06a/06c/06b remain unstarted; they are selected only where a per-op
map on a production workload justifies them.

## Follow-up work, not release gates

- For [STAT-09](adaptive-training.md), profile paired validation separately
  from the training loss reduction. Only replace the host oracle if
  measured costs justify it. Merge partial counts, means and centered
  sums of squares including the between-group term; test unequal tails,
  large offsets and near-threshold decisions against FP64.
- General tiling / shared-memory GEMM and fused Gaussian kernels once per-stage data
  justifies them.
- A resident-path per-stage profile using per-block submissions (bounded, not per-update)
  if the resident path becomes the primary target.