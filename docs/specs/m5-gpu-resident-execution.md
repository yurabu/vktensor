# M5 plan: GPU-resident execution with fewer host waits

**Status:** The low-level vertical slice and a paired runner are implemented.
Resident replay now covers every model, loss and optimizer combination the
streaming path supports and is reachable from the workflow behind
`Config::resident_replay`. Metric reduction and full acceptance remain open.
The M4 implementation baseline is commit `7bf7f07`;
its [benchmark](../../examples/m4/README.md#scale-04-and-perf-04) exposes OBS-05
counters.

## Implemented vertical slice

[`ResidentTraining`](../../src/training/resident.rs) binds a fixed dataset,
partition and learning rate to a separate model initialized from
`TrainingState`. It shares the arena layout, stage order and math with M4;
the [training shader](../../shaders/training.comp) selects resident mode at
runtime from a push constant and changes only the schedule, failure guard and
step commit. The trainer holds immutable input
borrows, and the scheduler retains Vulkan resources until the window
completes, even if the caller drops the ticket.

```rust,ignore
let mut run = ResidentTraining::bind(&device, &initial, &features, &targets, 0..train_rows, lr)?;
run.prepare_steps(1_000)?;                // record or reuse the eight-update tail
run.submit_steps(1_000)?.wait()?;          // completion only
let status = run.status()?;              // explicit 16-byte readback
let checkpoint_state = run.training_state()?; // explicit export; fails on rejection
```

The scheduler reserves two compute command buffers (one 32-update block and
one replaceable tail), one descriptor set per stage and no timestamp
queries. The status buffer and staging slot each hold 16 logical bytes;
staging allocations may be padded. A window accepts up to 10,000 updates.
Host submission storage has a fixed capacity of 313 block entries. Each
window makes one `vkQueueSubmit2` call with one batch per block, counted
separately in `compute_submissions`. Only the last batch signals completion.
The status record tracks progress and rejections, not loss or accuracy.

Run the paired vertical-slice fixture with
`cargo run --release --example m5 -- --device N`. It alternates M4/M5
order over five trials, checks final parameter agreement, and fails when
the warmed M5 window records commands, rewrites descriptors, transfers
payload or waits between updates. This is a regression fixture, not the
classification/AdamW throughput protocol below.

### Verification

With LunarG SDK 1.4.370, all 47 tests passed with Khronos synchronization
validation enabled, including parity with M4, pending ticket drop, rejection
handling and the 10,000-update window. To reproduce in PowerShell:

```powershell
$env:VKTENSOR_VALIDATION = '1'
cargo test --all-targets -- --include-ignored
Remove-Item Env:VKTENSOR_VALIDATION
```

Separately, five paired release trials on the Intel Arc Pro B50 (driver
101.9175) used the generated 31,987-row regression fixture, batch 32 and
width 128. Each 1,000-update M5 window used 32 compute batches, one host
wait and zero payload transfers before the explicit status readback. Median
throughput was about 1,540 updates/s for M5 vs. 1,304 for M4. This verifies
the vertical slice only; it does not establish full M5 acceptance.

## Outcome

Upload a dataset once, execute 1,000 ordered optimizer updates, then wait
once and read a small summary. Keep features, targets, parameters, optimizer
state, intermediate values and accumulated metrics in GPU-local memory.
The CPU chooses the workload and reporting boundaries, not the next batch
after every update.

M4 already keeps training tensors resident. The remaining costs are visible
in three places:

- The [workflow](../../src/workflow.rs) submits and waits for each update.
  Evaluation also downloads every batch of predictions.
- The [training plan](../../src/training.rs) computes the batch arguments,
  step number and AdamW bias corrections on the host for each submission.
- The [execution plan](../../src/plan.rs) records commands and updates
  descriptors for each submission. Its one scratch slot rejects pending reuse.

Preserve the existing one-step path as the correctness oracle and benchmark
control. Do not change the M1-M4 defaults while evaluating the new path.

## Scope and boundaries

Support the existing FP32 MLP, fixed RBF and trainable RBF; MSE and
cross-entropy; SGD and AdamW. Start with one compute queue, one fixed batch
shape, resident inputs and a constant learning rate per submitted window.
An update is a complete forward, backward and optimizer step, **not** a
microbatch of accumulated gradients.

Keep dataset parsing, initial normalization, initialization, checkpoint I/O
and optional full prediction export on their current explicit paths. Do not
add general graphs, new layers, mixed precision, extra queues, asynchronous
streaming or optimized GEMM/Gaussian kernels to M5. Those changes would make
the effect of scheduling hard to isolate.

## Execution contract

### RUN-05: Bounded multi-update submission

Add an opt-in resident execution interface to the existing training plan.
The following is illustrative, not a fixed Rust signature:

```rust,ignore
let mut run = plan.bind_resident(&features, &targets, schedule)?;
let pending = run.submit_steps(1_000, learning_rate)?;
pending.wait()?;                     // completion only
let summary = run.read_summary()?;   // explicit small readback and status check
```

Validate device ownership, shapes, target kind, row range, nonzero count,
finite positive rate, dispatch limits and counter arithmetic before enqueue.
Reject incompatible requests without modifying training state. Return a
completion handle for the whole window. Waiting must not implicitly copy
results. Preserve `Busy` for conflicting external use; dropping the handle
must not cancel work, free live bindings or force a host wait.

Use a fixed-size recorded block of updates and a bounded tail strategy.
For example, at 32 updates per block, 1,000 updates require 31 full blocks
and a tail of eight. Reuse the same block only under Vulkan's command-buffer
reuse rules: a pending buffer must permit simultaneous use or be retired
before reuse. Never reset a pending buffer or rewrite a live descriptor.
Queue repeated blocks with explicit GPU memory dependencies; do not allocate
one command buffer, descriptor set, host schedule entry or completion object
per update. Retain all bindings until the last queued use retires.

Keep individual blocks short enough for desktop GPU watchdogs. Report the
block size and supported window limit. If bounded scheduling cannot accept
a request, return an explicit error before enqueue rather than silently
waiting, falling back to single-step execution or recording an unbounded
command buffer. If a later submit fails after earlier blocks were queued,
retain their resources, surface the error and prevent a partial window from
being reported or checkpointed as successful.

### STATE-05: Device-owned iteration and ordering

Store a small device-local control record for the next batch position,
accepted step count, first rejected step and metric accumulators. Replayed
commands derive changing values from this record, not baked-in step numbers.
Keep descriptor bindings stable for a bound dataset. Include transfer-to-
compute, inter-stage, inter-update and inter-block dependencies, including
reads of parameters and moments written by the preceding update.

- Start with M4 sequential order over a specified training partition.
  Handle nonzero partition offsets, a dataset smaller than a batch, partial
  tails and wrap to the next epoch. Never gather validation or test rows.
  Count valid rows, not padded lanes. Global random shuffling is out of scope.
- Match the existing AdamW bias correction and weight-decay rules. Verify
  the device calculation against the host FP64 reference, especially early
  steps and the 16-bit step boundary. Do not require shader FP64.
- Commit parameters, moments and accepted-step count together. On a
  non-finite candidate, preserve the last finite state, latch the first
  failing step and make all remaining queued updates no-ops. The next
  explicit status, summary or save operation must report the failure.
  Never infer successful updates from the number submitted.

### METRIC-05: Reduce before readback

Accumulate valid-row loss sums and counts on device. Report pre-update
training loss separately from validation of a fixed model snapshot.
For validation, reduce squared error or stable cross-entropy and correct
class count without downloading logits. Preserve M4 original-unit RMSE,
lowest-index tie breaking and valid-row weighting. Use bounded partial
reductions; do not depend on optional floating-point atomics.

The standard summary contains status, accepted updates, valid rows, loss
and, for classification, correct predictions. Limit its **total logical
readback to 64 bytes per report**. Account separately for physical staging
capacity. Full confusion matrices, per-row scores, diagnostic traces and
checkpoint snapshots are explicit exports, not part of the default report.
Reading twice must not double-count; resetting metrics must not reset the
optimizer or schedule. Compare aggregates with independent FP64 host metrics
and document the reduction tolerance before accepting the implementation.

### FLOW-05: Integrate without changing training semantics

Expose the new path through an explicit resident workflow option. Split
work at evaluation, early-stopping, checkpoint and user progress boundaries.
Never queue training past a decision that can stop or alter it. A low-level
window may span epochs if no such decision is requested. Reject unsupported
streaming combinations explicitly; leave M4 streaming available unchanged.

At epoch boundaries, export the actual completed state using the existing
checkpoint format wherever possible. Reconstruct the device cursor from
the saved epoch and update count. Test old-to-new and new-to-old continuation
with identical order. No mid-window checkpoint or serialization of Vulkan
resources is required.

### Adaptive replay follow-up (FLOW-09, planned)

[Adaptive training](adaptive-training.md) requires two changes beyond
FLOW-05. The [resident binding](../../src/training/resident.rs) fixes the
rate and derives the cursor from lifetime updates modulo batches per
epoch. After extension that can skip the first batch. Add an explicit
generation-local cursor for the adaptive binding only; preserve the
global optimizer step. On a rate cut, finish the window, verify status
and rebind from completed state before submitting the next epoch.
Measure rebinding outside the warmed window but inside end-to-end time.

METRIC-05 loss totals alone cannot recover paired variance. Initially
use explicit M4 validation exports outside replay; account for those bytes
separately and do not claim the 64-byte summary for that path. Check
that no host decision or transfer enters a replay window.

## Measurement and acceptance

### OBS-05: Instrument the baseline first

Count actual host wait calls and time, completion polls, compute and transfer
submissions, command recordings, descriptor writes, Vulkan allocations,
pipeline creations, device-wide idle calls and logical upload/download
bytes. Include hidden status reads and mapped writes of per-step control
data. Report command traffic separately from payload transfers. The existing
`host_waits_between_kernels` counter does not establish the absence of
**between-update** waits. Instrument the actual synchronization sites and
verify that the M4 control exposes its per-update waits. Do not move work
to a polling thread or count a busy-spin as asynchronous execution.

Use isolated counter deltas and report host and device peaks separately.
Separate setup, recording, submission, final wait, reporting, validation and
checkpoint time. Use Vulkan timestamps where supported, otherwise mark GPU
time unavailable. Do not label host elapsed time as GPU time or insert
per-update query readbacks into the optimized path.

### PERF-05: Hard gates and benchmark protocol

Warm pipelines, bindings and required block/tail variants, then restore
identical initial state outside timing. Measure from submission request
through final completion. Count the final wait separately; read the summary
only after the measured window. Run all 12 model/loss/optimizer combinations
on deterministic resident fixtures for 1,000 updates each.

| Counter per warmed 1,000-update window | Required result |
|---|---:|
| Accepted updates on finite input | 1,000 |
| Host-to-device / device-to-host payload bytes | 0 / 0 |
| Host waits between updates / device-wide idle calls | 0 / 0 |
| Explicit final completion waits | At most 1 |
| Vulkan memory allocations / pipeline creations | 0 / 0 |
| Command re-recordings / descriptor rewrites for unchanged bindings | 0 / 0 |
| Compute queue submissions | At most 32 |
| Standard summary readback after completion | At most 64 bytes |

Compare 32, 1,000 and 10,000 requested updates at fixed shape and block
size. Prewarm the required variants. Require unchanged reserved GPU workspace
and bounded host scheduling storage. Record the actual capacities, including
command pools, query storage and control buffers; distinguish application
reservations from opaque driver memory. If a device limit prevents a test,
report it as unverified rather than relaxing the gate.

Use the Intel Arc Pro B50 as the initial reference. Record driver, Vulkan
version, revision, build flags, dataset fingerprints, seeds, shader variants,
block size and commands. Run correctness with Khronos synchronization
validation and timings separately in release builds without validation.

| Paired M4 vs M5 workload | Shape and purpose |
|---|---|
| Generated resident classification | 31,987 rows, 28 features, 2 classes, batch 32, width 128; expose host overhead and a 19-row final batch |
| HIGGS training prefix | First 262,144 training rows, 28 features, 2 classes, batches 32 and 1,024, width 128; compare against M4's performance workload |
| MNIST | Frozen M4 split, preprocessing and initialization, batch 256, width 128; verify learning and reporting boundaries |

For throughput use all three models, AdamW, identical initial state and
batch order, at least 10 warm-up updates and five paired 1,000-update
trials alternating execution order. Report median and range for updates/s,
valid samples/s, CPU submission and wait time, GPU time, memory and transfers.
Publish per-trial rows, counter deltas, failures and report checksums. Use
same-session M4 controls rather than historical rates as the denominator.
For MNIST also run a matched seed-0 epoch-boundary training comparison with
validation and checkpoints included in wall time.

The hard gates establish residency and scheduling, not a universal speedup.
Require lower median host submission-plus-wait overhead **excluding final
completion** and higher median end-to-end training throughput on the small
batch generated workload before recommending the optimized path. Investigate
regressions by model and shape; retain opt-in status if gains are inconclusive.

### REG-05: Correctness and failure cases

- Compare one step, a block minus one, an exact block, a block plus one
  and 1,000 updates with the M4 control. Verify sample order, valid counts,
  parameters, moments, losses and predictions. Use [M2](m2-training.md)
  and [M3](m3-classification-and-checkpoints.md) reference tolerances for
  their applicable horizons; establish longer-run error bounds from
  independent reference measurements before optimizing, not after a miss.
- Inject rejected updates at the first, middle and final positions and
  across a block boundary. Check status, frozen state and failed save.
  Exercise zero count, overflow, wrong device, pending reuse, early handle
  drop and binding replacement under synchronization validation.
- Repeat M4's four-epoch restart plus six-epoch continuation, compare
  against ten uninterrupted epochs, and test early stopping on a tie.
  Run M1-M4 regression tests and preserve the M4 performance control.

## Delivery order

1. **Baseline:** add OBS-05 counters, paired runner and reference fixtures.
   Capture M4 results and fix numerical tolerances before changing dispatch.
2. **Vertical slice:** implement sequential MLP/MSE/SGD with device cursor,
   reusable blocks, masked tails and one completion handle. Verify RUN-05.
3. **Training parity:** extend STATE-05 to both RBF variants, classification,
   AdamW and failure atomicity. Verify all twelve combinations.
4. **Reporting:** implement METRIC-05 reductions and FLOW-05 integration.
   Check save, restart, early stopping and explicit export boundaries.
5. **Evidence:** run REG-05 and PERF-05, publish the paired results and
   identify whether submission, memory traffic or kernel time dominates.
   Use those measurements to select M6 work. Release remains separate.
