# M7: Asynchronous execution and transfer overlap

**Status:** Draft — corrected during development. Depends on M6 (per-stage instrumentation
and M5 (the resident scheduler). **SYNC-07a** is implemented and verified on the Intel
Arc Pro B50 reference GPU. **SYNC-07b**, **SYNC-07c**, **SYNC-07d** and **OBS-07** are
not yet implemented; see the decision note under SYNC-07b and the [verification
status](#verification-status).

## Outcome

Overlap host<->device transfers with GPU compute and remove the remaining per-update host
waits from the [public workflow](../../src/workflow.rs), while preserving M4 streaming
semantics and all correctness guarantees. Today every transfer is fully synchronous:
[`submit_copy`](../../src/tensor.rs) maps the staging buffer, records one copy, submits it
and immediately calls `context.wait`; and the workflow submits and waits each training
update. The goal is bounded, in-flight transfers and queued training, not an unbounded
command pipeline.

## Scope and boundaries

Keep the existing one compute queue as the default; a separate transfer queue is optional
and only where the device exposes one. Keep FP32 and the M4 chunk/epoch/order semantics.
Do not change the resident [M5 scheduler](m5-gpu-resident-execution.md) contract (bounded
blocks, one completion handle, explicit summary readback). Never reset a pending command
buffer or rewrite a live descriptor. Keep all transfers on the shared timeline so
completion ordering is preserved.

## Work items

### SYNC-07a: Asynchronous transfer slots

Replace the single synchronous [`Staging`](../../src/tensor.rs) slot with a small ring of
`N` staging buffers and `N` device buffer slots. `upload`/`read` return a completion
ticket (a timeline value) instead of blocking; the caller waits only before reusing a
slot or reading data it needs. A slot returns `Busy` (as today) when all `N` are in
flight, not on every transfer. Keep the mapped-memory flush/invalidate rules and the
`uploaded_tensor_bytes` / `downloaded_tensor_bytes` counters accurate.

**Verification:** with `N = 1` the behavior is identical to today (regression). With `N >
1`, a bounded sequence of transfers completes with zero duplicates, zero missed waits, and
the same counters; the validation layer reports no use-after-free of a recycled slot.

### SYNC-07b: Overlap upload with compute

In the streaming workflow, assemble the next chunk while the current chunk trains, and
submit the next upload without waiting for the current compute to finish, using the shared
timeline to order the transfer-to-compute dependency. The upload of chunk `k+1` may run
while chunk `k` trains; the compute of chunk `k+1` must not start until its upload
completes.

**Verification:** matched before/after wall time for a fixed streamed run; the streamed
rows/s and correctness (parameters, validation, test) are unchanged from the
[M4 STREAM-04](m4-scalable-training.md#stream-04-resident-and-bounded-execution) reference.

**Decision (deferred):** on the default single shared-queue the timeline serializes every
submission, so the chunk `k+1` upload cannot physically run while the chunk `k` compute
runs — it queues behind it. Overlap only materializes once the per-batch host `wait()` is
removed (**SYNC-07c**), leaving work queued, or a separate `TRANSFER` queue is used
(**SYNC-07d**). The streaming workflow also single-buffers the feature tensor, so
double-buffering the next chunk into the same tensor the current chunk reads would be a
data race. 07b is therefore deferred until 07c (or 07d) lands and is measured on the
reference GPU; the bounded slot ring from 07a already submits transfers and compute as
independent, timeline-ordered work, so no slot-recycling risk is introduced by deferring.

### SYNC-07c: Queue training across the workflow

Remove the per-update `wait()` from the workflow training loop where the M5 resident path
applies: submit bounded windows and wait at evaluation / early-stopping / checkpoint /
progress boundaries, as [FLOW-05](m5-gpu-resident-execution.md#flow-05-integrate-without-changing-training-semantics)
describes. Do not queue training past a decision that can stop or alter it.

**Verification:** for a fixed budget, the selected epoch, validation score and test
metric match the synchronous reference; host waits per epoch drop from `O(updates)` to
`O(boundaries)`.

**Planned [CTRL-09](adaptive-training.md) boundary:** retain each validation
chunk until both current and anchor reads retire. Pair results in source
order even if transfers complete out of order. Do not submit the next
epoch until the decision is durable and progress succeeds. Compare the
rate sequence, stop epoch and accepted updates with synchronous execution;
inject a failed publication and verify no additional updates execute.

### SYNC-07d: Optional separate transfer queue

Where the device exposes a second queue family with `TRANSFER` capability, route copies
there so large transfers do not contend with compute. This is optional; the single-queue
timeline design above must be sufficient on its own.

**Verification:** on a device with a transfer queue, the overlap is no worse than the
single-queue result; on a device without one, the code path is unchanged.

### OBS-07: Overlap measurement

Report, per streamed epoch: host submit time, GPU compute time (OBS-06), transfer time,
and the overlap fraction (transfer time hidden behind compute). Keep the M4/M5 counters.
Do not label host elapsed time as GPU time or count a busy-spin as overlap.

## Measurement and acceptance

On the reference GPU, compare the synchronous baseline against the overlapped workflow for
the same streamed run (same seed, chunk, batch, order). Report median and range for
end-to-end time, updates/s, samples/s, host wait time and the overlap fraction. Require
unchanged correctness (REG-04 streamed checks) and no growth in reserved transfer memory
beyond the bounded slot count. Mark missing hardware or queue capabilities **unverified**.

## Delivery order

1. **SYNC-07a:** async slots with an `N = 1` regression gate.
2. **SYNC-07b:** overlap upload with compute in the streaming workflow.
3. **SYNC-07c:** queued training across the workflow at decision boundaries.
4. **SYNC-07d:** optional transfer queue.
5. **OBS-07:** publish the overlap evidence and the matched before/after.

## Verification status

**SYNC-07a** is implemented: `Staging` is a bounded ring of up to eight staging buffers
(`Staging::new` keeps `N = 1` for byte-identical behavior) and `upload`/`read` submit on
the shared timeline and return a completion ticket; a slot is reused only after its
ticket reaches the timeline, and `Busy` is returned only when all `N` copies are in
flight. The `uploaded_tensor_bytes` / `downloaded_tensor_bytes` / `transfer_submissions`
counters are incremented in the single `submit_copy` path, so they stay accurate.

Verified on the Intel Arc Pro B50 reference GPU: `reuse_uploads_and_readbacks` and
`async_slots_hold_multiple_uploads_in_flight` pass with `--test-threads=1`, and the
`m4_workflow` and `m5_workflow` integration suites stay green, confirming the `N = 1`
regression gate. **SYNC-07b** remains deferred by the written decision above;
**SYNC-07c**, **SYNC-07d** and **OBS-07** are not required for M8 and remain open.