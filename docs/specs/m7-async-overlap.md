# M7: Asynchronous execution and transfer overlap

**Status:** Draft — corrected during development. Depends on M6 (per-stage instrumentation
and kernel time) and M5 (the resident scheduler). Not yet implemented.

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

### SYNC-07c: Queue training across the workflow

Remove the per-update `wait()` from the workflow training loop where the M5 resident path
applies: submit bounded windows and wait at evaluation / early-stopping / checkpoint /
progress boundaries, as [FLOW-05](m5-gpu-resident-execution.md#flow-05-integrate-without-changing-training-semantics)
describes. Do not queue training past a decision that can stop or alter it.

**Verification:** for a fixed budget, the selected epoch, validation score and test
metric match the synchronous reference; host waits per epoch drop from `O(updates)` to
`O(boundaries)`.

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

Not implemented. Requires M6 per-stage data and a reference GPU to measure overlap; all
results are **unverified** until run on hardware.