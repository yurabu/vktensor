# Adaptive training and additional data (F9)

**Status:** Proposed implementation plan, not a runtime capability. This
opt-in workflow builds on [M4](m4-scalable-training.md) and is independent
of the M8 release gate. It changes neither the loss being differentiated
nor the default fixed-rate workflow. Start with labeled tabular regression
and classification, all existing models, SGD and AdamW.

## STAT-09: Learn an error limit

Use a fixed validation partition, never test data. At epoch zero and after
each completed epoch, evaluate one immutable snapshot in source order.
For each valid row define a nonnegative error `e`:

- Regression: `abs(prediction - target)` in original target units.
- Classification: `logsumexp(logits) - logits[true_class]` in nats,
  using max subtraction. This requires labels, not just confidence.

Accumulate `(n, mean, M2)` in FP64 on the host during the existing
evaluation pass. Starting at zero, for each `x` increment `n`, set
`d = x - mean`, then `mean += d/n`, `M2 += d*(x - mean)`.
For `n >= 2`, `s = sqrt(M2/(n-1))`. Require at least 32 validation rows
before starting (a policy floor, not a normality guarantee). Reject
non-finite inputs, outputs or statistics and inconsistent counts; exclude
padding. Do not average batch averages.

For a selected model store `T = mean(e) + 3*s(e)` with its statistics.
Flag a labeled observation only if `e > T`; constant errors give `T = mean`.
For new labeled data, report the fraction exceeding the **parent's**
frozen limit before updating. Never fit the limit to the rows being
screened. Recalibrate for each new selected snapshot on validation; never
replace a deployed limit independently of its model. Do not filter,
reweight or silently discard flagged examples.

This is an empirical upper fence, not a target RMSE, a guarantee of 99.7%
coverage or a prediction interval. Absolute errors and cross-entropy can
be skewed; outliers can inflate the limit. Record observed exceedances.
Repeated validation selection can bias calibration; use a separate
untouched audit set for independent coverage claims. No unlabeled drift
detection or automatic ingestion.

## CTRL-09: Adapt the rate and stopping point

A model's own mean is always below its three-sigma fence. Do **not** stop
by comparing them. Instead use the uncertainty of **paired improvements**
to distinguish progress from a plateau. Keep three logical snapshots:
latest for restart, best by strict M4 validation loss (earliest wins ties)
for prediction, and anchor for measuring cumulative progress. Initially
all three are epoch zero, with zero stale epochs and zero rate cuts.

1. Train a complete epoch at the current rate. Check accepted updates
   before validation. For each validation row compute
   `g = loss_row(anchor) - loss_row(current)` on the same row, where
   `loss_row` is squared residual for regression or cross-entropy for
   classification. Apply STAT-09's accumulator separately to `g`.
   Pair by evaluating both snapshots on each bounded chunk, not by
   storing an array of all errors. Preserve the existing RMSE/mean CE
   report and best selection independently of the controller.
2. If `mean(g) > 3*s(g)/sqrt(n)`, advance the anchor to current and clear
   stale epochs. Otherwise increment stale epochs. Equality is a plateau;
   a constant positive gain counts. Several small gains can accumulate
   against the same anchor. The standard error is a heuristic for roughly
   independent rows, not a repeated-testing significance claim.
3. After three stale epochs halve the rate for the **next** epoch and
   clear stale epochs. Keep the anchor, weights, optimizer moments and
   global step. After two cuts, the next three stale epochs stop training.
   Reject a starting FP32 rate whose successive halves are not finite,
   positive and strictly decreasing. The configured epoch cap always wins;
   persist the next decision even at the cap for later cap extension.
   Reject simultaneous legacy `patience`; disabling adaptation keeps it.
4. Persist the decision before invoking progress. Report epoch, accepted
   steps, M4 metrics, error statistics and limit, paired gain and cutoff,
   anchor/best epochs, stale count, cuts, used/next rate and stop reason.
   A plateau stop stays stopped on resume. Score test only on explicit
   final request against best, never to choose a threshold or a generation.

## STATE-09: Exact restart versus more data

Proposed additive API: a separate adaptive runner taking the existing
`Config` plus an explicit operation: start, resume, or extend from a
specified parent run into a fresh directory. Do not add mandatory fields
to public structs or make `resume` permissive.

**Resume** requires identical data, ordered sources, partitions, transforms,
model, optimizer, initial rate, batch, seed, ordering and policy version.
Allow increasing the epoch cap. Restore latest and verify best and anchor
before training. Preserve the existing [v1 format](../../src/checkpoint.rs)
for ordinary runs and predictor exports. A v1 file alone lacks adaptive
state: reject it for adaptive resume or extension.

**Extend** starts from the parent's **best** complete snapshot, including
its optimizer moments and accepted step. Use its saved next rate as the
child's starting rate, subject to the same checks. Validate before writing:

- Require the original sources plus nonempty, immutable training-only
  shards. Verify parent identity, content fingerprints, schema, ordered
  columns, target units, class mapping and finite values. Reject unknown
  classes, repeated shards and overlap with held-out examples. Require
  stable example/group IDs for extension, excluded from features and
  checked for disjointness using a budgeted external sort if necessary.
  Reject missing or duplicate example IDs. Never repartition a growing
  file with `Partition::Seeded`.
- Preserve original validation/test membership and training-fit transforms
  exactly. Apply them to new rows; do not refit normalization under learned
  weights or recompute RBF centers. Visit all old training rows followed
  by new shards in manifest order, once per epoch. Apply existing chunk
  ordering to the combined stream; batch across shard boundaries, mask
  only the final tail. Recheck memory and update limits before dispatch.
- Record the parent and append manifest. Reset local epoch, stale count
  and cuts; evaluate the inherited snapshot as child epoch zero, best and
  anchor. Retain the parent unchanged. A worse child cannot displace that
  baseline. Promotion is explicit. For a shifted population the original
  validation set may be unrepresentative; report new-cohort performance
  separately on independently held-out rows, not the training shards.

Use a versioned adaptive manifest with immutable snapshot files. Bind each
snapshot to its generation, epoch, transforms, rate, statistics and checksum.
Include source/split identities, order version, parent reference, policy
parameters, controller counters and decision, and latest/best/anchor
references. Write and flush snapshots before atomically publishing the
manifest; only then retire unreferenced files. Reject missing, corrupt,
inconsistent or unsupported state. An interrupted write leaves the previous
generation usable. Never expose adaptive state as a resumable M4 directory.

Validate with checked arithmetic:

```text
batches = ceil(combined_training_rows / batch_size)
accepted_updates = inherited_updates + completed_local_epochs * batches
local_batch_cursor = (accepted_updates - inherited_updates) % batches
```

`inherited_updates` is zero for a fresh run. The local cursor is zero at
epoch boundaries, even if the parent's step is not divisible by the new
batch count. AdamW bias correction always uses the global count.

## Implementation order and acceptance

| Stage | Change | Required evidence before moving on |
|---|---|---|
| 1. STAT-09 | Add pure host statistics and labeled scoring beside [workflow evaluation](../../src/workflow.rs). | Independent FP64 two-pass oracle, uneven chunks and padding; `[1,2,3]` gives sample SD 1 and fence 5 (accumulator unit test); equality, constant errors, extreme logits, 31 vs 32 rows and non-finite failures. |
| 2. CTRL-09 | Add a pure epoch decision function and bounded paired validation; integrate with M4 synchronous streaming and resident data without replay. | Constant gain advances anchor; zero gain cuts after epochs 3 and 6 and stops at 9; verify small best-only improvements, cap extension, rate underflow and no test access. |
| 3. STATE-09 | Implement manifest publication, verification and fresh-process restart, then training-only shard ingestion in [dataset](../../src/dataset.rs). | Interrupt before/after a cut and during publication. Compare decisions, row order, steps, moments, best predictions and limits with uninterrupted execution. Reject altered sources, held-out overlap and incompatible state before any update. |
| 4. FLOW-09 | Integrate [resident replay](../../src/training/resident.rs) with explicit local cursor and epoch-rate rebinding. Reject adaptive replay until supported. | Parent step 5, child 3 batches: start at batch 0, finish at step 8. Check tails, rejected updates, no extra in-window waits and parity with sequential M4. Budget anchor plan, validation scratch, uploads and exports. |
| 5. DEMO-09 | Run matched fixed/adaptive and extension/from-scratch trials on Concrete and Iris with fixed splits providing at least 32 validation rows. | Publish split sizes, seeds, rates, decisions, held-out metrics, flag rates, updates, peak bytes, transfers and wall time including paired validation. Verify legacy M1-M8 gates independently. No quality or speed claim without measurements. |

Use identical initial state, row order and epoch cap for fixed/adaptive
comparisons. For extension comparisons report both incremental and total
cost including parent training. Use the host decision trace as the oracle;
record tolerances for GPU metrics before comparing paths and investigate
any decision divergence. Compact GPU paired reductions, robust quantiles,
new classes, changed feature spaces, mid-epoch restart and data-free
continual learning are outside this first implementation.
