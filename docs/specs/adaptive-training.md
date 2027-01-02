# Adaptive training and additional data (F9)

**Status:** STAT-09 host statistics, CTRL-09, durable resume, and extension
with training-only CSV shards are implemented. The first [real-data
benchmark](#real-data-benchmark) is recorded below; GPU replay is deferred.
This is the primary workflow,
building on [M4](m4-scalable-training.md). It changes neither the loss being
differentiated nor the fixed-rate benchmark baseline. Start with labeled tabular regression
and classification, all existing models, SGD and AdamW.

Call [`workflow::fit`](../../src/workflow/adaptive/runner.rs) with a standard
`Config` and `Run::Start` (new directory) or `Run::Resume` (existing run).
Use resident data or
bounded streaming; leave `patience` unset and `resident_replay` disabled.
The progress hook runs after manifest publication; a callback failure leaves
the published epoch resumable.
The report returns the best training state and its error limit. Validation
rows are the only rows scored for decisions; test scoring is opt-in.
Validation fence exceedance reporting is deferred; `ErrorLimit::screen`
can already score a supplied iterator of labeled errors.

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

The primary runner takes `Config` and an explicit start, resume, or extend
operation. Extension always creates a fresh run directory. Resume does not
accept changed data.

**Resume** requires identical data, ordered sources, partitions, transforms,
model, optimizer, initial rate, batch, seed, ordering and policy version.
Allow increasing the epoch cap. Restore latest and verify best and anchor
before training. Adaptive snapshots reuse the [snapshot codec](../../src/checkpoint.rs)
with a distinct run-order tag. A standalone snapshot can be used for
prediction but cannot resume training without its adaptive manifest.

**Extend** starts from the parent's **best** complete snapshot, including
its optimizer moments and accepted step. Use its saved next rate as the
child's starting rate, subject to the same checks. Validate before writing:

- Require the original sources plus nonempty, immutable training-only
  shards. Use the same table layout, target units and class map. Reject
  unknown classes, missing or duplicate example IDs, and overlap with
  held-out groups when a group column is supplied. ID columns are unsigned
  integers excluded from the model inputs and target. The caller must
  supply stable IDs and consistent target units. The in-memory ID index
  has an explicit byte budget and rejects oversized requests; external
  sorting is not implemented. Never repartition a growing file.
- Preserve original validation/test membership and training-fit transforms
  exactly. Apply them to new rows; do not refit normalization under learned
  weights or recompute RBF centers. Visit all old training rows followed
  by new shards in the supplied order, once per epoch. Apply existing chunk
  ordering to the combined stream; batch across shard boundaries, mask
  only the final tail. Recheck memory and update limits before dispatch.
- Record the parent and append manifest. Reset local epoch, stale count
  and cuts; evaluate the inherited snapshot as child epoch zero, best and
  anchor. Retain the parent unchanged. A worse child cannot displace that
  baseline. Promotion is explicit. For a shifted population the original
  validation set may be unrepresentative; report new-cohort performance
  separately on independently held-out rows, not the training shards.

The versioned, checksummed manifest records latest/best/anchor epochs,
the best calibration moments, stale count, rate cuts and epoch cap. The
snapshots store source/split identity, transforms, initial rate and optimizer
state. The policy version and number of cuts reconstruct the next rate and
stop decision. Extension records the parent data fingerprint, selected epoch,
snapshot CRC, inherited update count and screening counts. The child data
fingerprint binds the ordered shard contents, not their paths. Rebuild the
same dataset for resume; the parent run directory is not needed thereafter.
Hold an exclusive writer lock, sync each snapshot, then atomically replace
the manifest before retiring old snapshots. Interruptions before publication
leave the previous epoch usable; power-loss durability of directory entries is
not guaranteed. Never expose adaptive state as a resumable M4 directory.

Validate with checked arithmetic:

```text
batches = ceil(combined_training_rows / batch_size)
accepted_updates = inherited_updates + completed_local_epochs * batches
local_batch_cursor = (accepted_updates - inherited_updates) % batches
```

`inherited_updates` is zero for a fresh run. The local cursor is zero at
epoch boundaries, even if the parent's step is not divisible by the new
batch count. AdamW bias correction always uses the global count.

```rust,ignore
let child_data = parent_data.with_training_shards(
    &shard_paths, Column::Name("example_id".into()), None, id_budget,
)?;
let child_config = Config {
    lr: parent_report.best.next_rate,
    ..parent_config.clone()
};
let child = workflow::fit(
    &child_config, &device, &child_data,
    Run::Extend { dir: child_dir, parent: parent_dir, parent_config: &parent_config },
    false, |_| Ok(()),
)?;
```

The child epoch-zero event reports screening against the frozen parent
limit. Flagged rows still train. The current manifest version rejects
manifests from the earlier development slice without lineage support.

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

## Real-data benchmark

Ran the [benchmark example](../../examples/adaptive_benchmark.rs) in
release mode on an Intel Arc Pro B50, driver 101.9261, Vulkan 1.4.364.
Optional Vulkan validation was disabled; the existing shader layout
issue still needs resolution before a validation-clean sign-off.

Input SHA-256 fingerprints (the Concrete input is the CSV export):

| File | SHA-256 |
|---|---|
| `concrete.csv` | `a1b556e32d1f78f2cf8f5f112829ef7a3d657b083cf6491ab36655abb415ec0f` |
| `winequality-white.csv` | `76c3f809815c17c07212622f776311faeb31e87610d52c26d87d6e361b169836` |
| `bezdekIris.data` | `0fed2a99db77ec533a62dc66894d3ec6df3b58b6a8f3cf4a6b47e4086b7f97dc` |

Each dataset used three paired splits/seeds (17, 29, 41), MLP width 32,
AdamW, batch 32, CPU shuffle chunks of 256 rows and bounded streaming.
The source groups were ordered by seed and split at approximately
40% parent training / 14% new training / 23% validation / 23% test.
Each recipe (the first seven Concrete inputs, excluding age) or exact
feature vector (Wine and Iris) stays in one partition. This is an IID
group split, not a time or population shift. Test metrics were written
for every method using its validation-selected checkpoint; they did not choose
a rate, epoch cap or checkpoint.

The parent cap was 8 epochs and the extension cap was 16. Scratch runs
used the same combined training rows and held-out partitions, with the
closest whole-epoch cap **not exceeding** the total staged update budget.
Both scratch methods used the same initialization, preprocessing and
per-epoch order. Extension used the parent's original normalization and
best model/rate, rather than fitting new normalization. Initial rates were
0.015 (Concrete), 0.005 (Wine) and 0.01 (Iris); they were not optimized per
method. The comparison measures the workflow, not the isolated effect of
adding rows or changing the controller.

### Observations

Medians of the three runs; RMSE is in MPa, CE in nats. Classification cells
also show accuracy. The parent has fewer training rows.

| Dataset | Parent only | Extension | Adaptive scratch | Fixed scratch |
|---|---:|---:|---:|---:|
| Concrete, RMSE | 14.073 | **11.033** | 11.567 | 11.196 |
| Wine White, CE / accuracy | 1.136 / 53.6% | 1.142 / 54.6% | 1.141 / 53.1% | 1.166 / 53.9% |
| Iris, CE / accuracy | 0.404 / 85.3% | 0.259 / 91.2% | 0.322 / 91.2% | **0.198 / 94.1%** |

| Dataset | Extension updates, new / total | Adaptive / fixed scratch updates | Wall time in s: extension new / total / adaptive scratch / fixed scratch |
|---|---:|---:|---:|
| Concrete | 288 / 392 | 378 / 378 | 0.165 / 0.252 / 0.205 / 0.157 |
| Wine White | 747 / 1,243 | 1,162 / 1,743 | 0.392 / 0.694 / 0.446 / 0.437 |
| Iris | 27 / 43 | 42 / 63 | 0.059 / 0.108 / 0.078 / 0.101 |

Total counts include every parent update, even if the selected parent
checkpoint predates its last epoch. Times are host wall time for `fit`,
including validation, publication and each phase's test readback; they
exclude benchmark input splitting and shard preparation. These short
runs on a shared machine are not throughput claims. The raw summaries
also include peak live Vulkan allocation and upload/download bytes;
the epoch traces include the rate, gain cutoff and next decision.

- **Concrete is the strongest first extension benchmark.** Extension
  improved over the parent on every split (about 16–22% lower test RMSE)
  but beat scratch on only one of three paired splits. About 0–1.4% of
  new rows exceeded the parent threshold; no extension run stopped before
  its cap.
- **Wine White is better for testing plateau behavior and class imbalance.**
  Extension stopped after 9–11 local epochs and had similar CE to scratch.
  New-row flag rates were 1.46–2.48%, not evidence of calibrated coverage.
  Median extension macro recall was only 23.8%, despite 54.6% accuracy
  (45.5% for the training-majority baseline). Report macro recall and
  class support alongside accuracy; do not infer a benefit on rare classes.
- **Iris is a smoke test.** Only 21 new and 34 test rows per split: one
  prediction changes accuracy by 2.94 percentage points, and a single
  flagged example changes screening by 4.76 points. Fixed-rate scratch
  had lower CE on all three splits.

For the next benchmark, use labeled data with stable entity IDs and a
genuine collection-time or source boundary, plus an independently held-out
incoming-cohort audit set. Keep group split, metrics and update budgets
fixed before running. These results do not establish drift detection,
an extension quality advantage, or a wall-time speedup.
