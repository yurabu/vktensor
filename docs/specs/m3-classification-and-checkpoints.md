# M3 specification: classification, AdamW and resumable training

**Status:** Implemented and verified on Intel Arc Pro B50. The
[M3 example](../../examples/m3/README.md) extends [M2 training](m2-training.md)
on the same fixed-shape Vulkan runtime. See the [acceptance results](#reference-results).

## Outcome

Train a classifier on Iris and a regressor on Concrete Strength, save each
model, then start a new process to predict or continue training. A user
should not need to reconstruct parameter offsets, normalization statistics,
class order or optimizer state by hand.

Keep the one-hidden-layer MLP, fixed Gaussian RBF and trainable Gaussian
RBF. Support both losses (MSE and multiclass cross-entropy) with both
optimizers (SGD and AdamW) for all three models. Preserve existing M1 and
M2 callers, including the default MSE/SGD path and raw prediction outputs.

**Not in M3:** arbitrary graphs, general autodiff, new network families,
mixed precision, dataset streaming, distributed training, K-means, ridge
solvers or multimedia encoders. MNIST and Fashion-MNIST are follow-up
workloads, not prerequisites for a usable tabular workflow.

## Implementation sequence

| Step | Deliverable | Exit check |
|---|---|---|
| M3.1 | Explicit loss selection and validated class targets | Match FP64 loss and gradients, including extreme logits and a masked tail |
| M3.2 | Classification evaluation and regression parity | Match hand-computed confusion counts and existing M2 regression metrics |
| M3.3 | GPU-resident AdamW | Match independent one-step and repeated updates; preserve frozen parameters |
| M3.4 | Versioned save, load and resume | Reload predictions and reproduce uninterrupted training in a new process |
| M3.5 | One end-to-end Rust example and comparison reports | Pass the Iris and Concrete gates below with reproducible commands |

## Training contract

### LOSS-03: Multiclass cross-entropy

Compile the loss and optimizer into the plan. Keep the M2 regression target
shape `[rows,O]`. For classification, accept one zero-based unsigned class
index per dataset row through a validated label upload. Reject `C < 2`,
out-of-range labels, mismatched row counts, wrong-device bindings and
incompatible loss/target types before dispatch. Do not silently round FP32
values to class IDs. No dense one-hot target matrix is required.

For logits `Z[B,C]`, label `y[i]` and `N > 0` valid rows:

```text
s[i,j] = Z[i,j] - max_j Z[i,j]
q[i]   = sum_j exp(s[i,j])
loss   = sum_i (log(q[i]) - s[i,y[i]]) / N
dZ[i,j] = (exp(s[i,j]) / q[i] - indicator(j == y[i])) / N
```

Compute the loss from shifted logits, not from the logarithm of a rounded
probability. Average once over valid rows, not classes. Gather labels with
the same row indices as features. Do not read padded labels; padded rows
contribute zero loss and gradient. The reported step loss precedes the
update. Prediction still returns raw logits; class prediction uses argmax,
breaking ties by lowest index.

**Verification:** include an odd batch with multiple classes, equal logits,
large common offsets and `[1000, 0, -1000]` with label `2` (loss `2000`).
Compare every logit gradient and trainable parameter gradient against
independent FP64 calculations. Use M2's small-fixture tolerances and
finite-difference precautions. Compare a masked batch to the same valid
rows unpadded.

### METRIC-03: Evaluation

Accumulate confusion counts with true class as row and predicted class as
column. Report mean cross-entropy, top-1 accuracy, per-class precision,
recall and F1, and macro-F1 over all configured classes. Use zero for
undefined per-class ratios. Check count overflow. Weight batch losses by
valid rows; derive ratios from final counts, never averages of batch ratios.
For regression retain M2's original-unit RMSE, MAE and R-squared convention.
Evaluation must not change the training cursor, parameters or optimizer.

**Fixture:** true `[0,0,1,1,2]`, predicted `[0,1,1,1,1]` gives counts
`[[1,1,0],[0,2,0],[0,1,0]]`, accuracy `3/5` and macro-F1 `4/9`.
Require the same results when split across batches of four and one.

### OPT-03: AdamW

Initialize first and second moments to zero for trainable scalars only.
For accepted update number `t`, starting at one, use the loss gradient `g`
evaluated at the pre-update parameters:

```text
m = beta1 * m + (1 - beta1) * g
v = beta2 * v + (1 - beta2) * g^2
m_hat = m / (1 - beta1^t)
v_hat = v / (1 - beta2^t)
p_new = (1 - lr * decay) * p - lr * m_hat / (sqrt(v_hat) + epsilon)
```

Defaults: `beta1=0.9`, `beta2=0.999`, `epsilon=1e-8`, `lr=0.001`,
`decay=0.01`. Require finite values, `0 <= beta < 1`, positive learning
rate and epsilon, and nonnegative decay. Apply decoupled decay to linear
weight matrices only, not biases, centers or raw widths. Use M2's positive
width transform. Fixed RBF centers and widths must remain bitwise unchanged.

Reject non-finite loss, gradients, candidate moments or updates without
partially committing any of them. Latch the first failing step as in M2.
Do not advance the accepted-update counter or allow a failed state to be
saved as a successful checkpoint. Reject counter overflow.

**Verification:** compare parameters and moments at steps 1, 2 and 100
against FP64 using M2's one-step and repeated-step tolerances. Include
zero gradients with nonzero decay, a sign change, and a rejected update.
Run the M2 residency check for each model with AdamW and both losses:
100 warmed updates without tensor transfers, Vulkan allocations, pipeline
creations, inter-kernel host waits or device-wide idle calls. Report optimizer
bytes separately. Preserve pending-slot and early-drop behavior.

## CKPT-03: Checkpoints

Support loading for prediction and restoring for training. A checkpoint
must be self-contained except for the dataset needed to continue training.
Saving is an explicit synchronization and transfer boundary. Snapshot only
a completed update. For M3, support training resume at epoch boundaries;
mid-epoch recovery is not required.

| Section | Required contents |
|---|---|
| Format | Magic, schema version, byte order, checked section lengths and integrity checksum |
| Model | Model kind, dimensions, FP32 parameter layout and values, width representation and floor, frozen parameters |
| Preprocessing | Ordered input features, training means and scales, target transform or ordered class names |
| Training | Loss, optimizer and hyperparameters, accepted update count, AdamW moments when applicable |
| Reproducibility | Batch size, next epoch, seed and shuffle algorithm/version or RNG state, dataset checksum and split identity |

See the [version 1 on-disk layout](../../src/checkpoint.rs). Never serialize device
handles, compiled pipelines, scratch or staging buffers. Validate dimensions,
lengths, checksums, finite state, optimizer compatibility and supported
versions before constructing a plan. Reject dataset or split mismatches
on resume. Inference needs neither training data nor optimizer allocation.
Write through a temporary file and replace only after a successful save;
a failed save must leave the previous valid checkpoint readable.

Keep **latest** (continuation) separate from **best** (validation-selected
prediction). Preserve the best score, epoch and corresponding checkpoint
across interruptions. M2 benchmark `--resume` skips completed runs; it is
not a substitute for restoring parameters and optimizer state.

**Verification:** on the same device and build, compare ten uninterrupted
epochs with four epochs, save, process restart, load and six more epochs.
Require exact restored FP32 bits before continuing, identical batch order,
counters and class mapping, and matching final predictions, parameters and
moments within M2 repeated-step tolerances. Exercise both optimizers and
all three models with a partial tail. Test truncated, corrupt, incompatible
and unsupported files, and interrupted replacement. Do not promise bitwise
training reproducibility across GPU vendors.

## Adaptive training compatibility (planned)

[STATE-09](adaptive-training.md) adds a versioned run manifest, not
optional trailing fields in v1. Test a restart with distinct latest,
best and progress anchor. Check class order and stable per-row CE, and
compare AdamW moments and bias correction across both a rate cut and a
generation change. Retain CKPT-03 mismatch rejection and v1 prediction.

## DATA-03: End-to-end acceptance

Provide one runnable Rust example with train, resume and predict modes.
Document exact commands, local input formats, feature order, checkpoint
paths and machine-readable outputs. Prediction takes unnormalized features
and returns original-unit regression estimates or class names and scores.
Include an offline generated smoke fixture. External data must be supplied
explicitly; missing inputs are unverified, not substituted.

| Dataset | Task and baseline | Required learning gate at 128 units or centers |
|---|---|---|
| [UCI Iris](https://archive.ics.uci.edu/dataset/53/iris) | Four measurements, three species; training-majority classifier | Each model with AdamW beats majority accuracy and achieves median test accuracy >= 90% |
| [UCI Concrete Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) | Eight features, strength in MPa; training-mean predictor | Each model with AdamW beats the training-mean median test RMSE; retain the M2 SGD gate |

Use all 150 Iris rows and the 1,030-row M2 Concrete input. For Iris,
stratify the approximately 70/15/15 split by class while keeping duplicate
inputs together. Require all three classes in each partition. Reuse M2
Concrete splits. Fit preprocessing on training rows only. Record checksums,
split IDs, class counts and seeds. Pair initialization, splits and epoch
order across optimizers for each model. Match initial effective widths and
head weights between the RBF variants.

### BENCH-03: Comparison and evidence

- Reference matrix: two datasets, three models, two optimizers, seeds
  `0..4` inclusive: **60 measured runs**. Use batch size 32 and 1,000
  epochs, including masked tails. Continue to the fixed budget even after
  reaching a target. Use equal validation-only tuning budgets; publish the
  rate grids and all trial results before interpreting test scores.
- Evaluate at epoch zero and after every epoch. Select the earliest lowest
  validation cross-entropy for Iris or validation RMSE for Concrete. Score
  the selected checkpoint once on the test set. Record the first observed
  validation crossing of 90% accuracy or 80% of baseline RMSE respectively.
  A miss is `not reached`, not an omitted run.
- Extend the [M2 reporting protocol](m2-training.md#measurements-and-evidence)
  with loss and optimizer identifiers, classification metrics, checkpoint
  sizes and save/load times. Report successful crossings with denominators,
  updates and resident time to target, fixed-budget quality, peak allocation
  and transfer bytes. Keep evaluation and checkpoint I/O outside resident
  timing but inside end-to-end timing. Publish per-seed rows and aggregate
  mean, sample standard deviation and median. Do not require AdamW to win.
- Run M1 and M2 regression checks plus M3 correctness tests with Vulkan
  synchronization validation. Time release builds separately without it.
  Record revision, GPU, driver, commands, data identity, failures and report
  checksums. Mark M3 implemented only after the workflow, restart checks,
  numerical gates and full reference matrix have verified evidence.

## Verification commands

See the [example guide](../../examples/m3/README.md) for a generated smoke
run, a restart in a separate process, prediction from a saved model, and
the release reference command with local UCI inputs.

On a physical GPU with the Khronos validation layer available:

```powershell
$env:VKTENSOR_VALIDATION = '1'
cargo test --all-targets -- --include-ignored
Remove-Item Env:VKTENSOR_VALIDATION
```

### Hardware correctness evidence

The M3 tests passed on an Intel Arc Pro B50 (driver `101.9175`,
Vulkan `1.4.359`) with Khronos synchronization validation enabled. The
checks cover extreme logits, FP64 updates and moment state, rejection of
non-finite candidates, and 100 resident updates for each model with both
losses. Process restart matched uninterrupted training on the same GPU
for all twelve model/loss/optimizer combinations. The M1 and M2 hardware
regressions passed on that device. This is not cross-vendor validation.

### Reference results

The full release matrix on the same GPU ran with validation disabled for
timing. It used the M3 worktree based on `3a84440`, 128 units or centers,
batch size 32, 1,000 epochs, and five paired seeds. All 60 measured runs
completed, with 60,060 epoch rows, 180 tuning trials and no failed measured
runs. Each run had a valid latest and best checkpoint. All 60 runs reached
their validation target; the test learning gates below are distinct.

Each cell is **SGD / AdamW**, aggregated across seeds. Accuracy and RMSE
are held-out medians; resident times are means for all 1,000 epochs,
excluding evaluation and checkpoint I/O.

| Model | Iris test accuracy | Iris resident time | Concrete test RMSE (MPa) | Concrete resident time |
|---|---:|---:|---:|---:|
| MLP | 87.50% / 91.67% | 5.86 s / 7.14 s | 6.052 / **5.665** | 35.09 s / 33.72 s |
| Fixed RBF | 91.67% / 91.67% | 3.43 s / 3.68 s | 8.446 / 8.443 | 13.03 s / 13.64 s |
| Trainable RBF | 91.67% / 91.67% | 6.68 s / 7.46 s | 7.630 / 6.674 | 39.56 s / 39.76 s |

All three AdamW configurations passed the Iris gate (90% minimum;
majority baseline 33.33%). All six Concrete configurations beat the
17.018 MPa training-mean baseline. The preliminary run with the narrower
M2 width floor missed the fixed-RBF Iris gate; the complete matrix used
the wider, shared Iris initialization documented in the example guide.
These are single-device observations, not performance guarantees.

The benchmark wrote raw reports under `target/m3-acceptance/`, including
`runs.csv`, `aggregate.csv`, `gates.csv` and `checksums.txt`. The result
checksums (FNV-1a 64-bit) are `b30e63fc8a149c81` for `runs.csv`,
`17f111deb0c22dcd` for `aggregate.csv`, and `22096c6d980bc018` for `gates.csv`.
