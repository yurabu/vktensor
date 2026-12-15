# M3 tabular training example

The `m3` example trains, resumes, predicts, and runs the M3 reference
comparison. See the [M3 specification](../../docs/specs/m3-classification-and-checkpoints.md)
and [checkpoint format](../../src/checkpoint.rs). Commands below use
PowerShell at the repository root.

## Offline smoke and process restart

`smoke` generates a 45-row, three-class dataset. `smoke-regression` instead
generates 45 scalar regression rows. Neither reads external data. For an
epoch-boundary restart with masked training tails, use a fresh directory:

```powershell
cargo run --release --example m3 -- train --dataset smoke --model trainable-rbf `
  --optimizer adamw --batch 8 --hidden 8 --seed 0 --epochs 10 --stop-after 4 `
  --out .\target\m3-smoke
cargo run --release --example m3 -- resume --dataset smoke --epochs 10 `
  --out .\target\m3-smoke

$bestEpoch = (Import-Csv .\target\m3-smoke\runs.csv).best_epoch
'0.1,1','3.4,2','6.7,3' | Set-Content -Encoding ascii .\target\m3-smoke\inputs.csv
cargo run --release --example m3 -- predict `
  --checkpoint ".\target\m3-smoke\best-$bestEpoch.vkt" `
  --input .\target\m3-smoke\inputs.csv --output .\target\m3-smoke\predictions.csv
```

Train accepts `--model mlp|fixed-rbf|trainable-rbf` and
`--optimizer sgd|adamw`. Use `--lr` to override the default `0.01` for SGD
or `0.001` for AdamW. `--epochs` is the total budget, not the number of
additional epochs. `--stop-after` stops after checkpointing that epoch;
it does not evaluate the test set. Resume uses the checkpoint's model,
normalization, batch size, seed, optimizer and learning rate. It checks
the supplied dataset and reconstructed split before restoring.

`latest.vkt` is for continuation. It records the current best epoch
and validation score and refers to the separate `best-<epoch>.vkt`.
The best checkpoint is saved before replacing `latest.vkt`; only after
that replacement can the previous best be removed. Keep both files for
resume, or distribute just the best file for prediction. Prediction
needs neither the training data nor the optimizer state in memory.

Prediction input is headerless CSV, one row of raw features in the
dataset's feature order. Its CSV output has zero-based `row` followed
by `prediction_0` in original target units for regression, or `prediction`
and one softmax score column per class for classification. Argmax ties
choose the lowest class index. Without `--output`, prediction CSV goes to
standard output. `--validation` requires the Khronos Vulkan validation
layer and enables synchronization validation; `--device N` selects a
loader device index. Software Vulkan requires explicit `--allow-software`.

To check a restart against uninterrupted training, repeat the first `train`
command without `--stop-after` and with a different output directory.
Compare the two `latest.vkt` files with `Get-FileHash`, and compare
predictions from the selected best files. Repeat for both fixtures, both
optimizers and all three models. Exact equality is a same-device,
same-build check, not a cross-vendor guarantee.

## Supplied data formats

- **Iris:** supply `bezdekIris.data` from [UCI Iris](https://archive.ics.uci.edu/dataset/53/iris)
  as `--data FILE` with `--dataset iris`. Keep all 150 rows, with no header:
  sepal length, sepal width, petal length, petal width (all cm), then
  species. Ordered classes are `Iris-setosa`, `Iris-versicolor`,
  `Iris-virginica`. `iris.data` is also accepted; record which file was used.
  The split targets 70/15/15 by class, groups identical input features
  even across labels, and requires every class in every partition. Ties
  in the assignment cost use train, then validation, then test order.
- **Concrete:** export the first worksheet from
  [UCI Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)
  to comma-delimited CSV for `--dataset concrete --data FILE`. Follow
  exactly the M2 layout: all 1,030 rows in source order, optional workbook
  header beginning with `Cement`, decimal point, columns cement, blast
  furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine
  aggregate (all kg/m³), age (days), then strength (MPa). The split is
  exactly the M2 seeded split. Concrete scores use original MPa units.

Neither dataset may be omitted or replaced by a smoke fixture in a
reference run. Each split records the input checksum, ordered split ID,
class counts, seed, and training-only normalization in `split.txt`.

## Reference comparison

Use the prepared local files (adjust their paths if stored elsewhere)
and a **new output directory**. Do not enable validation during timed
measurements.

```powershell
Remove-Item Env:VKTENSOR_VALIDATION -ErrorAction SilentlyContinue
cargo run --release --example m3 -- benchmark `
  --iris .\target\m2-acceptance-inputs\bezdekIris.data `
  --concrete .\target\m2-acceptance-inputs\concrete.csv `
  --out .\target\m3-reference
```

The defaults are 60 measured runs: 2 datasets × 3 models × 2 optimizers ×
5 seeds (`0..4`), with 128 units/centers, batch size 32, and 1,000 epochs.
`--epochs 1 --seeds 1 --hidden 8` is a short report-format smoke run, not
acceptance evidence. One disposable warm-up step precedes tuning. The
three validation-only trials per cell use SGD rates `0.0025, 0.01, 0.025`
or AdamW rates `0.0003, 0.001, 0.003`, each for ten epochs (or the shorter
smoke budget). A trial's score is its best validation score, including
epoch zero; ties between rates choose the first grid entry. Measurement
starts from the original parameters. The paired run reuses the split,
initial parameters, and cyclic epoch order across optimizers. The RBFs
share sampled training centers, effective widths and head initialization.
Iris uses the M2 width heuristic with a minimum standard deviation of
`1.0` in normalized feature units; this prevents near-duplicate training
flowers from producing isolated bases. Concrete retains the M2 minimum
of `0.1`.

At epoch zero and after every epoch, classification records FP64
cross-entropy, accuracy, macro-F1 and per-class precision, recall and F1
with confusion counts (true class as rows); regression records original-unit
MSE, RMSE, MAE and R². Selection retains the earliest minimum validation
cross-entropy or RMSE. The measured run continues for the entire budget
even after the validation target is reached. The selected checkpoint
is scored once on test data. Resident timing includes completed update
submissions only; checkpointing, validation metrics and other transfers
are outside it but inside end-to-end timing. On resume, epoch residence
and crossings carry over from retained epoch rows; I/O and end-to-end
timings in the final summary describe the final process.

Reports are CSV:

| File | Contents |
|---|---|
| `runs.csv` | Per-seed metrics, validation crossing or `not reached`, checkpoint I/O and sizes, device counters and time budgets |
| `trials.csv` | Validation-only trials, grids, scores and failures |
| `aggregate.csv` | Mean, sample standard deviation and median; target-only statistics include success denominators |
| `gates.csv` | Concrete baseline and Iris AdamW gates; smoke runs and Iris SGD gates are unverified |
| `failures.csv` | Failed measured runs, which are not dropped from attempted counts |
| `<run>/epochs.csv` | Cumulative updates, resident time, training and validation metrics |
| `<run>/classes.csv` | Per-class ratios and ordered confusion counts for classification |
| `metadata.txt`, `checksums.txt` | Invocation, revision and dirty status, GPU and driver, timing settings and FNV-1a root report identities |

`train`/`resume` write `epochs.csv`, optional `classes.csv` and `runs.csv`
directly under `--out`. Gate misses or failed runs produce a nonzero
benchmark exit status **after** writing the reports and checksums. Missing
external data is an error, not a claim that the gate passed.
