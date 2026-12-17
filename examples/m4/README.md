# M4 workflow and benchmarks

Run from the repository root in PowerShell. `cargo run --example m4 -- --help`
lists options. The example uses the public `dataset`, `workflow` and
`checkpoint` APIs, not a separate training implementation. Use a **new or
empty** output directory for each experiment. Keep data, reports and model
files outside source control.

## Offline classification, restart and prediction

```powershell
$opts = @('--dataset','smoke','--batch','8','--chunk','7','--shuffle','--out','.\target\m4-demo')
cargo run --example m4 -- train @opts --epochs 4 --no-test
cargo run --example m4 -- resume @opts --epochs 10
$best = (Import-Csv .\target\m4-demo\reports-1\runs.csv).best_epoch
'1,2','0,3','2,4' | Set-Content -Encoding ascii .\target\m4-demo\features.csv
cargo run --example m4 -- predict --checkpoint ".\target\m4-demo\run\best-$best.vkt" `
  --input .\target\m4-demo\features.csv --output .\target\m4-demo\predictions.csv
```

`smoke` and `smoke-regression` each generate 60 two-feature rows. The
default model is an 8-unit MLP, AdamW at 0.001, batch 8, seed 0, three
epochs, streaming in source order with chunk 16. `--model fixed-rbf` or
`--model trainable-rbf` selects Gaussian centers; `--optimizer sgd`
defaults to 0.01. Override with `--lr`. Use `--resident` instead of
`--chunk` and `--shuffle` to upload once. Streaming shuffle is local to
each chunk, keyed by seed and epoch, not a global permutation. Both
dataset-buffer limits default to 134217728 bytes. `--host-limit` and
`--device-limit` set byte counts, not MiB.

`--epochs` is a **total**. Repeat the dataset and settings when resuming;
keep both `run/latest.vkt` and the selected `run/best-<epoch>.vkt`. An
interrupted epoch restarts at its beginning. Use `--no-test` on intermediate
runs. Validation starts at epoch zero; earliest minimum cross-entropy
(classification) or original-unit RMSE (regression) wins. `--patience N`
stops after N consecutive non-improvements. Without it the budget is fixed.

Prediction needs only the selected checkpoint and a headerless CSV of
finite, unquoted raw numbers in the checkpoint's feature order. It emits
zero-based row IDs, predicted labels and probabilities in class order, or
one regression value in original units. Omit `--output` for stdout; a named
output must not already exist. An input or write error can leave partial
predictions; use output only after a successful exit.

## CSV regression

```powershell
'a,b,value' | Set-Content -Encoding ascii .\target\m4-table.csv
1..19 | ForEach-Object { "$_,$($_%3),$($_*0.5)" } | Add-Content -Encoding ascii .\target\m4-table.csv
$opts = @('--dataset','csv','--data','.\target\m4-table.csv','--header','--features','b,a',
          '--target','value','--task','regression','--counts','13,3,3','--batch','4',
          '--chunk','1','--out','.\target\m4-table')
cargo run --example m4 -- train @opts --epochs 1 --no-test
cargo run --example m4 -- resume @opts --epochs 2
```

The prediction feature order here is **b, a**. Use comma-separated UTF-8
records, one per line. With `--header`, specify unique names; without it
use zero-based indices, e.g. `--features '1,0' --target 2`. For classification
use `--task classification` and optional `--classes 'no,yes'`; otherwise
class order is derived lexicographically from training labels. The CLI's
comma-separated lists cannot represent names containing commas.
`--counts` specifies contiguous train, validation, test counts. Omit it
for a seeded 70/15/15 partition. Missing files, malformed records, unknown
classes, incompatible checkpoints and insufficient budgets are errors,
not requests to generate replacement rows or change modes.

## CLASS-04: pilot first, score only after freeze

For general training, `--rbf-width-scale` changes the nearest-center width
heuristic (default `1`). `--rbf-kmeans` instead seeds centers with K-means++
and refines them three times on a deterministic sample of at most 2,048
training rows. Both flags apply only to RBF models. Repeat both settings
when resuming a checkpoint trained with these options.

The two RBF pilots record validation metrics in `rbf-trials.csv` and do not
score the official test set:

```powershell
cargo run --release --example m4 -- mnist-rbf-pilot --data .\target\m4-mnist --out .\target\m4-rbf-width
cargo run --release --example m4 -- mnist-rbf-cluster-pilot --data .\target\m4-mnist --out .\target\m4-rbf-cluster
```

If a freeze uses new RBF settings, use V2 with the same fields as V1 but
append `<scale> <sample|kmeans>` immediately after each RBF accuracy gate.
The scale and center method must agree for the two RBF models.

Put the four uncompressed files `train-images-idx3-ubyte`,
`train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte` and
`t10k-labels-idx1-ubyte` in one directory.

```powershell
cargo run --release --example m4 -- mnist-pilot --data .\target\m4-mnist --out .\target\m4-pilot
```

The pilot validates the IDX source and records its identity, but **never
scores test rows**. It gives each model the same three independent
validation trials (0.0003, 0.001, 0.003), initialization seed 0, and no
early stopping. Review every trial and failure before freezing. Do not
choose rates using test results.

`mnist-score` is deliberately disabled by the proposed
[specification](../../docs/specs/m4-scalable-training.md). Before any test
comparison publish the validation evidence and freeze all settings there.
Include **exactly one** standalone line in that file, starting at column
one, replacing each placeholder:

```text
CLASS-04-FROZEN-V1 <fingerprint> <split_id> <mlp_lr> <mlp_gate> <fixed_lr> <fixed_gate> <trainable_lr> <trainable_gate>
```

Use the two 16-digit lowercase hex values from the pilot's `metadata.txt`,
rates from the pilot grid and accuracy fractions, not percentages. V1
means the fixed stratified 55,000/5,000 split (split seed 0), 10,000
official test rows, pixels divided by 255, sequential order, 128 units or
centers, batch 256, AdamW defaults, cross-entropy, 20 epochs, and the
workflow's seeded initialization (paired training-sample centers, effective
widths and head for both RBFs). A protocol change requires revising the
implementation and freeze version before scoring. Rebuild after editing
the spec; no runtime flag bypasses the embedded freeze.

```powershell
cargo run --release --example m4 -- mnist-score --data .\target\m4-mnist --out .\target\m4-scored
```

The nine resident runs use seeds 0, 1, 2. Each model repeats seed 0
streamed, sequentially, chunk 4096. Compare validation trajectories,
selected epoch, test confusion, and selected and final parameters and
moments (numeric tolerance `1e-4 + 1e-3 * abs(reference)`). `crossings.csv`
records the first validation accuracy crossing with cumulative updates
and training time. `gates.csv` requires all three resident scores, a
passing median and agreement. A miss is a failure, not a tuning opportunity.

## SCALE-04 and PERF-04

Use the complete decompressed UCI HIGGS CSV, no header, class then 28
features. Do not split or truncate it. These are long, real-data commands.

```powershell
Remove-Item Env:VKTENSOR_VALIDATION -ErrorAction SilentlyContinue
cargo run --release --example m4 -- higgs --data .\target\HIGGS.csv --out .\target\m4-scale
cargo run --release --example m4 -- higgs-resume --data .\target\HIGGS.csv --out .\target\m4-scale
cargo run --release --example m4 -- perf --data .\target\HIGGS.csv --out .\target\m4-perf
```

`higgs` checkpoints after epoch one without testing. `higgs-resume`
continues in a new process through epoch three and compares the selected
model with the training-majority label on the same test rows. The split
is 10M/500k/500k, with training-only standardization. Both phases use a
128-unit MLP, two logits, AdamW 0.001, seed 0, batch 1024, chunk-local
shuffle over 65,536 rows and separate 128 MiB dataset limits. Expect
9,766 updates per epoch and 29,298 total.

`perf` requires release without validation. It uses the first 262,144
training rows and official held-out partitions. Each model has paired
resident and sequential streaming runs, seed 0, batches 32/256/1024/2048
at width 128 and widths 64/128/512 at batch 1024 (shared point once).
`passes.csv` records three independent training passes per cell, each
with ten warm-up updates and restoration outside training time.
`aggregate.csv` reports their minima, medians and maxima. `pass_wall_s`
includes setup, warm-up and restoration; a separate one-epoch `runs.csv`
measurement includes reopening and preprocessing the file, evaluation and
checkpoint saves. Rates use training time unless prefixed `compute_`.
Compute includes host waits for submissions; submission time is a subset,
not an additive interval. `gpu_s` uses Vulkan timestamps only for the
measured passes. Unsupported timestamps are `unavailable`, never inferred
from host timings; the aggregate requires all three readings. `allocations`,
`pipeline_creations` and `idle_calls` count Vulkan memory allocations,
pipeline creations and device-wide idle calls during each measured loop,
excluding setup and warm-up. Any nonzero count fails that cell after
reporting the passes and ranges. Ordinary fit runs do not measure GPU time.
Driver memory usage and process peak are marked unavailable.

The OBS-05 baseline counts compute and transfer submissions, timeline
waits, nonblocking completion polls, command recordings, descriptor writes,
push-constant bytes and logical tensor transfer bytes. One M4 update uses
one compute submission and wait. The pass also includes the final status
check (one transfer and wait, eight download bytes), plus upload copies and
waits in streaming mode. `host_wait_s` measures time inside Vulkan timeline
wait calls; `status_s` includes the final status transfer and readback.
These are overlapping parts of `train_s`, not additive intervals.
Push constants carry per-update control data; they are command traffic,
not mapped control writes or tensor uploads.

## Evidence and failures

Each process creates `reports-0`, `reports-1`, etc. Keep them together:
timings cover only that invocation; update counts are cumulative across
restarts. `metadata.txt` records invocation, revision/dirty status, build
and device details, source and split identities, transforms, configuration
and memory estimates. `epochs.csv` records validation metrics, updates
and training timings. `runs.csv` separates best and last epochs, selected
test metrics, throughput, wall time, tracked Vulkan allocation peak and
dataset estimates. `confusion.csv` uses true and predicted class indices
in metadata order. `trials.csv` includes pilot failures. `failures.csv`
and a nonzero exit indicate errors; `checksums.txt` gives FNV-1a-64 of
each report, not checkpoint files. Missing data or hardware is unverified.
`--device N` selects a loader index, `--allow-software` explicitly permits
software Vulkan for debugging, and `--validation` requires Khronos
synchronization validation. Never use a debugging run as timing evidence.
