# M2 specification: GPU training and MLP vs Gaussian RBF benchmarks

**Status:** Implemented. Builds on [M1 inference](m1-forward-inference.md)
and the [model equations](../architecture.md#models). See
[hardware evidence](#hardware-evidence) for verified runs and their limits.

## Outcome

Train the two M1 networks on a single Vulkan GPU. Answer three questions
on the same data: which model predicts unseen samples most accurately,
how many updates does it need to reach a given error, and how long do
those updates take? Report memory use alongside quality and time.

Compare three configurations:

| Configuration | Trainable parameters | Frozen parameters |
|---|---|---|
| MLP | Both linear layers, including biases | None |
| Fixed RBF | Linear head and bias | Centers and widths |
| Trainable RBF | Linear head, bias, centers and raw widths | None |

**Not in M2:** general autodiff, classification losses, AdamW, K-means,
ridge fitting, dataset streaming, video or text encoders. M2 measures
performance but sets no throughput floor or requirement that one model win.

## Implementation sequence

| Step | Deliverable | Exit check |
|---|---|---|
| M2.1 | Mean squared error (MSE), linear backward and plain SGD | Verify the shared head's gradients and one update against FP64 |
| M2.2 | ReLU and Gaussian backward, resident training plans | Pass gradient, lifetime and synthetic learning checks for all three configurations |
| M2.3 | Seeded initialization, splits, normalization and resident minibatches | Train on UCI Concrete Strength, including the last partial batch |
| M2.4 | Reproducible comparison runner and CSV output | Compare all three configurations on synthetic data, Concrete and Wine Quality |
| M2.5 | Real image reconstruction | Export matched reconstructions, error maps and held-out pixel scores |

## Adaptive training compatibility (planned)

[CTRL-09](adaptive-training.md) changes only the rate between epochs.
Keep MSE gradients and the fixed-rate benchmarks unchanged. Replay a
recorded rate sequence against the FP64 SGD reference for all three
models including a partial batch. A flagged row still contributes to
the update; the error fence is not a gradient clip or benchmark target.

## Training contract

### TRAIN-01: Loss and updates

For predictions `Y` and targets `T` of shape `[B,O]`, let `N` be the
number of valid rows in this batch. Exclude padded rows from every sum.

```text
loss = sum((Y - T)^2) / (N * O)
dY   = 2 * (Y - T) / (N * O)        # zero on padded rows
p    = p - learning_rate * dP
```

Use the [affine and Gaussian derivatives](../architecture.md#models).
Sum bias gradients over rows; do not average a second time. Set the ReLU
derivative to zero at and below zero. Compute all gradients from the same
pre-update parameters. One iteration means one SGD update, without momentum
or weight decay. Report the pre-update batch loss separately from evaluation
loss. Reject invalid shapes, empty batches and non-finite or non-positive
learning rates before submission.

For trainable widths use `sigma = softplus(raw) + 1e-4` in normalized
feature units, with numerically stable softplus and
`dRaw = dSigma * sigmoid(raw)`. Evaluate the current effective width in
the forward pass; do not cache stale inverse scales. Never allocate
`[B,M,D]` differences. Fixed RBF must leave
centers and widths bitwise unchanged. Fail runs with non-finite loss,
parameters or gradients; record the failing step rather than dropping a run.

### TRAIN-02: Execution and residency

Compile a fixed-shape training sequence with reusable scratch. A step
performs forward, loss, backward and update on Vulkan. Keep inputs,
targets, parameters, activations and gradients on the device. Evaluation
reads a completed parameter state without updating it. Preserve M1's
device checks, explicit transfers, pending-resource lifetimes and `Busy`
behavior for a single scratch slot.

After warm-up, run 100 consecutive resident updates per configuration
without evaluation or readback. Require zero tensor transfer bytes, Vulkan
memory allocations, pipeline creations, waits between kernels and device-wide
idle calls in that region. Completion waits between steps are permitted and
count toward wall time. Verify the final parameters against a repeated-step
reference on a small fixture. Run with synchronization validation and test
early handle drops, pending reuse and evaluation after training.

### TRAIN-03: Numerical checks

Use independent CPU FP64 loops on the original FP32 values. Check loss,
each trainable gradient and the updated tensors, not just decreasing loss.
Start with M1 fixtures M and R, nonzero residuals and a learning rate of
`0.01`. Include unequal widths, multiple outputs and an odd batch size.
Check the ReLU zero convention directly. For central finite differences,
shift preactivations away from zero and verify neither perturbation changes
the active set. Perturb raw widths, not inverse scales.

For these small one-step fixtures require finite values, matching shapes
and elementwise error `<= 1e-5 + 1e-4 * abs(reference)`. For the 100-step
check use `1e-4 + 1e-3 * abs(reference)` on a smooth, stable fixture.
Report operation, parameter, index, expected and actual values on failure.
Also compare a masked tail against the same unpadded rows and verify each
training row contributes exactly once per epoch.

## DATA-02: Datasets and learning checks

Keep unit tests and generated GPU fixtures offline. Run external benchmarks
separately with explicitly supplied local files. Record source, version,
file checksum, preprocessing and split identifiers. Missing data means
**unverified**, not a passing benchmark or a synthetic substitute.

| Data | Inputs -> targets | Required check |
|---|---|---|
| XOR, four binary pairs | 2 -> 1 | MLP learns all four labels at threshold `0.5`; verify hidden weights change |
| Sine, 4,096 evenly spaced points on `[-pi,pi]` | 1 -> 1 | All three beat the training-mean predictor on held-out points |
| Gaussian surface, `128 x 128` grid on `[-1,1]^2` | 2 -> 1 | Compare all three on `exp(-8*((x-0.3)^2+y^2)) - 0.5*exp(-16*((x+0.4)^2+(y-0.2)^2))` |
| [UCI Concrete Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength), 1,030 rows | 8 -> 1 | First real-data gate: predict compressive strength in MPa |
| [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality), 1,599 red and 4,898 white rows | 11 -> 1 | Run red and white separately; treat quality as regression |
| One redistributable or user-supplied RGB photograph | 2 -> 3 | Predict RGB in `[0,1]` from normalized pixel coordinates |

Except for XOR, use a deterministic 70/15/15 train/validation/test split.
Keep duplicate input rows in the same partition. Fit normalization on
training rows only; record constant columns and use scale one for them.
Report predictions and errors in original target units. Shuffle training
rows only. Upload once, gather batches on-device and mask the final batch.
Aggregate metrics by valid element count, not by averaging batch means.

For Concrete, require each configuration's median test RMSE across seeds
at the reference size to beat predicting the training mean. Report Wine
and surface results even if a model loses to that baseline. For the image,
hold out pixels, not color channels. Save the original, split mask, full
reconstructions and absolute error maps at epochs 1, 10, 100 and 1,000.
Report held-out RGB RMSE and PSNR (`-10 * log10(MSE)` for unit range,
infinite for an exact match). This tests interpolation within one image,
not generalization to new photographs.

## BENCH-02: Comparison protocol

### Matched runs

- XOR is a full-batch MLP smoke test, not a benchmark. For comparisons use
  `H = M = 128`, batch size 32 for tabular data and 256 for generated data
  and images. Sweep 32 and 512 hidden units as additional Concrete
  comparisons. Run 1,000 epochs for
  the fixed-budget comparison. Use seeds 0 through 4 and publish the
  generator and split algorithm. Pair splits and epoch orders across models.
- With one width per center, both models store `D*H + H + H*O + O`
  parameters at equal hidden size. Report trainable counts separately:
  fixed RBF trains only `H*O + O`. Equal counts do not imply equal work.
- Use seeded He initialization for the MLP hidden layer. Sample RBF centers
  from training inputs and document the width heuristic. Start both RBF
  variants from matching effective widths, centers and head parameters.
  Record head initialization, all seeds and learning rates. Allow the same
  number of tuning trials per configuration, using validation data only.
- Before running, fix a common validation RMSE target per dataset, expressed
  as a fraction of the training-mean predictor's validation RMSE. Record the
  fraction. Evaluate at epoch zero and after every epoch. Record the first
  observed crossing, not an interpolated iteration. Continue to the fixed
  budget. Report misses as `not reached` and give the success count.
- Compare validation quality at equal elapsed training time using the last
  completed epoch within a common declared time budget. Select the lowest
  validation RMSE checkpoint per run, breaking ties by earliest epoch.
  Evaluate it once on the test partition. Never select settings on test data.

### Measurements and evidence

Use a release build. Record revision, GPU, driver, validation settings,
dimensions, batch counts and warm-up steps. Warm up on disposable state,
then restore identical starting conditions. Separate validation-enabled
correctness runs from timed runs. Measure completed work, not enqueue time.

Export per-epoch CSV rows keyed by dataset, configuration, size and seed,
plus a per-run summary and aggregate table. Include:

- Training and validation MSE, RMSE curves versus epoch, cumulative updates
  and elapsed time; held-out MAE, RMSE and R-squared for scalar regression.
- Epoch, updates and elapsed time to target; total updates, resident training
  wall time, mean time per epoch and valid training samples per second.
- Initialization and upload time separately. Report end-to-end wall time
  from data loading through final evaluation, including transfers. Exclude
  evaluation, checkpoint copies and image exports from resident training time.
- Parameter, gradient and peak scratch bytes, peak total device allocation
  and transfer bytes by direction. Label estimates separately from counters.
- Mean and sample standard deviation across seeds, plus medians for the
  learning gates. Summarize time to target over successful runs only, with
  the denominator visible. Keep failures and raw measurements in the report.

Training metrics in `epochs.csv` use the model at the end of the epoch, not
an average of the pre-update losses. `runs.csv` contains the selected test
metrics and timings. `aggregate.csv` contains paired-seed summaries.
`trials.csv` records each learning-rate trial and its first failed step, if
any. A failed measured run appears in `failures.csv` and leaves any completed
epoch rows intact. Missing sample standard deviations (fewer than two
observations) are represented as `NaN`. `metadata.txt` lists split sizes,
SplitMix64 seeds, FNV-1a file and split checksums, and normalization statistics.
Peak allocated bytes count live `VkDeviceMemory`, including staging and
overlapping checkpoints, but not driver-internal memory.

The split groups rows by their input bits (canonicalizing signed zero),
shuffles the groups with seeded Fisher-Yates, and assigns groups by their
midpoint in the shuffled row order. The runner shuffles training rows once
with Fisher-Yates. Each epoch gathers a seeded cyclic permutation with a
stride coprime to the training row count; it covers each row once without
uploading new index data. RBF initialization samples training centers with
replacement and uses twice the distance to the nearest distinct center
(minimum `0.1`, fallback `1.0` when no distinct center exists). Both RBFs
receive the same head, also used to initialize the MLP head. The head
weights are normal with standard deviation `1/sqrt(H)` and zero bias.
The three learning-rate trials use `0.0025`, `0.01`, and `0.025` times
`min(1,128/H)`, each for up to 10 epochs. The score is the best validation
RMSE in the trial. The measurement restarts from the original parameters.

## Running the checks

The public [training API](../../src/training.rs) uses one packed parameter
slice at compilation. It is hidden weights and biases for MLP, or centers
and widths for RBF, followed by head weights and bias. Use actual widths
for fixed RBF and raw widths for trainable RBF. `step` returns a submission
and writes the pre-update MSE to the caller's `[1]` tensor. Wait before
reusing the plan. `predict` uses the same slot and writes zero to padded
output rows. `check_finite` explicitly reads the first rejected step; a
rejected step freezes the parameters rather than partially updating them.
`parameters` returns the packed values for a valid checkpoint.

On a physical GPU with the Khronos validation layer available:

```powershell
$env:VKTENSOR_VALIDATION = '1'
cargo test --all-targets -- --include-ignored --nocapture
Remove-Item Env:VKTENSOR_VALIDATION
```

`cargo test --lib` and `cargo test --example m2_benchmark` are offline
host-only checks by default. The release benchmark below times completed
GPU updates without synchronization validation. Use a new output directory
for each run to avoid overwriting reports.

- Concrete: download the UCI workbook and export the first worksheet to
  comma-delimited CSV, with eight numeric features then the MPa target.
  Remove the workbook header or preserve the header beginning with `Cement`.
  Use a decimal point and retain all 1,030 rows in source order.
- Wine: extract the UCI archive and use the original semicolon-delimited
  `winequality-red.csv` and `winequality-white.csv`.
- Photo: provide a binary P6 RGB PPM with maximum value 255. Start with a
  small, redistributable or user-owned photograph. The runner exports the
  original, the train/validation/test mask (red/green/blue), and per-model
  RGB predictions and error maps at the specified epochs.

```powershell
cargo run --release --example m2_benchmark -- --out .\target\m2-results `
  --synthetic --concrete .\data\concrete.csv --wine-red .\data\winequality-red.csv `
  --wine-white .\data\winequality-white.csv --photo .\data\photo.ppm
```

Add `--epochs 20 --seeds 1 --hidden 128` for a smoke run, not acceptance.
With no dataset flags, the runner uses the generated sine and surface.
Use `--target-fraction` and `--time-budget-seconds` to declare alternatives
to the default `0.8` target fraction and `1 s` resident time budget. If a
run is interrupted, repeat the same command with `--resume`. The runner
keeps only runs with the expected total update count, removes partial
epoch and trial rows, and rebuilds aggregate and metadata files. Do not
change datasets or settings when resuming.

## Hardware evidence

The M2 implementation on top of `4beccff` was tested on an Intel Arc Pro B50
(driver `101.9175`, Vulkan `1.4.359`). With Khronos synchronization validation
enabled, all M1 and M2 hardware tests passed, including finite differences
for the MLP and Gaussian feature parameters, masked tails, pending submissions,
numerical failure handling, and 100 resident updates per model. The latter had no tensor
transfers, memory allocations, pipeline creations, inter-kernel host waits,
or device-wide idle calls in the measured region. This is not cross-vendor
validation.

The full release comparison used 1,000 epochs and five paired seeds.
Validation layers were disabled for timing. It completed 120 runs, 120,120
epoch rows, 360 tuning trials, 24 aggregate groups, and 126 PPM artifacts
without a recorded failure. Each aggregate contains all five attempted
runs. The common per-split validation target was 80% of the training-mean
predictor's validation RMSE.

The following values are `MLP / fixed RBF / trainable RBF`. RMSE is the
median held-out result; resident seconds are the mean for 1,000 epochs.

| Dataset (`H=M=128`) | Baseline RMSE | Test RMSE | Resident seconds | Runs reaching target |
|---|---:|---:|---:|---:|
| Sine | 0.7011 | 0.0174 / 0.0073 / **0.0021** | 12.48 / **8.80** / 14.16 | 5 / 5 / 5 |
| Surface | 0.2154 | 0.0248 / 0.0080 / **0.0013** | 51.60 / **36.87** / 41.49 | 5 / 5 / 5 |
| Concrete (MPa) | 17.0181 | **6.0522** / 8.4460 / 7.6305 | 25.02 / **10.39** / 24.96 | 5 / 5 / 5 |
| Wine Red | 0.8103 | 0.6613 / **0.6531** / 0.6577 | 30.89 / **17.33** / 31.72 | 4 / 4 / 4 |
| Wine White | 0.8969 | 0.7255 / 0.7280 / **0.7177** | 67.85 / **52.23** / 78.19 | 3 / 2 / 4 |
| Photograph | 0.2049 | 0.1250 / 0.1136 / **0.1101** | 16.71 / **12.85** / 20.89 | 5 / 5 / 5 |

Concrete also exercised the required size sweep:

| Units or centers | MLP RMSE | Fixed RBF RMSE | Trainable RBF RMSE |
|---:|---:|---:|---:|
| 32 | **7.004** | 9.600 | 8.294 |
| 128 | **6.052** | 8.446 | 7.630 |
| 512 | **6.875** | 8.059 | 7.807 |

The photograph was a 64 x 64 downsample of NASA
[AS11-40-5903](https://images.nasa.gov/details/as11-40-5903).
All epoch 1, 10, 100, and 1,000 reconstruction and error-map exports were
present. Median held-out PSNR was 18.06 dB (MLP), 18.90 dB (fixed RBF),
and 19.16 dB (trainable RBF).

The raw reports are under `target/m2-acceptance/`. SHA-256:

- `runs.csv`: `AB3D0B8956392B0192386045F582C0CC0750FCB499E3B905004C6DD1F4AA6104`
- `epochs.csv`: `680D2AD6C64B4C77F5609E2F0D8F1C8EDADFFE0306F417C38E4C413A0FE81F03`
- `aggregate.csv`: `C63AEDEB22D92F26B5D06779B738BCD9D8A439D70641EC3EEB91778CA20C0263`
- `metadata.txt`: `99AC27AC043F6D9EA152048057ABBF960B599D48E6255B401783DCCB474B118F`

These are single-device observations, not performance guarantees.
