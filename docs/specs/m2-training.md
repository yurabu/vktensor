# M2 specification: GPU training and MLP vs Gaussian RBF benchmarks

**Status:** Proposed, not implemented. Builds on [M1 inference](m1-forward-inference.md)
and the [model equations](../architecture.md#models). The criteria below are
targets, not measured results.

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
`dRaw = dSigma * sigmoid(raw)`. Refresh inverse scales before the next
forward pass. Never allocate `[B,M,D]` differences. Fixed RBF must leave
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
  and images. Sweep 32 and 512
  hidden units as additional Concrete comparisons. Run 1,000 epochs for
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

At implementation time, add exact verification commands, dataset preparation
instructions and a hardware results section as in [M1](m1-forward-inference.md#acceptance-and-reporting).
Keep M1 checks passing. Do not infer cross-vendor support from one device.
