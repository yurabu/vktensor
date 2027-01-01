# M4: Scalable training and practical usability

**Status:** Implemented; the reference benchmarks passed on Intel Arc Pro
B50. Release is deferred. The [M4 example](../../examples/m4/README.md) extends
[M3](m3-classification-and-checkpoints.md) without replacing the fixed-shape
Vulkan API. See [verification evidence](#verification-evidence).

## Outcome

A Rust application can train, evaluate, save, resume and predict on its own
numeric data without implementing a batch scheduler or packing parameters.
The same workflow can process a file larger than the configured memory
budget. Model parameters, gradients and optimizer state stay on the GPU;
only the dataset needs to move through bounded buffers.

Keep the one-hidden-layer MLP, fixed Gaussian RBF and trainable Gaussian
RBF, FP32, MSE and multiclass cross-entropy, SGD and AdamW. Support one
physical Vulkan GPU per plan. Do not silently switch to CPU execution.

## Implementation sequence

1. Define the dataset schema, repeatable row source and split identities.
2. Implement memory estimates, reusable uploads and bounded batch assembly.
3. Expose training, evaluation, checkpoint continuation and prediction in
   the library. Demonstrate them from a thin example.
4. Verify equivalence and restart on offline fixtures. Pilot MNIST and
   freeze the reference configuration before scoring the official test set.
5. Run MNIST and HIGGS, identify bottlenecks and measure any optimizations.
6. Publish reproducible commands, reports and release evidence.

## DATA-04: Dataset contract

Accept in-memory rows and a reopenable local CSV file. Require an explicit
schema: header policy, ordered numeric feature columns, one target column
and task (scalar regression or single-label classification). Support column
indices for headerless files and unique names for headers. Record class
order explicitly or derive a deterministic order from training labels.
Reject unknown evaluation classes, missing fields, inconsistent row lengths,
non-finite numbers and invalid schemas with source and row/column context.
Never substitute generated data for an unavailable file.

Support predefined partitions and a seeded, reproducible split (default
70/15/15). Assign each source row to exactly one partition. Use stable row
identities independent of buffer size. Record the split algorithm, version,
seed, partition counts and content fingerprints. Reject empty required
partitions. Preserve M3's dataset-specific split rules for its fixtures.

Fit transforms using training rows only. Compute statistics incrementally
with FP64 accumulators; use scale one for constant features. Save feature
order, transforms and label mapping for prediction. Report regression
metrics in original units. Reopening a file for preprocessing is allowed;
materializing the entire file or a per-row index in RAM is not required
and is prohibited in bounded mode.

**Verification:** compare in-memory and CSV rows, splits, transforms and
labels; change held-out values and verify that training statistics do not
change. Cover malformed input, constant columns and unknown classes.

## STREAM-04: Resident and bounded execution

| Mode | Required behavior |
|---|---|
| Resident | Upload the dataset once. Preserve existing resident training and explicit readback semantics. |
| Streaming | Read at most a configured chunk at a time per buffer slot, reuse staging and device storage, and wait for completion before recycling a slot. Bound the number of slots. |

Start with one synchronous slot. Overlap is optional. Define a sequential
order and a deterministic chunk-local shuffle keyed by seed, epoch and
chunk number. Document that this is not a global permutation. Do not
promise the same shuffled order across chunk sizes. Evaluation and batch
prediction preserve source order within the requested partition.

Carry incomplete batches across chunk boundaries, even when the chunk is
smaller than the batch. Mask only the final partial batch of each epoch.
For `N` training rows and batch size `B`, require exactly `ceil(N / B)`
successful updates per completed epoch. Weight metrics by valid rows, not
by chunks or batches. Propagate read, upload and rejected-update failures;
never report a partial epoch as complete.

**Verification:** use unique row IDs and compare the visited sequence with
an independent host schedule. Test chunk sizes `1`, `B-1`, `B`, `B+1`
and larger than the fixture, with both exact and partial epoch tails.
Require zero duplicates, omissions or split leakage. For identical initial
state and row order, compare resident and streamed losses, predictions,
parameters and optimizer moments using the [M2](m2-training.md) numerical
tolerances and M3 classification checks. Cover all 12 model/loss/optimizer
combinations. Different shuffle orders are not an equivalence test.

## MEM-04: Memory budget

Before allocating the training plan, report checked byte estimates for
parameters, gradients, optimizer state, scratch, resident data or streamed
chunks, staging and host preprocessing buffers. Distinguish fixed model
cost from dataset-dependent cost. Include slot count, padding and alignment
in allocation estimates. Reject overflow, unsupported device limits and
budgets too small for the requested plan with an actionable diagnostic.
Do not silently reduce the batch size or change execution mode.

Expose separate host and device dataset-buffer limits. Count all live
dataset copies, including carry rows, shuffle storage and staging, against
their respective limits. Report peak tracked allocations separately from
process memory and driver-reported usage. Stream metrics and predictions
to a caller-supplied sink rather than retaining every output.

**Verification:** with fixed model, schema, batch, chunk and slot count,
process generated file sources of at least 10 and 100 full chunks. Require
both peaks within budget and no growth in reserved dataset-buffer capacity
with row count. After warm-up require zero new Vulkan memory allocations,
pipeline creations or device-wide idle calls in the training loop. Count
streaming transfers explicitly; the resident zero-transfer guarantee does
not apply to chunk uploads.

## TRAIN-04: Public workflow

Expose a Rust library API for dataset construction, model initialization,
fit, evaluation, save, resume and batched prediction. Keep the existing
low-level API. A caller chooses model kind, hidden units or centers, loss,
optimizer, learning rate, seed, batch size, epoch budget and data mode.
Validate incompatible options before dispatch. Provide progress and
per-epoch metrics without requiring a CLI or a per-update host readback.

Support optional early stopping after a positive number of consecutive
validation evaluations without improvement. Evaluate at epoch zero and
after each completed epoch. Minimize validation cross-entropy or original-
unit validation RMSE; ties retain the earliest checkpoint. Report best and
last epochs separately. Disable early stopping for fixed-budget comparisons.
Score the selected model on test data only after selection.

**Verification:** provide a runnable example using only public library APIs
for classification and regression, including an offline smoke dataset,
CSV training, resume and prediction without the original training file.
Check validation ties, patience expiry, prediction order and masked tails.
Document commands, input schemas, outputs and error handling.

## CKPT-04: Streaming continuation

Preserve [CKPT-03](m3-classification-and-checkpoints.md#ckpt-03-checkpoints),
including atomic replacement and separate best and latest checkpoints.
Persist or reproducibly reconstruct the source and split fingerprints,
schema, transforms, execution mode, order algorithm/version, order-affecting
chunk settings, next epoch, best score and early-stopping counter. Reject
incompatible resumes before updating the model. Reopen the source at an
epoch boundary; mid-epoch recovery is out of scope.

Keep M3 version 1 checkpoints readable for their original workflows. If
new fields require a format change, version it and test compatibility.
Never infer missing streaming state from an old checkpoint.

**Verification:** compare ten uninterrupted streamed epochs against four
epochs followed by a new process and six more epochs, for all 12 combinations
on the same build and GPU. Require identical row order, counters, selected
epoch and restored state bits, then M3 numerical agreement after continuation.
Also interrupt during a chunk, restart from the last completed epoch and
verify the result. Test changed input content, shuffle settings and a
restart just before early stopping.

## Adaptive training compatibility (planned)

The [adaptive runner](adaptive-training.md) must not bypass CKPT-04
checks to append rows. Add a training-only shard reader using frozen
parent transforms and a generation-specific order identity. Test a batch
spanning two shards, unchanged validation/test membership, and rejection
when the anchor plan or ID checks exceed MEM-04. Compare paired statistics
for sequential resident and streamed execution with uneven chunk sizes.

## CLASS-04: MNIST classification

Use local [MNIST](https://yann.lecun.com/exdb/mnist/) IDX images and labels.
Validate magic, dimensions, lengths, counts and labels. Flatten 28 by 28
pixels in row-major order and divide by 255. Use a fixed seeded stratified
55,000/5,000 train/validation split of the official training set. Preserve
the official 10,000 test examples. No augmentation or pretrained features.

Start the validation-only pilot with 128 units or centers, batch 256,
AdamW, cross-entropy and 20 epochs. Give each model the same tuning budget.
Record all trials, including failures. Pair the RBF initial centers, widths
and head weights. Freeze the split, initialization, learning rates, budget
and gates in this specification before the official test comparison.

| Model | Frozen median test accuracy gate over seeds 0, 1 and 2 |
|---|---:|
| MLP | >= 95% |
| Fixed RBF | >= 85% |
| Trainable RBF | >= 90% |

The targets are unchanged from the proposal. The reference uses the pilot's
128 units or centers, batch 256 and 20 epochs. Both RBF models use the same
K-means++ initialization, three refinement passes on at most 2,048 training
rows, and a 0.5 width scale. The split and rates are frozen below, based on
validation evidence only. A missed frozen gate is a failure, not a reason
to retune on the test set. Report all nine resident runs, confusion
matrices, validation crossings, updates and time to target.
Repeat seed 0 for each model in streaming mode with the same order as its
resident counterpart and verify numerical agreement.

CLASS-04-FROZEN-V2 808f9119e8e9a36e 71a4614f1ff16f2d 0.001 0.95 0.003 0.85 0.5 kmeans 0.003 0.90 0.5 kmeans

## SCALE-04: Full HIGGS streaming run

Use the complete decompressed [UCI HIGGS](https://archive.ics.uci.edu/dataset/280/higgs)
CSV: 11,000,000 rows, binary label first, 28 numeric features. Use the
first 10,000,000 rows for training, the next 500,000 for validation and
the final 500,000 for test. Standardize from training rows only. Use two
logits with cross-entropy, not a new binary loss.

Minimum reference run: MLP, 128 hidden units, AdamW, learning rate 0.001,
seed 0, batch 1,024, chunks of 65,536 training rows, chunk-local shuffle,
three epochs. Cap dataset buffers at 128 MiB on the device and 128 MiB on
the host, excluding separately reported fixed model and runtime costs.
Stop after epoch one and continue in a new process. Include preprocessing,
validation and test in bounded execution.

Require 9,766 updates per epoch (29,298 total), complete split coverage,
no rejected updates, both memory limits respected and selected test
accuracy above the training-majority classifier on the same test rows.
Report test cross-entropy and throughput. The full dataset need not exceed
physical VRAM; the enforced buffer limits are the scalability test.
Full HIGGS runs for both RBF variants are optional.

## PERF-04: Measurements

Use the Intel Arc Pro B50 as the initial reference, recording the actual
driver and Vulkan versions. Time release builds without validation. Use
the first 262,144 HIGGS training rows for paired resident/streaming
measurements of all three models with identical order and initial state.
Start at 128 units or centers and batch 1,024. Sweep batches 32, 256,
1,024 and 2,048 at fixed width, then widths 64, 128 and 512 at fixed
batch. Do not require a full Cartesian sweep.

Warm up for at least ten updates, restore initial state outside timing,
then measure three complete passes independently. Report median and range
for samples/s and updates/s, upload bytes and time, CPU submission time,
GPU time where timestamps are supported, and peak tracked memory. Mark
unavailable counters explicitly. Separate compute-only timing from streamed
training and full wall time including preprocessing, evaluation and saves.
Do not add overlapping intervals or label host elapsed time as GPU time.

This is a characterization gate, not a minimum speedup claim. Establish
a measured baseline before proposing throughput thresholds. Require matched
before/after results and unchanged correctness for any optimization.

## REG-04: Release checklist

- Pass formatting, strict Clippy, host tests and M1-M4 GPU correctness
  checks with Khronos synchronization validation. Preserve M1 residency,
  M2 MSE/SGD defaults, M3 checkpoint behavior and learning gates. Rerun
  affected real-data comparisons when shared math or preprocessing changes.
- Publish exact commands, revision and dirty state, hardware, build flags,
  dataset checksums, split IDs, settings, per-run and per-epoch metrics,
  failures, aggregates and report checksums. Keep large data and generated
  checkpoints outside source control.
- Mark missing inputs or hardware **unverified**, not passed. Require
  DATA-04 through PERF-04 and REG-04 evidence before declaring M4 complete.
  A single-device result does not establish cross-vendor support.

## Verification evidence

The [public workflow](../../src/workflow.rs) uses one reusable transfer slot.
Streaming batches are assembled in groups of `max(1, floor(chunk / batch))`
whole batches. An incomplete group is uploaded at end of partition. The
source shuffle buffer is separate from this upload group. Use `Config::estimate`
to check both dataset caps before allocating a plan. Estimates cover reserved
buffers, not overall process memory or driver-private allocations.

The [checkpoint layout](../../src/checkpoint.rs) remains version 1. Order
tag 4 distinguishes M4 from M3 tag 1. Resume requires the original settings:
the stored split identity also fingerprints the mode, chunk, shuffle policy
and patience. The number of consecutive non-improving epochs is the last
completed epoch minus the best epoch. Epoch budget can be extended.

On Intel Arc Pro B50, driver 101.9175, the [workflow tests](../../tests/m4_workflow.rs)
with Khronos synchronization validation compared resident and streamed
parameters, optimizer moments and validation selection for all twelve
model/loss/optimizer combinations. Chunks of 1, 3, 4, 5 and 32 rows were
tested with batch 4. A separate process resumed shuffled training after
epoch 4 and matched uninterrupted training through epoch 10. Additional
checks covered read failure during an epoch, a patience tie across restart,
changed data and buffer limits with 10 and 100 chunks.

The release-profile HIGGS run on the same GPU, from an M4 worktree based
on `02fe0a4` with validation disabled, processed all 11,000,000 rows.
It restarted after epoch 1, finished 29,298 updates and selected epoch 3.
Test accuracy was **74.2344%** versus **52.9014%** majority accuracy on
500,000 test rows; mean cross-entropy was **0.513272**. The host and
device dataset reservations were 25,634,821 and 7,610,368 bytes respectively,
below the separate 128 MiB caps. Local reports: `target/m4-higgs-reference/`
(`reports-0` before restart and `reports-1` after restart). The input
fingerprint was `9a874ac85bd5d0b8`; the final `runs.csv` checksum was
`242ad65f1bf78b70`. The pilot ran concurrently; these results establish
coverage and learning, not isolated speed.

The first MNIST pilot used seed 0, 128 units or centers, batch 256,
20 epochs and AdamW rates 0.0003, 0.001 and 0.003 for each model. All
nine trials completed. The following rows use the lowest validation
cross-entropy per model, **not** official test results:

| Model | Rate | Validation cross-entropy | Validation accuracy |
|---|---:|---:|---:|
| MLP | 0.001 | 0.07371 | 97.56% |
| Fixed RBF | 0.003 | 0.89161 | 75.56% |
| Trainable RBF | 0.003 | 0.37891 | 89.34% |

Input fingerprint `808f9119e8e9a36e`, split `71a4614f1ff16f2d`, reports
`target/m4-pilot/reports-0/`, `trials.csv` checksum `af6ad22afcf95686`.
Both RBF validation scores fell below the proposed test thresholds.

The follow-up held the seed, budget and AdamW rate (0.003 for both RBFs)
constant. Each cell is validation accuracy at the lowest validation
cross-entropy, not a test result.

| Centers | Width scale | Fixed RBF | Trainable RBF |
|---|---:|---:|---:|
| Random training rows | 0.25 | 85.30% | 92.78% |
| Random training rows | 0.5 | 84.62% | 90.80% |
| Random training rows | 1 | 75.56% | 89.34% |
| Random training rows | 2 | 55.74% | 87.04% |
| K-means++ with refinement | 0.25 | 81.28% | 93.46% |
| K-means++ with refinement | 0.5 | 88.24% | 92.02% |

This favors clustered centers at scale 0.5 for the paired comparison:
it gives the fixed model the most headroom without changing centers or
widths between the two models. The library defaults remain unchanged
for general datasets. Reports: `target/m4-rbf-width/reports-0/` and
`target/m4-rbf-cluster/reports-0/`.

The frozen comparison completed all nine resident and three streamed runs
with no failures: 252 epoch rows (including epoch zero), 4,300 updates per
run, and 10,000 official test images scored per selected checkpoint.
Each seed-0 streamed run passed the agreement check against its resident
counterpart. All three accuracy gates passed:

| Model | Median test accuracy | Gate |
|---|---:|---:|
| MLP | 97.49% | 95% |
| Fixed RBF | 89.68% | 85% |
| Trainable RBF | 93.07% | 90% |

Reports: `target/m4-mnist-reference/reports-0/`; `gates.csv` checksum
`555225693c5f07c2`, `runs.csv` checksum `7a9b7604e2a10d00`.

The separate PERF-04 release-profile sweep completed 36 configurations
and 108 timed passes. All 18 resident/streaming pairs had identical reported
test accuracy and cross-entropy. Every timed pass recorded Vulkan timestamps,
zero Vulkan memory allocations, zero pipeline creations and zero device-wide
idle calls. At batch 1,024 and width 128 the median training rates were:

| Model | Resident rows/s | Streamed CSV rows/s |
|---|---:|---:|
| MLP | 744,528 | 142,550 |
| Fixed RBF | 1,443,430 | 170,163 |
| Trainable RBF | 291,739 | 111,881 |

These are host elapsed training rates, not kernel throughput. Streaming
includes source reads, parsing and transfers. Local reports:
`target/m4-perf/reports-0/`, `aggregate.csv` checksum `111afd96cce979c7`.
The measurement builds preceded the final shared initialization refactor
and sequential memory estimate refinement. Results are observations for
this worktree and device, not guarantees for a release or other GPUs.

## Follow-up work, not release gates

- **INIT-04 (recommended):** compare training-sample initialization with
  bounded K-means++ and mini-batch refinement. Estimate widths from nearby
  centers, handle duplicates, and report initialization cost separately.
- **BENCH-04 (recommended):** compare an optimized CPU implementation with
  GPU resident and streamed execution at matched precision, order, model
  and update count. Report crossover points, not a presumed GPU win.
- **FASHION-04 (optional):** repeat the MNIST protocol on Fashion-MNIST.
- **PORT-04 (hardware dependent):** repeat correctness checks on AMD and
  NVIDIA hardware and identify each verified device and driver.

Defer arbitrary graphs, deeper models, general autodiff, mixed precision,
multi-GPU execution, ridge solvers, language bindings and multimedia.
