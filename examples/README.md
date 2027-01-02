# vktensor examples

How to run each example: which datasets it uses, how to download and store
them, and the results that have been verified. Every command is PowerShell run
from the repository root. Build once with `cargo build --release --examples`.

Full flag references live in the per-example guides:
[M3](m3/README.md) and [M4](m4/README.md). The `m2_benchmark` and `m5` examples
have no README; use `-- --help` or the linked specifications below.

## Adaptive training benchmark

The [adaptive benchmark](adaptive_benchmark.rs) compares a parent-only
model, extension from its best checkpoint, and adaptive and fixed-rate
training from scratch. It runs three paired splits and writes per-phase
`summary.csv`, per-epoch `epochs.csv` and `device.txt` to a **new** output
directory. Run the commands below in PowerShell from the repository root.
A physical Vulkan GPU is required. Leave `VKTENSOR_VALIDATION` unset for
these runs because of the [known shader-layout issue](../docs/specs/adaptive-training.md#real-data-benchmark).
If you have more than one GPU, append its Vulkan device index to any run
command.

### Iris: quickest run, no conversion

```powershell
New-Item -ItemType Directory -Force -Path .\data\iris | Out-Null
Invoke-WebRequest 'https://archive.ics.uci.edu/static/public/53/iris.zip' `
  -OutFile .\data\iris.zip -UseBasicParsing
Expand-Archive .\data\iris.zip -DestinationPath .\data\iris -Force

cargo run --release --example adaptive_benchmark -- iris .\data\iris\bezdekIris.data .\target\adaptive-iris
```

### Concrete: recommended for testing training with additional data

```powershell
New-Item -ItemType Directory -Force -Path .\data\concrete | Out-Null
Invoke-WebRequest 'https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip' `
  -OutFile .\data\concrete.zip -UseBasicParsing
Expand-Archive .\data\concrete.zip -DestinationPath .\data\concrete -Force
```

Open `.\data\concrete\Concrete_Data.xls` in Excel or LibreOffice Calc and
export the first worksheet as `.\data\concrete\concrete.csv`. Use a comma
as the field separator and a period as the decimal separator. Keep all
1,030 data rows in their original order: eight input columns, then strength
in MPa. The original `Cement` header is optional.

```powershell
cargo run --release --example adaptive_benchmark -- concrete .\data\concrete\concrete.csv .\target\adaptive-concrete
```

### Wine Quality White: classification and early stopping

Use the white-wine file as downloaded. The benchmark reads its semicolon
delimiters and header; do not convert it to comma-separated CSV.

```powershell
New-Item -ItemType Directory -Force -Path .\data\wine | Out-Null
Invoke-WebRequest 'https://archive.ics.uci.edu/static/public/186/wine+quality.zip' `
  -OutFile .\data\wine.zip -UseBasicParsing
Expand-Archive .\data\wine.zip -DestinationPath .\data\wine -Force

cargo run --release --example adaptive_benchmark -- wine-white .\data\wine\winequality-white.csv .\target\adaptive-wine
```

### Read the results

The benchmark creates the output directory itself. For a rerun, choose a
new output path (for example, `.\target\adaptive-iris-2`). Open `summary.csv` in
that directory to compare held-out loss across the four methods. Open
`epochs.csv` to see learning-rate cuts and `plateau` stop decisions.

See [the protocol and recorded results](../docs/specs/adaptive-training.md#real-data-benchmark)
for split rules, update budgets and interpretation.

## How the runtime works

`vktensor` trains FP32 networks entirely on one Vulkan GPU. A run is:

1. **Device** — select a physical GPU through `ash` (Vulkan 1.3, a compute
   queue, timeline semaphores, synchronization2). See the [crate
   docs](../src/lib.rs) and [architecture](../docs/architecture.md).
2. **Dataset** — load tabular or IDX data into row-major tensors with fitted
   normalization and a repeatable seeded split ([src/dataset.rs](../src/dataset.rs)).
3. **Model and plan** — an `Mlp` or `RbfNet` compiled into a fixed-shape
   `TrainingPlan`; parameters, gradients and optimizer moments all stay on the
   GPU.
4. **Workflow** — `workflow::Config::fit` trains with per-epoch validation,
   early stopping and versioned checkpoints; `resume` restarts from a
   checkpoint; `Predictor` scores new rows without the original dataset.

M6 (kernel optimization) and M7 SYNC-07a (asynchronous overlap) are
implemented. M8 (API freeze and the v1.0 release) is not yet.

## Storing datasets

Download datasets into `data/` at the repository root. Both `data/` and
`target/` are git-ignored, so no large file is ever committed. Keep **inputs**
in `data/` and let **reports and checkpoints** go to `target/` through each
example's `--out`. A clean layout:

```text
data/
  iris/bezdekIris.data
  wine/winequality-red.csv
  wine/winequality-white.csv
  concrete/concrete.csv
  mnist/train-images-idx3-ubyte
  mnist/train-labels-idx1-ubyte
  mnist/t10k-images-idx3-ubyte
  mnist/t10k-labels-idx1-ubyte
  higgs/HIGGS.csv
```

## Downloading

Each loader enforces its exact format — magic numbers, byte sizes, delimiter,
row count — so a wrong or truncated download is rejected with an error instead
of being silently mis-parsed. Every URL below was verified reachable; the byte
sizes are what the servers returned.

### Iris — UCI 53

```powershell
New-Item -ItemType Directory -Force -Path .\data\iris | Out-Null
Invoke-WebRequest 'https://archive.ics.uci.edu/static/public/53/iris.zip' `
  -OutFile .\data\iris.zip -UseBasicParsing
Expand-Archive .\data\iris.zip -DestinationPath .\data\iris -Force
```

The zip (3,738 bytes) contains `bezdekIris.data` and `iris.data` (4,551 bytes
each) plus `iris.names`. Format: 150 comma-separated rows, no header — four
measurements in cm, then the species (`Iris-setosa`, `Iris-versicolor`,
`Iris-virginica`). The M3 example accepts either data file.

### Wine Quality — UCI 186

```powershell
New-Item -ItemType Directory -Force -Path .\data\wine | Out-Null
Invoke-WebRequest 'https://archive.ics.uci.edu/static/public/186/wine+quality.zip' `
  -OutFile .\data\wine.zip -UseBasicParsing
Expand-Archive .\data\wine.zip -DestinationPath .\data\wine -Force
```

The zip (91,353 bytes) contains `winequality-red.csv` (84,199 bytes, 1,599
rows) and `winequality-white.csv` (264,426 bytes, 4,898 rows). Format:
**semicolon-separated** with a header beginning `fixed acidity`; 11 features
plus `quality`. The M2 example skips that header automatically.

### Concrete Compressive Strength — UCI 165

```powershell
New-Item -ItemType Directory -Force -Path .\data\concrete | Out-Null
Invoke-WebRequest 'https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip' `
  -OutFile .\data\concrete.zip -UseBasicParsing
Expand-Archive .\data\concrete.zip -DestinationPath .\data\concrete -Force
```

UCI ships only `Concrete_Data.xls` (124,928 bytes), so **export the first
worksheet to comma-delimited CSV** and save it as `data/concrete/concrete.csv`:
1,030 rows in source order, then 8 features (cement, blast furnace slag, fly
ash, water, superplasticizer, coarse aggregate, fine aggregate — all kg/m³;
age in days) and strength in MPa, using a decimal point. A leading header
beginning `Cement` may be kept (the loaders skip it) or dropped.

### MNIST

The canonical page is <https://yann.lecun.com/exdb/mnist/>, but its direct file
downloads were unreachable during verification. The PyTorch mirror below served
the correct files: its decompressed `train-labels-idx1-ubyte` is exactly
60,008 bytes, matching the size the loader enforces.

```powershell
New-Item -ItemType Directory -Force -Path .\data\mnist | Out-Null
$base = 'https://ossci-datasets.s3.amazonaws.com/mnist'
foreach ($f in 'train-images-idx3-ubyte','train-labels-idx1-ubyte',
               't10k-images-idx3-ubyte','t10k-labels-idx1-ubyte') {
  Invoke-WebRequest "$base/$f.gz" -OutFile ".\data\mnist\$f.gz" -UseBasicParsing
}
```

Decompress each `.gz` to an **uncompressed** file with the base name (the
loader reads the uncompressed IDX files and checks magic and exact size):

```powershell
Add-Type -AssemblyName System.IO.Compression.FileSystem
foreach ($f in 'train-images-idx3-ubyte','train-labels-idx1-ubyte',
               't10k-images-idx3-ubyte','t10k-labels-idx1-ubyte') {
  $in = [System.IO.File]::OpenRead("$PWD\data\mnist\$f.gz")
  $gz = New-Object System.IO.Compression.GZipStream($in,
          [System.IO.Compression.CompressionMode]::Decompress)
  $out = [System.IO.File]::Create("$PWD\data\mnist\$f")
  $gz.CopyTo($out); $gz.Close(); $out.Close(); $in.Close()
}
```

The uncompressed sizes the loader requires:

| File | Bytes | Formula |
|---|---:|---|
| `train-images-idx3-ubyte` | 47,040,016 | `16 + 784 × 60,000` |
| `train-labels-idx1-ubyte` | 60,008 | `8 + 60,000` |
| `t10k-images-idx3-ubyte` | 7,840,016 | `16 + 784 × 10,000` |
| `t10k-labels-idx1-ubyte` | 10,008 | `8 + 10,000` |

Magic numbers are 2051 (images) and 2049 (labels). The 60,000 training images
are split 55,000 train / 5,000 validation (stratified, seeded); the 10,000 test
images are the held-out official test set.

### HIGGS — UCI 280

Large particle-collider classification set (Baldi, Sadowski, Whiteson 2014;
DOI [10.24432/C5V312](https://doi.org/10.24432/C5V312)). Dataset page:
<https://archive.ics.uci.edu/dataset/280/higgs>.

```powershell
New-Item -ItemType Directory -Force -Path .\data\higgs | Out-Null
Invoke-WebRequest 'https://archive.ics.uci.edu/static/public/280/higgs.zip' `
  -OutFile .\data\higgs.zip -UseBasicParsing
Expand-Archive .\data\higgs.zip -DestinationPath .\data\higgs -Force
```

This is the large download: `HIGGS.csv.gz` is about 2.6 GB and decompresses to
about 7.5 GB. Decompress it to `data/higgs/HIGGS.csv`. Format: **headerless**,
comma-separated, binary class in column 0 followed by 28 features (29 columns),
11,000,000 rows. The M4 `higgs` run uses the whole file (10M / 500K / 500K
split); do not split or truncate it.

## Verified datasets and results

Recorded on an **Intel Arc Pro B50**, Intel driver **101.9175**, Vulkan
**1.4.359** (`api_version` 4211047), with timeline semaphores and
synchronization2. "Verified" means the run completed and its report was
written; per the DATA-02 rule a missing or failed report is unverified, not a
pass. Full matrices, gates and checksums are in the cited specifications.

| Milestone | Dataset | Rows / split | Recorded result | Specification |
|---|---|---|---|---|
| M2 | Sine, Surface (synthetic) | generated | learning and MLP-vs-RBF comparison | [m2-training](../docs/specs/m2-training.md) |
| M2 | Concrete (UCI 165) | 1,030 × 8 → 1 | real-data learning check | [m2-training](../docs/specs/m2-training.md) |
| M2 | Wine red / white (UCI 186) | 1,599 / 4,898 × 11 → 1 | real-data learning check | [m2-training](../docs/specs/m2-training.md) |
| M3 | Iris (UCI 53) | 150 × 4 → 3 | AdamW test accuracy 91.67% (majority 33.33%) | [m3 spec](../docs/specs/m3-classification-and-checkpoints.md) |
| M3 | Concrete (UCI 165) | 1,030 × 8 → 1 | best test RMSE 5.665 MPa (baseline 17.018) | [m3 spec](../docs/specs/m3-classification-and-checkpoints.md) |
| M4 | MNIST | 55,000 / 5,000 / 10,000 | test accuracy: MLP 97.49%, Fixed RBF 89.68%, Trainable RBF 93.07% | [m4 spec](../docs/specs/m4-scalable-training.md) |
| M4 | HIGGS (UCI 280) | 11,000,000 (10M / 500K / 500K) | test accuracy 74.2344% vs 52.9014% majority | [m4 spec](../docs/specs/m4-scalable-training.md) |
| M5 | HIGGS prefix, 262,144 rows | resident slice | resident replay outperforms M4 streaming (MLP/MSE/SGD) | [m5 spec](../docs/specs/m5-gpu-resident-execution.md) |

## Running the examples

Use a **new or empty** output directory per experiment. Each process writes
`metadata.txt` (invocation, revision, device, source and split identities,
configuration) and report CSVs under `reports-0`, `reports-1`, … Keep them
together. Do not enable `--validation` during timed measurements.

### Without downloading anything

These generate their data in memory, so they verify the toolchain on any
Vulkan GPU:

```powershell
# M2 synthetic comparison (sine + surface, three models)
cargo run --release --example m2_benchmark -- --out .\target\m2-demo --synthetic --epochs 20 --seeds 1

# M3 smoke classification (45 rows, three classes)
cargo run --release --example m3 -- train --dataset smoke --epochs 10 --out .\target\m3-demo

# M4 smoke streaming (60 rows)
cargo run --release --example m4 -- train --dataset smoke --batch 8 --chunk 7 --shuffle --epochs 4 --no-test --out .\target\m4-demo

# M5 resident vertical slice (31,987-row generated fixture)
cargo run --release --example m5
```

The `m5` run prints a comparison table to stdout (no report directory):

```text
mode,updates,wall_s,updates_per_s,compute_batches,host_waits,host_wait_s
m4,1000,0.116823,8560.0,1000,1000,0.100865
m5,1000,0.039916,25052.4,32,1,0.039750
```

Resident `m5` batches many updates per submission and host wait, so it sustains
far higher throughput than streaming `m4` on the same rows.

### With a downloaded dataset

**M2 — real tabular data and a photo** (the `--concrete`, `--wine-red`,
`--wine-white` and `--photo` flags are each optional):

```powershell
cargo run --release --example m2_benchmark -- --out .\target\m2-real `
  --wine-red .\data\wine\winequality-red.csv `
  --wine-white .\data\wine\winequality-white.csv `
  --concrete .\data\concrete\concrete.csv
```

The `--photo` dataset is not a public download: it is a **locally supplied**
binary **P6** RGB PPM with max value exactly **255** and both dimensions ≥ 2
(payload = width × height × 3). Convert any RGB image to a P6 PPM and pass it
with `--photo FILE`.

**M3 — Iris and Concrete** (see [m3/README.md](m3/README.md) for the full
matrix and the `benchmark` subcommand):

```powershell
cargo run --release --example m3 -- train --dataset iris `
  --data .\data\iris\bezdekIris.data --epochs 10 --out .\target\m3-iris
cargo run --release --example m3 -- train --dataset concrete `
  --data .\data\concrete\concrete.csv --epochs 10 --out .\target\m3-concrete
```

**M4 — MNIST and HIGGS.** [m4/README.md](m4/README.md) is authoritative for the
freeze protocol and every flag. The dataset commands:

```powershell
# MNIST pilot: validates the IDX source and records identity, never scores test rows
cargo run --release --example m4 -- mnist-pilot --data .\data\mnist --out .\target\m4-pilot

# MNIST scored freeze: disabled until the CLASS-04-FROZEN-V1 line is added to the spec
cargo run --release --example m4 -- mnist-score --data .\data\mnist --out .\target\m4-scored

# HIGGS: checkpoint after epoch one, then resume through epoch three in a new process
cargo run --release --example m4 -- higgs --data .\data\higgs\HIGGS.csv --out .\target\m4-scale
cargo run --release --example m4 -- higgs-resume --data .\data\higgs\HIGGS.csv --out .\target\m4-scale
```

**M5 — resident slice on a HIGGS prefix** (first 262,144 training rows):

```powershell
cargo run --release --example m5 -- --data .\data\higgs\HIGGS.csv --rows 262144
```

Without `--data`, `m5` uses the 31,987-row generated fixture shown above.