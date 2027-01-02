# vktensor crate specification

The goal is high-throughput Vulkan neural-network execution in Rust with
GPU-local processing, minimal host-device transfers and few host waits.
The current contract is fixed-shape inference and training on one GPU. The
[M1 specification](m1-forward-inference.md) defines its acceptance fixtures,
tolerances, and steady-state measurement protocol.

[M2 training and comparative benchmarks](m2-training.md) defines GPU
backpropagation, real-data learning checks, and matched MLP vs Gaussian RBF
measurements. Its evidence section distinguishes observed results from acceptance targets.

[M3 classification, AdamW and resumable training](m3-classification-and-checkpoints.md)
defines multiclass cross-entropy, AdamW, the checkpoint contract and the
verified Iris and Concrete workflows.

[M4 scalable training and practical usability](m4-scalable-training.md)
defines the public training workflow, bounded streaming, MNIST
classification and full HIGGS processing. Release is deferred.

[M5 GPU-resident execution](m5-gpu-resident-execution.md) includes a verified
vertical slice with bounded replay and device-side scheduling, now covering every
model, loss and optimizer combination and reachable from the workflow. Compact
metrics and full acceptance remain open.

[M6 kernel optimization](m6-kernel-optimization.md) lowers per-update GPU compute
time from measured M5 bottlenecks: per-stage timestamps, a parallel loss/finiteness
reduction, and measured work-group / backward / forward changes.

[M7 asynchronous execution and transfer overlap](m7-async-overlap.md) bounds and
overlaps host-device transfers with compute and removes per-update host waits from the
workflow, preserving M4 streaming and M5 resident semantics.

[M8 real-world demonstration and v1.0 release](m8-real-world-demo.md) freezes the
public API, provides an end-to-end dataset example, and publishes a v1.0 release with
full evidence.

The [adaptive training plan](adaptive-training.md) defines the primary
workflow. It learns labeled error limits, adjusts the rate on validation
plateaus and resumes the same dataset from a durable epoch boundary.
Explicit extension with training-only CSV shards is implemented. The
[first matched real-data benchmark](adaptive-training.md#real-data-benchmark)
is recorded; GPU replay is deferred.

The [next development steps](roadmap.md) prioritize adaptive training over
the secondary tracks: compact metrics and production measurements, the C1 tiled GEMM, then
the first application vertical (deeper MLP/autoencoder or a small CNN), then the video
and 3D verticals. They also keep the extension menu (layer/model ops, tensor
representation, precision/kernels, scheduling, data I/O, training quality,
verification/CI), the application-fit verdicts and the explicit non-goals. Each step
becomes its own milestone specification before implementation.

The [example guide](../../examples/README.md) records how the runtime works
today, the datasets it has been verified on, and how to download, store and run
them.

## Current requirements

| ID | Contract | Verification |
|---|---|---|
| VK-01 | The Rust library must submit compute work using the Vulkan API through `ash`. Require Vulkan 1.3, a compute queue, synchronization2, and timeline semaphores. Default selection requires a physical GPU; software Vulkan is opt-in for debugging, never a silent fallback. | Review the [backend](../../src/device.rs) and [dependency manifest](../../Cargo.toml); run M1 on hardware with synchronization validation. |
| TENSOR-01 | Accept contiguous, row-major FP32 vectors and matrices with positive dimensions. Reject incompatible shapes, devices, uninitialized reads, and sizes outside supported limits rather than dispatching invalid work. | M1 transfer and validation fixtures; [host checks](../../src/model.rs) and [GPU integration tests](../../tests/vulkan_forward.rs). |
| MODEL-01 | For input `[B,D]`, the MLP computes `ReLU(X W1 + b1) W2 + b2`. The RBF computes one unnormalized Gaussian per center using its positive standard deviation, then applies a linear head. Both return raw `[B,O]` outputs. | M1 fixtures M, G, R, and E compare against independent FP64 calculations, including unequal widths and partial workgroups. |
| PLAN-01 | Compile each model for a fixed batch size. A plan has one scratch slot; pending reuse returns `Busy`. Waiting establishes completion, not readback. Dropping a submission handle does not cancel the work or invalidate its output. | [Isolated kernel and controlled completion tests](../../src/plan.rs); M1 lifetime fixture E. |
| MEM-01 | Store tensors, parameters, and plan scratch in Vulkan device-local memory. Host transfers are explicit. RBF may materialize `[B,M]` features but must not allocate `[B,M,D]` differences. Device-local does not imply dedicated VRAM on a unified-memory GPU. | Inspect [tensor allocation](../../src/tensor.rs), [plan construction](../../src/model.rs), and the [Gaussian kernel](../../shaders/gaussian.comp); run the steady-state check below. |
| RUN-01 | After warming both input bindings, 100 alternating forward passes per model must use 100 compute submissions, zero tensor transfer bytes, zero Vulkan memory allocations, zero pipeline creations, zero host waits between kernels, and zero device-wide idle calls in the measured region. | [M1 acceptance and reporting](m1-forward-inference.md#acceptance-and-reporting) and the [hardware test](../../tests/vulkan_forward.rs). |

## Limits of the current claims

Resident inference, fixed-shape training and bounded dataset streaming are
implemented; arbitrary graphs and dynamic shapes are not. M1 records a validated Intel Arc Pro
B50 run, not cross-vendor certification or a minimum throughput guarantee.
Before accepting a high-volume or performance milestone, specify the model
dimensions, batch count, peak memory budget, reference GPU and driver,
release build, warm-up, and minimum samples/second. Measure resident execution
separately from end-to-end execution including transfers.

## Keeping requirements and code in sync

1. Propose a changed guarantee here or in a linked milestone before coding.
   Give it a stable ID, an observable acceptance criterion, and explicit
   exclusions. Keep prospective design in the [architecture](../architecture.md).
2. In the same PR, reference the ID and update its test or measurement and
   the implementation. For a bug violating an unchanged guarantee, add a
   regression check; do not weaken the spec to match the bug.
3. Run the affected checks. For hardware claims, record the tested revision,
   device, driver, validation settings, and measured result. Report unavailable
   hardware as unverified, not passed. Keep observations separate from thresholds.
