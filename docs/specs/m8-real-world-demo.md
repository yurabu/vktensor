# M8: Real-world demonstration and v1.0 release

**Status:** Draft — corrected during development. The next milestone to implement.
[M6](m6-kernel-optimization.md) (OBS-06, KERN-06d) and
[M7 SYNC-07a](m7-async-overlap.md#sync-07a-asynchronous-transfer-slots) are implemented
and verified on the Intel Arc Pro B50 reference GPU; M7 07b is deferred by a written
decision, and 07c/07d are not required for M8. M8 itself is not yet implemented.

**Version decision:** M8 is the synchronization point for the M1-M7 surface: it freezes
the public API, lands the end-to-end demonstration, and records the release evidence.
The `1.0.0` version bump, tag and crate publication are deferred by decision and are not
part of this milestone.

## Outcome

A public, reproducible v1.0: an end-to-end real-data example (train, validate, early-stop,
checkpoint, resume, evaluate) that runs on a common dataset, a stable and documented public
API, and a release with full evidence. The example is thin (it calls the public library and
prints a small report); it is not a new benchmark.

## Scope and boundaries

Freeze the public API surface used by the example and by M1-M7. Keep FP32, the supported
models/losses/optimizers, the checkpoint format (version 1, with any new fields versioned),
and the M4/M5 semantics. Do not add new model kinds, mixed precision, multi-GPU or
language bindings in M8.

## Work items

### DEMO-08: End-to-end example

Provide a runnable example on a common, downloadable dataset (MNIST is the natural choice,
matching the [M4 CLASS-04](m4-scalable-training.md#class-04-mnist-classification) frozen
split) that exercises: dataset load, model build, training with early stopping, best/last
checkpoint save, resume in a new process, and test evaluation. It prints a small report
(dataset fingerprint, split id, per-epoch validation, selected epoch, test accuracy or
RMSE, and timing). The example uses only public APIs.

**Verification:** the example runs to completion on the reference GPU and the reported
numbers match the frozen M4 gates; resuming in a new process reproduces the selected
checkpoint and score.

### STAB-08a: API stability

Freeze and document the public API: what is stable, what is `#[doc(hidden)]` / internal,
and the error contract ([`Error`](../../src/lib.rs) variants and when each is returned).
Add a semver policy note. Any breaking change before v1.0 is allowed; after v1.0 it is not.

### STAB-08b: Error and failure paths

Confirm every public operation returns a documented error (not a panic) for: wrong device,
shape mismatch, non-finite training, resource limits, busy/pending reuse, unsupported
Vulkan, and missing/corrupt checkpoint. Add regression checks for the gaps found.

### STAB-08c: Cross-vendor smoke (optional)

Where an AMD or NVIDIA device is available, run the M1-M5 correctness suites and record
the verified device/driver. A single-vendor result does not establish cross-vendor support;
mark untested vendors **unverified**, not supported.

### API-08: Documentation

Write the public API docs (crate-level overview, the workflow, the resident path, the
checkpoint format, and a quick-start). Update [docs/architecture.md](../architecture.md)
so the M1-M8 evolution and the current public surface are accurate.

### RELEASE-08: Release evidence (version assignment deferred)

- The `1.0.0` version bump, tag and crates.io publication are deferred by decision; this
  item collects the evidence a later release needs.
- Publish exact commands, revision, hardware, build flags, dataset checksums, split ids,
  per-run metrics and report checksums; keep large data and generated checkpoints out of
  source control.
- Pass formatting, strict Clippy, the CPU tests, and the M1-M8 GPU correctness suites with
  Khronos synchronization validation. Mark missing inputs or hardware **unverified**.
- Add the missing crate metadata to `Cargo.toml` (`description`, `license`, `repository`,
  `documentation`, `keywords`, `categories`) so a future `cargo publish` needs no code
  changes.

## Measurement and acceptance

The release gate is the union of: DEMO-08 end-to-end success, STAB-08a/b error-path checks,
API-08 docs, and the full M1-M8 regression and performance evidence with published reports.
A single-device result is reported as single-device; cross-vendor support requires
STAB-08c evidence.

## Delivery order

1. **STAB-08a/b:** freeze the API and close the error-path gaps.
2. **DEMO-08:** the end-to-end example.
3. **API-08:** documentation.
4. **RELEASE-08:** the release evidence (version bump, tag and publish are deferred).

## Next development steps after M8

M8 stabilizes the existing workflow. Document STATE-05 parity and opt-in
FLOW-05 replay before STAB-08a. Keep fixed-rate training and strict
same-dataset resume in DEMO-08.

The separate [DEMO-09 plan](adaptive-training.md) adds a labeled error
report, a restart after a rate cut and a child run with new training rows.
Show that ordinary resume rejects the changed dataset and the original
predictor still works. This is not an M8 release gate.

The post-v1.0 work is ordered in the [next development steps](roadmap.md): develop
F9 alongside compact metrics and production-shape OBS-06, then the C1 tiled
GEMM (foundational), then the first application vertical (deeper MLP/autoencoder or a
small CNN), then the video and 3D verticals. Those steps are not M8 scope: each becomes
its own milestone specification with its own acceptance criterion before
implementation.

## Verification status

Not implemented. Requires M6/M7 completion and a reference GPU for the end-to-end run; all
results are **unverified** until run on hardware.