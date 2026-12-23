use vktensor::{
    Batch, Device, DeviceOptions, Error, Loss, Optimizer, ResidentTraining, TrainingModel,
    TrainingPlan, TrainingState,
};

fn hardware() -> Device {
    Device::new(DeviceOptions {
        validation: std::env::var_os("VKTENSOR_VALIDATION").is_some(),
        ..DeviceOptions::default()
    })
    .unwrap()
}

fn initial(updates: u32) -> TrainingState {
    TrainingState {
        model: TrainingModel::Mlp,
        batch_size: 4,
        inputs: 3,
        hidden: 5,
        outputs: 2,
        loss: Loss::Mse,
        optimizer: Optimizer::Sgd,
        parameters: (0..32).map(|i| (i as f32 - 16.) * 0.003).collect(),
        first_moments: vec![],
        second_moments: vec![],
        updates,
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn resident_matches_single_step_across_blocks_and_partitions() {
    let device = hardware();
    for (partition, seed, windows) in [
        (2..13, 0, &[1, 31, 32, 33, 1_000][..]),
        (5..7, 65_534, &[33][..]),
    ] {
        let state = initial(seed);
        let x = device
            .upload(
                [16, 3],
                &(0..48).map(|i| (i % 7) as f32 * 0.1).collect::<Vec<_>>(),
            )
            .unwrap();
        let y = device
            .upload(
                [16, 2],
                &(0..32)
                    .map(|i| {
                        if partition.contains(&(i / 2)) {
                            (i % 5) as f32 * 0.05
                        } else {
                            f32::NAN
                        }
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let mut baseline = TrainingPlan::from_state(&device, &state).unwrap();
        let mut loss = device.empty([1]).unwrap();
        let mut resident =
            ResidentTraining::bind(&device, &state, &x, &y, partition.clone(), 0.01).unwrap();
        let mut next = seed;
        for &steps in windows {
            resident.prepare_steps(steps).unwrap();
            let before = device.counters();
            let ticket = resident.submit_steps(steps).unwrap();
            ticket.wait().unwrap();
            ticket.wait().unwrap();
            let after = device.counters();
            assert_eq!(
                after.compute_submissions - before.compute_submissions,
                u64::from(steps.div_ceil(32))
            );
            assert_eq!(after.host_waits - before.host_waits, 1);
            assert_eq!(after.completion_polls, before.completion_polls);
            assert_eq!(after.command_recordings, before.command_recordings);
            assert_eq!(after.descriptor_writes, before.descriptor_writes);
            assert_eq!(after.push_constant_bytes, before.push_constant_bytes);
            assert_eq!(
                after.device_memory_allocations,
                before.device_memory_allocations
            );
            assert_eq!(after.pipeline_creations, before.pipeline_creations);
            assert_eq!(after.device_idle_calls, before.device_idle_calls);
            assert_eq!(after.transfer_submissions, before.transfer_submissions);
            assert_eq!(after.uploaded_tensor_bytes, before.uploaded_tensor_bytes);
            assert_eq!(
                after.downloaded_tensor_bytes,
                before.downloaded_tensor_bytes
            );

            let end = next + steps;
            let info = resident.status().unwrap();
            assert_eq!(info.accepted_steps, end);
            assert_eq!(info.first_rejected_step, None);
            assert_eq!(
                device.counters().downloaded_tensor_bytes - after.downloaded_tensor_bytes,
                16
            );
            assert_eq!(resident.status().unwrap(), info);
            let batches = partition.len().div_ceil(state.batch_size);
            for step in next..end {
                let start = partition.start + (step as usize % batches) * state.batch_size;
                let valid = state.batch_size.min(partition.end - start);
                baseline
                    .step(
                        &x,
                        &y,
                        Batch {
                            start,
                            stride: 1,
                            valid,
                        },
                        0.01,
                        &mut loss,
                    )
                    .unwrap()
                    .wait()
                    .unwrap();
            }
            let expected = baseline.state().unwrap();
            let actual = resident.training_state().unwrap();
            assert_eq!(actual.updates, expected.updates);
            for (a, b) in actual.parameters.iter().zip(expected.parameters) {
                assert!(
                    (a - b).abs() <= 1e-6 + 1e-5 * b.abs(),
                    "{a} != {b}, step {end}"
                );
            }
            if steps == 32 {
                baseline = TrainingPlan::from_state(&device, &actual).unwrap();
                let resumed = baseline.state().unwrap();
                assert_eq!(resumed, actual);
                resident =
                    ResidentTraining::bind(&device, &resumed, &x, &y, partition.clone(), 0.01)
                        .unwrap();
            }
            next = end;
        }
    }
    assert_eq!(device.validation_errors(), 0);
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn resident_latches_rejection_and_prevents_snapshot() {
    let device = hardware();
    let state = initial(0);
    let x = device.upload([132, 3], &[0.1; 396]).unwrap();
    for first_failure in [1, 32, 33] {
        let mut values = [0.2; 264];
        values[(first_failure - 1) * 8] = f32::NAN;
        let y = device.upload([132, 2], &values).unwrap();
        let mut resident = ResidentTraining::bind(&device, &state, &x, &y, 0..132, 0.01).unwrap();
        resident.prepare_steps(33).unwrap();
        drop(resident.submit_steps(33).unwrap());
        let status = resident.status().unwrap();
        assert_eq!(status.accepted_steps, first_failure as u32 - 1);
        assert_eq!(status.first_rejected_step, Some(first_failure as u32));
        resident.submit_steps(33).unwrap().wait().unwrap();
        assert_eq!(resident.status().unwrap(), status);
        assert!(
            matches!(resident.training_state(), Err(Error::NonFiniteTraining { step }) if step == first_failure as u32)
        );
    }
    assert_eq!(device.validation_errors(), 0);
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn resident_rejects_invalid_setup_and_unprepared_or_oversized_windows() {
    let device = hardware();
    let x = device.upload([2, 3], &[0.; 6]).unwrap();
    let y = device.upload([2, 2], &[0.; 4]).unwrap();
    let state = initial(0);
    for bad_rate in [f32::NAN, f32::INFINITY, 0., -1.] {
        assert!(ResidentTraining::bind(&device, &state, &x, &y, 0..2, bad_rate).is_err());
    }
    for bad_partition in [0..0, 1..3] {
        assert!(ResidentTraining::bind(&device, &state, &x, &y, bad_partition, 0.01).is_err());
    }
    let other = hardware();
    assert!(matches!(
        ResidentTraining::bind(&other, &state, &x, &y, 0..2, 0.01),
        Err(Error::DeviceMismatch)
    ));
    let mut run = ResidentTraining::bind(&device, &state, &x, &y, 0..2, 0.01).unwrap();
    let before = device.counters();
    for steps in [0, 10_001] {
        assert!(run.prepare_steps(steps).is_err());
        assert!(run.submit_steps(steps).is_err());
    }
    assert!(run.submit_steps(33).is_err());
    let max = initial(u32::MAX);
    let mut exhausted = ResidentTraining::bind(&device, &max, &x, &y, 0..2, 0.01).unwrap();
    assert!(matches!(
        exhausted.submit_steps(32),
        Err(Error::ResourceLimit(_))
    ));
    assert_eq!(
        device.counters().compute_submissions,
        before.compute_submissions
    );

    run.prepare_steps(10_000).unwrap();
    device.peak_allocated_bytes(true);
    let peak = device.peak_allocated_bytes(false);
    run.submit_steps(10_000).unwrap().wait().unwrap();
    assert_eq!(device.peak_allocated_bytes(false), peak);
    assert_eq!(run.status().unwrap().accepted_steps, 10_000);
    assert_eq!(device.validation_errors(), 0);
}

/// Deterministic starting parameters for the D=2, H=3, O=2 fixture: 17 packed
/// values laid out as hidden weights/centers `[0..6]`, hidden bias/widths `[6..9]`,
/// head weights `[9..15]` and head bias `[15..17]`. Fixed RBF widths stay strictly
/// positive so the raw-width Gaussian is well conditioned.
fn model_parameters(model: TrainingModel) -> Vec<f32> {
    let mut p = vec![0f32; 17];
    for (i, slot) in p.iter_mut().enumerate().take(6) {
        *slot = (i as f32 - 2.5) * 0.1;
    }
    for j in 0..3 {
        p[6 + j] = if model == TrainingModel::FixedRbf {
            1.0 + j as f32 * 0.5
        } else {
            (j as f32 - 1.0) * 0.1
        };
    }
    for i in 0..6 {
        p[9 + i] = (i as f32 - 2.5) * 0.1;
    }
    p[15] = 0.1;
    p[16] = -0.1;
    p
}

/// Compare two f32 slices within `abs + rel * |expected|`, requiring finiteness.
fn assert_close(label: &str, actual: &[f32], expected: &[f32], abs: f64, rel: f64) {
    assert_eq!(actual.len(), expected.len(), "{label} length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let limit = abs + rel * f64::from(e.abs());
        assert!(
            a.is_finite() && (f64::from(a) - f64::from(e)).abs() <= limit,
            "{label}[{i}]: expected {e}, got {a}, limit {limit}"
        );
    }
}

/// The resident replay path must track the streaming path for every model, loss and
/// optimizer combination, not just the original MLP/MSE/SGD slice. Both paths start
/// from one identical [`TrainingState`]; the resident trainer replays whole prepared
/// windows while the streaming plan takes one dispatch per update. AdamW bias
/// correction is derived on-device for the replay path, so parameters and moments are
/// compared within floating-point tolerance rather than bit-for-bit.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn resident_matches_streaming_across_models_losses_and_optimizers() {
    let device = hardware();
    const D: usize = 2;
    const H: usize = 3;
    const O: usize = 2;
    const BATCH: usize = 3;
    const ROWS: usize = 3;
    let x = device
        .upload([ROWS, D], &[1., 2., -1., 0., 0., 0.])
        .unwrap();
    let regression = device
        .upload([ROWS, O], &[2., -0.5, 0.25, 0.5, -0.25, 0.75])
        .unwrap();
    let labels = [0u32, 1, 0];
    let classes = device.upload_class_targets(O, &labels).unwrap();
    // The resident binding takes a plain target tensor; CrossEntropy reads it as
    // packed class-index bits, exactly what `upload_class_targets` produces.
    let classification = device
        .upload(
            [ROWS],
            &labels
                .iter()
                .map(|&l| f32::from_bits(l))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let lr = 0.01f32;
    // Two windows advance the device step counter past the AdamW bias-correction
    // knee; a single full batch keeps the streaming schedule trivial to mirror.
    let windows = [7u32, 3];
    let steps = windows.iter().copied().sum();
    let batch = Batch {
        start: 0,
        stride: 1,
        valid: ROWS,
    };
    let mut loss = device.empty([1]).unwrap();
    for model in [
        TrainingModel::Mlp,
        TrainingModel::FixedRbf,
        TrainingModel::TrainableRbf,
    ] {
        let parameters = model_parameters(model);
        for loss_fn in [Loss::Mse, Loss::CrossEntropy] {
            for optimizer in [Optimizer::Sgd, Optimizer::AdamW(Default::default())] {
                let adamw = matches!(optimizer, Optimizer::AdamW(_));
                let trainable = {
                    let probe = TrainingPlan::with_options(
                        &device,
                        model,
                        BATCH,
                        D,
                        H,
                        O,
                        &parameters,
                        loss_fn,
                        optimizer,
                    )
                    .unwrap();
                    probe.trainable_count()
                };
                let (first_moments, second_moments) = if adamw {
                    (vec![0.; trainable], vec![0.; trainable])
                } else {
                    (Vec::new(), Vec::new())
                };
                let initial = TrainingState {
                    model,
                    batch_size: BATCH,
                    inputs: D,
                    hidden: H,
                    outputs: O,
                    loss: loss_fn,
                    optimizer,
                    parameters: parameters.clone(),
                    first_moments,
                    second_moments,
                    updates: 0,
                };
                // Streaming baseline: one dispatch per update over the same batch.
                let streamed = {
                    let mut plan = TrainingPlan::from_state(&device, &initial).unwrap();
                    for _ in 0..steps {
                        let ticket = if loss_fn == Loss::Mse {
                            plan.step(&x, &regression, batch, lr, &mut loss)
                        } else {
                            plan.step_classes(&x, &classes, batch, lr, &mut loss)
                        };
                        ticket.unwrap().wait().unwrap();
                    }
                    plan.state().unwrap()
                };
                // Resident replay: whole prepared windows.
                let mut resident = ResidentTraining::bind(
                    &device,
                    &initial,
                    &x,
                    if loss_fn == Loss::Mse {
                        &regression
                    } else {
                        &classification
                    },
                    0..ROWS,
                    lr,
                )
                .unwrap();
                for &window in &windows {
                    resident.prepare_steps(window).unwrap();
                    resident.submit_steps(window).unwrap().wait().unwrap();
                }
                let replayed = resident.training_state().unwrap();
                assert_eq!(streamed.updates, steps);
                assert_eq!(replayed.updates, steps);
                let (abs, rel) = if adamw { (1e-4, 1e-3) } else { (1e-6, 1e-5) };
                assert_close(
                    "parameters",
                    &streamed.parameters,
                    &replayed.parameters,
                    abs,
                    rel,
                );
                assert_close(
                    "first moments",
                    &streamed.first_moments,
                    &replayed.first_moments,
                    abs,
                    rel,
                );
                assert_close(
                    "second moments",
                    &streamed.second_moments,
                    &replayed.second_moments,
                    abs,
                    rel,
                );
            }
        }
    }
    assert_eq!(device.validation_errors(), 0);
}
