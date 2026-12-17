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
    let mut state = initial(0);
    for bad_rate in [f32::NAN, f32::INFINITY, 0., -1.] {
        assert!(ResidentTraining::bind(&device, &state, &x, &y, 0..2, bad_rate).is_err());
    }
    for bad_partition in [0..0, 1..3] {
        assert!(ResidentTraining::bind(&device, &state, &x, &y, bad_partition, 0.01).is_err());
    }
    for (model, loss, optimizer) in [
        (TrainingModel::FixedRbf, Loss::Mse, Optimizer::Sgd),
        (TrainingModel::Mlp, Loss::CrossEntropy, Optimizer::Sgd),
        (
            TrainingModel::Mlp,
            Loss::Mse,
            Optimizer::AdamW(Default::default()),
        ),
    ] {
        state.model = model;
        state.loss = loss;
        state.optimizer = optimizer;
        assert!(matches!(
            ResidentTraining::bind(&device, &state, &x, &y, 0..2, 0.01),
            Err(Error::InvalidTraining(_))
        ));
    }
    let state = initial(0);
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
