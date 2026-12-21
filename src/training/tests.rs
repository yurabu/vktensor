use super::*;
use crate::DeviceOptions;

const X: [f32; 6] = [1., 2., -1., 0., 0., 0.];
const T: [f32; 6] = [2., -0.5, 0.25, 0.5, -0.25, 0.75];
const MLP: [f32; 17] = [
    1., -1., 2., 1., 1., -1., 0.25, 0.25, 0.5, 2., 1., -1., 3., 1., -2., 0.5, -0.5,
];
const RBF: [f32; 12] = [0., 0., 3., 4., 1., 2., 2., 1., -1., 0.5, 0.5, -0.5];

fn hardware() -> Device {
    Device::new(DeviceOptions {
        validation: std::env::var_os("VKTENSOR_VALIDATION").is_some(),
        ..DeviceOptions::default()
    })
    .expect("an eligible Vulkan GPU")
}

fn reference(model: TrainingModel, h: usize, p: &[f64]) -> (f64, Vec<f64>) {
    let b = 2 * h;
    let head = 3 * h;
    let mut predictions = Vec::new();
    for row in X.as_chunks::<2>().0 {
        let features: Vec<_> = (0..h)
            .map(|j| {
                let x = f64::from(row[0]);
                let y = f64::from(row[1]);
                if model == TrainingModel::Mlp {
                    (p[b + j] + x * p[j] + y * p[h + j]).max(0.)
                } else {
                    let width = if model == TrainingModel::FixedRbf {
                        p[b + j]
                    } else {
                        p[b + j].exp().ln_1p() + 1e-4
                    };
                    let distance = (x - p[2 * j]).powi(2) + (y - p[2 * j + 1]).powi(2);
                    (-distance / (2. * width.powi(2))).exp()
                }
            })
            .collect();
        for col in 0..2 {
            predictions.push(
                p[head + 2 * h + col]
                    + features
                        .iter()
                        .enumerate()
                        .map(|(j, f)| f * p[head + 2 * j + col])
                        .sum::<f64>(),
            );
        }
    }
    let loss = predictions
        .iter()
        .zip(T)
        .map(|(y, t)| (y - f64::from(t)).powi(2))
        .sum::<f64>()
        / 6.;
    (loss, predictions)
}

fn gradient(model: TrainingModel, h: usize, parameters: &[f64]) -> Vec<f64> {
    difference_gradient(model, h, parameters, |p| reference(model, h, p).0)
}

fn difference_gradient(
    model: TrainingModel,
    h: usize,
    parameters: &[f64],
    loss: impl Fn(&[f64]) -> f64,
) -> Vec<f64> {
    let mut p = parameters.to_vec();
    (0..p.len())
        .map(|i| {
            if model == TrainingModel::FixedRbf && i < 3 * h {
                return 0.;
            }
            let v = p[i];
            let delta = 1e-6;
            p[i] = v + delta;
            let high = loss(&p);
            p[i] = v - delta;
            let low = loss(&p);
            p[i] = v;
            (high - low) / (2. * delta)
        })
        .collect()
}

#[test]
#[ignore = "requires a physical Vulkan GPU"]
fn m3_extreme_logits() {
    let device = hardware();
    assert!(matches!(
        device.upload_class_targets(3, &[3]),
        Err(Error::InvalidTraining(_))
    ));
    let targets = device.upload_class_targets(3, &[2, 1, 0, 2]).unwrap();
    let x = device.upload([4, 1], &[1., 0., 0., f32::NAN]).unwrap();
    let mut loss = device.empty([1]).unwrap();
    for offset in [0., 10_000.] {
        let p = [1., 0., 1000., 0., -1000., offset, offset, offset];
        let mut plan = TrainingPlan::with_options(
            &device,
            TrainingModel::Mlp,
            4,
            1,
            1,
            3,
            &p,
            Loss::CrossEntropy,
            Optimizer::Sgd,
        )
        .unwrap();
        plan.step_classes(
            &x,
            &targets,
            Batch {
                start: 0,
                stride: 1,
                valid: 3,
            },
            0.001,
            &mut loss,
        )
        .unwrap()
        .wait()
        .unwrap();
        near(
            "extreme loss",
            &loss.download().unwrap(),
            &[(2000. + 2. * 3f64.ln()) / 3.],
            1e-5,
            1e-4,
        );
        let base = 2 * p.len() + 2 + 4 + 12 + 4;
        near(
            "logit gradients",
            &plan.arena.download_range(base..base + 9).unwrap(),
            &[
                1. / 3.,
                0.,
                -1. / 3.,
                1. / 9.,
                -2. / 9.,
                1. / 9.,
                -2. / 9.,
                1. / 9.,
                1. / 9.,
            ],
            1e-5,
            1e-4,
        );
    }
    assert_eq!(device.validation_errors(), 0);
}

#[test]
#[ignore = "requires a physical Vulkan GPU"]
fn m3_adamw_reference_and_residency() {
    let device = hardware();
    let x = device.upload([3, 2], &X).unwrap();
    let targets = device.upload([3, 2], &T).unwrap();
    let labels = [0, 1, 0];
    let classes = device.upload_class_targets(2, &labels).unwrap();
    let mut loss_out = device.empty([1]).unwrap();
    let batch = Batch {
        start: 0,
        stride: 1,
        valid: 3,
    };
    let a = AdamW::default();
    let lr = 0.001_f32;
    for (model, h, initial) in [
        (TrainingModel::Mlp, 3, MLP.as_slice()),
        (TrainingModel::FixedRbf, 2, RBF.as_slice()),
        (TrainingModel::TrainableRbf, 2, RBF.as_slice()),
    ] {
        for loss in [Loss::Mse, Loss::CrossEntropy] {
            let mut plan = TrainingPlan::with_options(
                &device,
                model,
                4,
                2,
                h,
                2,
                initial,
                loss,
                Optimizer::AdamW(a),
            )
            .unwrap();
            let update = |plan: &mut TrainingPlan, out: &mut Tensor| {
                match loss {
                    Loss::Mse => plan.step(&x, &targets, batch, lr, out),
                    Loss::CrossEntropy => plan.step_classes(&x, &classes, batch, lr, out),
                }
                .unwrap()
                .wait()
                .unwrap();
            };
            let cost = |p: &[f64]| {
                let (mse, logits) = reference(model, h, p);
                if loss == Loss::Mse {
                    return mse;
                }
                logits
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(labels)
                    .map(|(z, label)| {
                        let max = z[0].max(z[1]);
                        ((z[0] - max).exp() + (z[1] - max).exp()).ln() - (z[label as usize] - max)
                    })
                    .sum::<f64>()
                    / 3.
            };
            let mut p: Vec<_> = initial.iter().copied().map(f64::from).collect();
            let first = if model == TrainingModel::FixedRbf {
                3 * h
            } else {
                0
            };
            let mut m = vec![0.; p.len() - first];
            let mut v = m.clone();
            let b1 = f64::from(a.beta1);
            let b2 = f64::from(a.beta2);
            for step in 1..=102 {
                let expected_loss = cost(&p);
                let g = difference_gradient(model, h, &p, cost);
                for i in first..p.len() {
                    let k = i - first;
                    m[k] = b1 * m[k] + (1. - b1) * g[i];
                    v[k] = b2 * v[k] + (1. - b2) * g[i].powi(2);
                    let decay =
                        (model == TrainingModel::Mlp && i < 2 * h) || (3 * h..5 * h).contains(&i);
                    if decay {
                        p[i] *= 1. - f64::from(lr) * f64::from(a.decay);
                    }
                    p[i] -= f64::from(lr) * (m[k] / (1. - b1.powi(step)))
                        / ((v[k] / (1. - b2.powi(step))).sqrt() + f64::from(a.epsilon));
                }
                if step <= 2 {
                    update(&mut plan, &mut loss_out);
                    near(
                        "pre-update loss",
                        &loss_out.download().unwrap(),
                        &[expected_loss],
                        1e-5,
                        1e-4,
                    );
                    near(
                        "gradient",
                        &plan.arena.download_range(p.len()..2 * p.len()).unwrap(),
                        &g,
                        1e-5,
                        1e-4,
                    );
                    let state = plan.state().unwrap();
                    near("parameter", &state.parameters, &p, 1e-5, 1e-4);
                    near("first moment", &state.first_moments, &m, 1e-5, 1e-4);
                    near("second moment", &state.second_moments, &v, 1e-5, 1e-4);
                }
            }
            let saved = plan.state().unwrap();
            plan = TrainingPlan::from_state(&device, &saved).unwrap();
            assert_eq!(plan.state().unwrap(), saved);
            let before = device.counters();
            for _ in 0..100 {
                update(&mut plan, &mut loss_out);
            }
            let after = device.counters();
            assert_eq!(after.compute_submissions - before.compute_submissions, 100);
            assert_eq!(after.uploaded_tensor_bytes, before.uploaded_tensor_bytes);
            assert_eq!(
                after.downloaded_tensor_bytes,
                before.downloaded_tensor_bytes
            );
            assert_eq!(
                after.device_memory_allocations,
                before.device_memory_allocations
            );
            assert_eq!(after.pipeline_creations, before.pipeline_creations);
            assert_eq!(
                after.host_waits_between_kernels,
                before.host_waits_between_kernels
            );
            assert_eq!(after.device_idle_calls, before.device_idle_calls);
            let state = plan.state().unwrap();
            assert_eq!(state.updates, 102);
            near("parameters after 102", &state.parameters, &p, 1e-4, 1e-3);
            near(
                "first moment after 102",
                &state.first_moments,
                &m,
                1e-4,
                1e-3,
            );
            near(
                "second moment after 102",
                &state.second_moments,
                &v,
                1e-4,
                1e-3,
            );
            assert!(
                state.parameters[..first]
                    .iter()
                    .zip(initial)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
    assert_eq!(device.validation_errors(), 0);
}

#[test]
#[ignore = "requires a physical Vulkan GPU"]
fn m3_adamw_decay_and_rejected_update() {
    let device = hardware();
    let x = device.upload([1, 1], &[0.]).unwrap();
    let zero = device.upload([1, 1], &[0.]).unwrap();
    let positive = device.upload([1, 1], &[1.]).unwrap();
    let negative = device.upload([1, 1], &[-1.]).unwrap();
    let invalid = device.upload([1, 1], &[f32::NAN]).unwrap();
    let a = AdamW {
        decay: 0.5,
        ..AdamW::default()
    };
    let mut plan = TrainingPlan::with_options(
        &device,
        TrainingModel::Mlp,
        1,
        1,
        1,
        1,
        &[2., -1., 4., 0.],
        Loss::Mse,
        Optimizer::AdamW(a),
    )
    .unwrap();
    let batch = Batch {
        start: 0,
        stride: 1,
        valid: 1,
    };
    let mut loss = device.empty([1]).unwrap();
    for targets in [&zero, &positive, &negative] {
        plan.step(&x, targets, batch, 0.25, &mut loss)
            .unwrap()
            .wait()
            .unwrap();
    }
    let saved = plan.state().unwrap();
    assert_eq!(
        saved.parameters[..3],
        [2. * 0.875_f32.powi(3), -1., 4. * 0.875_f32.powi(3)]
    );
    assert!(saved.first_moments[3] > 0.);
    for targets in [&invalid, &positive] {
        plan.step(&x, targets, batch, 0.25, &mut loss)
            .unwrap()
            .wait()
            .unwrap();
    }
    assert!(matches!(
        plan.state(),
        Err(Error::NonFiniteTraining { step: 4 })
    ));
    assert_eq!(plan.arena.download_range(0..4).unwrap(), saved.parameters);
    let start = plan.moments_start;
    assert_eq!(
        plan.arena.download_range(start..start + 8).unwrap(),
        [saved.first_moments, saved.second_moments].concat()
    );

    let large = device.upload([1, 1], &[1e23]).unwrap();
    let mut plan = TrainingPlan::with_options(
        &device,
        TrainingModel::Mlp,
        1,
        1,
        1,
        1,
        &[1., 0., 0., 0.],
        Loss::Mse,
        Optimizer::AdamW(a),
    )
    .unwrap();
    plan.step(&large, &positive, batch, 0.001, &mut loss)
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(loss.download().unwrap(), [1.]);
    assert!(matches!(
        plan.state(),
        Err(Error::NonFiniteTraining { step: 1 })
    ));
    assert_eq!(plan.arena.download_range(0..4).unwrap(), [1., 0., 0., 0.]);
    let start = plan.moments_start;
    assert_eq!(
        plan.arena.download_range(start..start + 8).unwrap(),
        [0.; 8]
    );
    assert_eq!(device.validation_errors(), 0);
}

#[test]
#[ignore = "requires a physical Vulkan GPU"]
fn m3_checkpoint_process_restart() {
    use crate::checkpoint::{self, Best, Checkpoint, SHUFFLE_VERSION, Target};
    use std::{env, fs, path::PathBuf, process::Command, time::SystemTime};

    let device = hardware();
    let x = device
        .upload([5, 2], &[1., 2., -1., 0., 0., 0., 0.1, 0.2, 0.8, -0.5])
        .unwrap();
    let t = device
        .upload(
            [5, 2],
            &[2., -0.5, 0.25, 0.5, -0.25, 0.75, 0.5, 1., 0., 0.7],
        )
        .unwrap();
    let labels = device.upload_class_targets(2, &[0, 1, 0, 1, 1]).unwrap();
    let run = |plan: &mut TrainingPlan, task: Loss, epochs: std::ops::Range<u64>| {
        let mut out = device.empty([1]).unwrap();
        for epoch in epochs {
            for (offset, valid) in [(0, 3), (3, 2)] {
                let batch = Batch {
                    start: ((2 * (epoch + offset)) % 5) as usize,
                    stride: 2,
                    valid,
                };
                match task {
                    Loss::Mse => plan.step(&x, &t, batch, 0.001, &mut out),
                    Loss::CrossEntropy => plan.step_classes(&x, &labels, batch, 0.001, &mut out),
                }
                .unwrap()
                .wait()
                .unwrap();
            }
        }
    };
    const RESTART: &str = "VKTENSOR_TEST_CHECKPOINT_RESTART";
    if let Some(directory) = env::var_os(RESTART) {
        let directory = PathBuf::from(directory);
        for entry in fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|ext| ext != "before") {
                continue;
            }
            let mut checkpoint = checkpoint::load(&path).unwrap();
            let mut restored = TrainingPlan::from_state(&device, &checkpoint.state).unwrap();
            assert_state_bits(&restored.state().unwrap(), &checkpoint.state);
            assert_eq!(checkpoint.next_epoch, 5);
            run(
                &mut restored,
                checkpoint.state.loss,
                checkpoint.next_epoch..11,
            );
            checkpoint.state = restored.state().unwrap();
            checkpoint.next_epoch = 11;
            checkpoint::save(path.with_extension("after"), &checkpoint).unwrap();
        }
        assert_eq!(device.validation_errors(), 0);
        return;
    }

    let directory = env::temp_dir().join(format!(
        "vktensor-m3-restart-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&directory).unwrap();
    let mut expectations = Vec::new();
    for (model, hidden, params) in [
        (TrainingModel::Mlp, 3, MLP.as_slice()),
        (TrainingModel::FixedRbf, 2, RBF.as_slice()),
        (TrainingModel::TrainableRbf, 2, RBF.as_slice()),
    ] {
        for optimizer in [Optimizer::Sgd, Optimizer::AdamW(AdamW::default())] {
            for task in [Loss::Mse, Loss::CrossEntropy] {
                let mut plan = TrainingPlan::with_options(
                    &device, model, 3, 2, hidden, 2, params, task, optimizer,
                )
                .unwrap();
                run(&mut plan, task, 1..5);
                let path = directory.join(format!("{}.before", expectations.len()));
                let target = match task {
                    Loss::Mse => Target::Regression {
                        means: vec![0.; 2],
                        scales: vec![1.; 2],
                    },
                    Loss::CrossEntropy => Target::Classification {
                        classes: vec!["a".into(), "b".into()],
                    },
                };
                checkpoint::save(
                    &path,
                    &Checkpoint {
                        state: plan.state().unwrap(),
                        features: vec!["x".into(), "y".into()],
                        input_means: vec![0.; 2],
                        input_scales: vec![1.; 2],
                        target,
                        seed: 1,
                        next_epoch: 5,
                        dataset_checksum: 1,
                        split_id: 2,
                        shuffle_version: SHUFFLE_VERSION,
                        learning_rate: 0.001,
                        best: Best {
                            score: 1.,
                            epoch: 0,
                        },
                    },
                )
                .unwrap();
                run(&mut plan, task, 5..11);
                let mut out = device.empty([3, 2]).unwrap();
                plan.predict(&x, 0, 3, &mut out).unwrap().wait().unwrap();
                expectations.push((path, plan.state().unwrap(), out.download().unwrap()));
            }
        }
    }
    let child = Command::new(env::current_exe().unwrap())
        .env(RESTART, &directory)
        .args([
            "--exact",
            "training::tests::m3_checkpoint_process_restart",
            "--include-ignored",
        ])
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "restart process failed: {}{}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );
    for (path, expected, prediction) in expectations {
        let actual = checkpoint::load(path.with_extension("after")).unwrap();
        assert_eq!(actual.next_epoch, 11);
        assert_eq!(actual.state.updates, 20);
        if actual.state.loss == Loss::CrossEntropy {
            assert!(
                matches!(actual.target, Target::Classification { classes } if classes == ["a", "b"])
            );
        }
        assert_state_bits(&actual.state, &expected);
        let plan = TrainingPlan::from_state(&device, &actual.state).unwrap();
        let mut output = device.empty([3, 2]).unwrap();
        plan.predict(&x, 0, 3, &mut output).unwrap().wait().unwrap();
        assert_eq!(output.download().unwrap(), prediction);
        fs::remove_file(path.with_extension("after")).unwrap();
        fs::remove_file(path).unwrap();
    }
    fs::remove_dir(directory).unwrap();
    assert_eq!(device.validation_errors(), 0);
}

fn assert_state_bits(actual: &TrainingState, expected: &TrainingState) {
    assert_eq!(actual, expected);
    for (a, b) in [
        (&actual.parameters, &expected.parameters),
        (&actual.first_moments, &expected.first_moments),
        (&actual.second_moments, &expected.second_moments),
    ] {
        assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

fn near(label: &str, values: &[f32], reference: &[f64], abs: f64, rel: f64) {
    assert_eq!(values.len(), reference.len(), "{label}");
    for (i, (&x, &y)) in values.iter().zip(reference).enumerate() {
        let tolerance = abs + rel * y.abs();
        assert!(
            x.is_finite() && (f64::from(x) - y).abs() <= tolerance,
            "{label}[{i}]: expected {y}, got {x}, tolerance {tolerance}"
        );
    }
}

#[test]
#[ignore = "requires a physical Vulkan GPU"]
fn training_gradients_residency_and_masking() {
    let device = hardware();
    let x = device.upload([3, 2], &X).unwrap();
    let t = device.upload([3, 2], &T).unwrap();
    let padded_x = device
        .upload([4, 2], &[1., 2., -1., 0., 0., 0., f32::NAN, f32::NAN])
        .unwrap();
    let padded_t = device
        .upload(
            [4, 2],
            &[2., -0.5, 0.25, 0.5, -0.25, 0.75, f32::NAN, f32::NAN],
        )
        .unwrap();
    let mut loss = device.empty([1]).unwrap();
    let mut out = device.empty([3, 2]).unwrap();
    let batch = Batch {
        start: 0,
        stride: 1,
        valid: 3,
    };
    for (kind, h, initial) in [
        (TrainingModel::Mlp, 3, MLP.as_slice()),
        (TrainingModel::FixedRbf, 2, RBF.as_slice()),
        (TrainingModel::TrainableRbf, 2, RBF.as_slice()),
    ] {
        let label = format!("{} {kind:?}", device.info().name);
        let mut plan = TrainingPlan::new(&device, kind, 3, 2, h, 2, initial).unwrap();
        let mut masked = TrainingPlan::new(&device, kind, 4, 2, h, 2, initial).unwrap();
        let mut p: Vec<_> = initial.iter().copied().map(f64::from).collect();
        let g = gradient(kind, h, &p);
        let (expected, _) = reference(kind, h, &p);
        plan.step(&x, &t, batch, 0.01, &mut loss)
            .unwrap()
            .wait()
            .unwrap();
        near(&label, &loss.download().unwrap(), &[expected], 1e-5, 1e-4);
        near(
            &label,
            &plan.arena.download_range(p.len()..2 * p.len()).unwrap(),
            &g,
            1e-5,
            1e-4,
        );
        for (v, g) in p.iter_mut().zip(g) {
            *v -= f64::from(0.01f32) * g;
        }
        let actual = plan.parameters().unwrap();
        near(&label, &actual, &p, 1e-5, 1e-4);
        masked
            .step(&padded_x, &padded_t, batch, 0.01, &mut loss)
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(actual, masked.parameters().unwrap(), "{label}: masked rows");
        let before = device.counters();
        for _ in 0..100 {
            plan.step(&x, &t, batch, 0.001, &mut loss)
                .unwrap()
                .wait()
                .unwrap();
        }
        let after = device.counters();
        assert_eq!(after.compute_submissions - before.compute_submissions, 100);
        assert_eq!(after.uploaded_tensor_bytes, before.uploaded_tensor_bytes);
        assert_eq!(
            after.downloaded_tensor_bytes,
            before.downloaded_tensor_bytes
        );
        assert_eq!(
            after.device_memory_allocations,
            before.device_memory_allocations
        );
        assert_eq!(after.pipeline_creations, before.pipeline_creations);
        assert_eq!(
            after.host_waits_between_kernels,
            before.host_waits_between_kernels
        );
        assert_eq!(after.device_idle_calls, before.device_idle_calls);
        for _ in 0..100 {
            let g = gradient(kind, h, &p);
            for (v, g) in p.iter_mut().zip(g) {
                *v -= f64::from(0.001f32) * g;
            }
        }
        let actual = plan.parameters().unwrap();
        near(&label, &actual, &p, 1e-4, 1e-3);
        if kind == TrainingModel::FixedRbf {
            assert!(
                actual[..6]
                    .iter()
                    .zip(initial)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        drop(plan.predict(&x, 0, 3, &mut out).unwrap());
        drop(plan);
        near(
            &label,
            &out.download().unwrap(),
            &reference(kind, h, &p).1,
            1e-4,
            1e-3,
        );
    }
    assert_eq!(device.validation_errors(), 0);
}

#[test]
#[ignore = "requires a physical Vulkan GPU"]
fn training_relu_zero_rejected_steps_and_xor() {
    let device = hardware();
    let x = device.upload([1, 1], &[1.]).unwrap();
    let t = device.upload([1, 1], &[1.]).unwrap();
    let invalid = device.upload([1, 1], &[f32::NAN]).unwrap();
    let batch = Batch {
        start: 0,
        stride: 1,
        valid: 1,
    };
    let mut loss = device.empty([1]).unwrap();
    let mut plan =
        TrainingPlan::new(&device, TrainingModel::Mlp, 1, 1, 1, 1, &[1., -1., 2., 0.]).unwrap();
    assert!(matches!(
        plan.step(&x, &t, batch, f32::NAN, &mut loss),
        Err(Error::InvalidTraining(_))
    ));
    drop(plan.step(&x, &t, batch, 0.5, &mut loss).unwrap());
    assert_eq!(plan.parameters().unwrap(), [1., -1., 2., 1.]);
    plan.step(&x, &invalid, batch, 0.5, &mut loss)
        .unwrap()
        .wait()
        .unwrap();
    plan.step(&x, &t, batch, 0.5, &mut loss)
        .unwrap()
        .wait()
        .unwrap();
    assert!(matches!(
        plan.check_finite(),
        Err(Error::NonFiniteTraining { step: 2 })
    ));
    let mut out = device.empty([1, 1]).unwrap();
    plan.predict(&x, 0, 1, &mut out).unwrap();
    assert_eq!(out.download().unwrap(), [1.]);

    let x = device
        .upload([4, 2], &[0., 0., 0., 1., 1., 0., 1., 1.])
        .unwrap();
    let t = device.upload([4, 1], &[0., 1., 1., 0.]).unwrap();
    let initial = [0.8, -0.5, 0.4, 0.9, 0.6, -0.7, -0.1, 0.3, 0.8, -0.2, 0.1];
    let mut plan = TrainingPlan::new(&device, TrainingModel::Mlp, 4, 2, 3, 1, &{
        let mut p = initial.to_vec();
        p.push(0.);
        p.push(0.);
        p
    })
    .unwrap();
    let batch = Batch {
        start: 1,
        stride: 3,
        valid: 4,
    };
    let mut out = device.empty([4, 1]).unwrap();
    for _ in 0..1000 {
        plan.step(&x, &t, batch, 0.05, &mut loss)
            .unwrap()
            .wait()
            .unwrap();
    }
    assert_ne!(plan.parameters().unwrap()[..6], initial[..6]);
    plan.predict(&x, 0, 4, &mut out).unwrap();
    assert_eq!(
        out.download()
            .unwrap()
            .iter()
            .map(|x| *x >= 0.5)
            .collect::<Vec<_>>(),
        [false, true, true, false]
    );
    assert_eq!(device.validation_errors(), 0);
}

/// OBS-06: report the per-stage GPU durations for one training submission.
///
/// This is the measurement vehicle that selects the KERN work: it enables the
/// two-query-per-stage timestamp pool, submits one step, and prints the per-stage
/// breakdown so a bottleneck (op-5 loss/finiteness, op-4 backward, ...) is
/// identified before optimizing. The sum of the stages should be within the
/// device timestamp granularity of the whole-plan time for the same submission.
#[test]
#[ignore = "requires a physical Vulkan GPU"]
fn m6_per_stage_breakdown() {
    let device = hardware();
    let x = device.upload([3, 2], &X).unwrap();
    let t = device.upload([3, 2], &T).unwrap();
    let batch = Batch {
        start: 0,
        stride: 1,
        valid: 3,
    };
    let mut loss = device.empty([1]).unwrap();
    let mut plan = TrainingPlan::new(&device, TrainingModel::Mlp, 3, 2, 3, 2, &MLP).unwrap();
    plan.enable_timing().unwrap();
    let work = plan.step(&x, &t, batch, 0.01, &mut loss).unwrap();
    work.wait().unwrap();
    let stages = plan
        .elapsed()
        .unwrap()
        .expect("timestamp pool is available");
    // MLP/MSE/SGD, non-resident: ops 0,1,2,3,4,5,6 (no op-7/8/9).
    assert_eq!(stages.len(), 7, "one duration per training stage");
    let names = [
        "gather",
        "forward",
        "output",
        "hidden gradient",
        "backward",
        "loss/finiteness",
        "update",
    ];
    let total = stages.iter().sum::<f64>();
    for (name, stage) in names.iter().zip(stages.iter()) {
        eprintln!("  {name:<20} {:>10.3} ms", stage * 1e3);
    }
    eprintln!("  {0:<20} {1:>10.3} ms", "total", total * 1e3);
    assert!(stages.iter().all(|s| *s >= 0.0));
    assert_eq!(device.validation_errors(), 0);
}
