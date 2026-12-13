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
    let mut p = parameters.to_vec();
    (0..p.len())
        .map(|i| {
            if model == TrainingModel::FixedRbf && i < 3 * h {
                return 0.;
            }
            let v = p[i];
            let delta = 1e-6;
            p[i] = v + delta;
            let high = reference(model, h, &p).0;
            p[i] = v - delta;
            let low = reference(model, h, &p).0;
            p[i] = v;
            (high - low) / (2. * delta)
        })
        .collect()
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
