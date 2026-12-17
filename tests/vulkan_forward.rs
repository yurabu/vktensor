use std::time::Instant;
use vktensor::{
    Counters, Device, DeviceOptions, Error, GaussianRbf, Linear, Mlp, Plan, RbfNet, Tensor,
};

fn linear(device: &Device, shape: [usize; 2], weights: &[f32], bias: &[f32]) -> Linear {
    Linear::new(
        device.upload(shape, weights).unwrap(),
        device.upload([bias.len()], bias).unwrap(),
    )
    .unwrap()
}

fn affine(x: &[f64], w: &[f32], bias: &[f32], inner: usize) -> Vec<f64> {
    x.chunks_exact(inner)
        .flat_map(|row| {
            bias.iter().enumerate().map(move |(j, &b)| {
                f64::from(b)
                    + row
                        .iter()
                        .enumerate()
                        .map(|(k, &v)| v * f64::from(w[k * bias.len() + j]))
                        .sum::<f64>()
            })
        })
        .collect()
}

fn gaussian(x: &[f32], centers: &[f32], widths: &[f32], inner: usize) -> Vec<f64> {
    x.chunks_exact(inner)
        .flat_map(|row| {
            centers
                .chunks_exact(inner)
                .zip(widths)
                .map(move |(center, &sigma)| {
                    let distance: f64 = row
                        .iter()
                        .zip(center)
                        .map(|(&v, &c)| (f64::from(v) - f64::from(c)).powi(2))
                        .sum();
                    (-distance / (2.0 * f64::from(sigma).powi(2))).exp()
                })
        })
        .collect()
}

fn compare(
    device: &Device,
    operation: &str,
    output: &Tensor,
    shape: [usize; 2],
    expected: &[f64],
) -> f64 {
    let gpu = &device.info().name;
    assert_eq!(output.shape().as_ref(), shape, "{gpu}: {operation}: shape");
    let values = output.download().unwrap();
    assert_eq!(
        values.len(),
        shape[0] * shape[1],
        "{gpu}: {operation}: element count"
    );
    assert_eq!(
        values.len(),
        expected.len(),
        "{operation}: reference length"
    );
    let mut max_error = 0.0f64;
    for (index, (&actual, &expected)) in values.iter().zip(expected).enumerate() {
        let tolerance = 1e-6 + 1e-5 * expected.abs();
        let error = (f64::from(actual) - expected).abs();
        assert!(
            actual.is_finite() && error <= tolerance,
            "{gpu}: {operation}[{index}]: expected {expected}, actual {actual}, tolerance {tolerance}"
        );
        max_error = max_error.max(error);
    }
    max_error
}

fn pass(device: &Device, plan: &Plan, values: &[f32]) -> Tensor {
    let input = device.upload(plan.input_shape(), values).unwrap();
    let mut output = device.empty(plan.output_shape()).unwrap();
    // The output must retain a producer even after the plan and callers' bindings are dropped.
    drop(plan.submit(&input, &mut output).unwrap());
    drop(input);
    output
}

fn transfers_and_validation(device: &Device, validation: bool) {
    let small = [1.0, -2.0, 0.0, 0.5, 7.0, 8.0];
    let odd: Vec<_> = (0..257)
        .map(|i| f32::from_bits(0x3f00_0000 + i))
        .enumerate()
        .map(|(i, v)| match i {
            0 => -0.0,
            1 => f32::from_bits(0x7fc0_0012),
            _ => v,
        })
        .collect();
    for (shape, values) in [(&[2, 3][..], &small[..]), (&[257][..], &odd)] {
        let tensor = device.upload(shape, values).unwrap();
        assert_eq!(tensor.shape().as_ref(), shape);
        let actual = tensor.download().unwrap();
        assert_eq!(actual.len(), values.len());
        for (index, (&a, &b)) in actual.iter().zip(values).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{}: transfer[{index}]",
                device.info().name
            );
        }
    }
    assert!(matches!(
        device.upload([2, 3], &small[..5]),
        Err(Error::Shape(_))
    ));
    assert!(matches!(device.empty([1, 0]), Err(Error::Shape(_))));
    assert!(matches!(
        device.empty([usize::MAX, 2]),
        Err(Error::ResourceLimit(_))
    ));
    assert!(matches!(
        Linear::new(
            device.upload([2, 3], &small).unwrap(),
            device.upload([2], &[0.0; 2]).unwrap()
        ),
        Err(Error::Shape(_))
    ));
    let hidden = linear(device, [2, 3], &small, &[0.0; 3]);
    assert!(matches!(
        Mlp::new(hidden, linear(device, [2, 3], &small, &[0.0; 3])),
        Err(Error::Shape(_))
    ));
    for widths in [
        &[0.0, 1.0][..],
        &[-1.0, 1.0],
        &[f32::NAN, 1.0],
        &[f32::INFINITY, 1.0],
    ] {
        let centers = device.upload([2, 3], &small).unwrap();
        assert!(matches!(
            GaussianRbf::new(centers, widths),
            Err(Error::InvalidWidth { index: 0 })
        ));
    }
    for widths in [&[1.0][..], &[1.0, 1.0, 1.0]] {
        let centers = device.upload([2, 3], &small).unwrap();
        assert!(matches!(
            GaussianRbf::new(centers, widths),
            Err(Error::Shape(_))
        ));
    }
    let identity = || linear(device, [1, 1], &[1.0], &[0.0]);
    let model = Mlp::new(identity(), identity()).unwrap();
    let plan = model.compile(device, 1).unwrap();
    let mut output = device.empty([1, 1]).unwrap();
    assert!(matches!(output.download(), Err(Error::Uninitialized)));
    assert!(matches!(
        plan.submit(&device.empty([1, 1]).unwrap(), &mut output),
        Err(Error::Uninitialized)
    ));
    let input = device.upload([1, 1], &[1.0]).unwrap();
    assert!(matches!(
        plan.submit(&input, &mut device.empty([1]).unwrap()),
        Err(Error::Shape(_))
    ));
    let other = Device::new(DeviceOptions {
        validation,
        ..DeviceOptions::default()
    })
    .expect("second Vulkan context");
    assert!(matches!(
        model.compile(&other, 1),
        Err(Error::DeviceMismatch)
    ));
    let other_input = other.upload([1, 1], &[1.0]).unwrap();
    assert!(matches!(
        plan.submit(&other_input, &mut output),
        Err(Error::DeviceMismatch)
    ));
    drop(other_input);
    assert_eq!(other.validation_errors(), 0);
}

fn small_models(device: &Device) -> f64 {
    let x = [1.0, 2.0, -1.0, 0.0, 0.0, 0.0];
    let w1 = [1.0, -1.0, 2.0, 1.0, 1.0, -1.0];
    let b1 = [0.0; 3];
    let w2 = [2.0, 1.0, -1.0, 3.0, 1.0, -2.0];
    let b2 = [0.5, -0.5];
    let hidden: Vec<_> = affine(&x.map(f64::from), &w1, &b1, 2)
        .into_iter()
        .map(|v| v.max(0.0))
        .collect();
    let expected = affine(&hidden, &w2, &b2, 3);
    assert_eq!(expected, [5.5, 5.5, -0.5, 2.5, 0.5, -0.5]);
    let mlp = Mlp::new(
        linear(device, [2, 3], &w1, &b1),
        linear(device, [3, 2], &w2, &b2),
    )
    .unwrap();
    let output = pass(device, &mlp.compile(device, 3).unwrap(), &x);
    drop(mlp);
    let mut error = compare(device, "M", &output, [3, 2], &expected);

    let x = [0.0, 0.0, 3.0, 4.0, 0.0, 4.0];
    let centers = [0.0, 0.0, 3.0, 4.0];
    let expected = affine(
        &gaussian(&x, &centers, &[1.0, 2.0], 2),
        &[2.0, -1.0],
        &[0.5],
        2,
    );
    for (shift, permuted) in [(0.0, false), (8192.0, false), (0.0, true)] {
        let (centers, widths, weights) = if permuted {
            ([3.0, 4.0, 0.0, 0.0], [2.0, 1.0], [-1.0, 2.0])
        } else {
            (centers, [1.0, 2.0], [2.0, -1.0])
        };
        let centers = device.upload([2, 2], &centers.map(|v| v + shift)).unwrap();
        let model = RbfNet::new(
            GaussianRbf::new(centers, &widths).unwrap(),
            linear(device, [2, 1], &weights, &[0.5]),
        )
        .unwrap();
        let output = pass(
            device,
            &model.compile(device, 3).unwrap(),
            &x.map(|v| v + shift),
        );
        drop(model);
        error = error.max(compare(device, "R", &output, [3, 1], &expected));
    }
    error
}

fn measure(
    device: &Device,
    name: &str,
    plan: &Plan,
    inputs: [&Tensor; 2],
    expected: [&[f64]; 2],
    shape: [usize; 2],
) -> f64 {
    let mut output = device.empty(plan.output_shape()).unwrap();
    let mut error = 0.0f64;
    for i in 0..2 {
        plan.submit(inputs[i], &mut output).unwrap().wait().unwrap();
        error = error.max(compare(device, name, &output, shape, expected[i]));
    }
    let before = device.counters();
    let start = Instant::now();
    for i in 0..100 {
        plan.submit(inputs[i % 2], &mut output)
            .unwrap()
            .wait()
            .unwrap();
    }
    let elapsed = start.elapsed();
    let after = device.counters();
    let counters = Counters {
        compute_submissions: after.compute_submissions - before.compute_submissions,
        transfer_submissions: after.transfer_submissions - before.transfer_submissions,
        device_memory_allocations: after.device_memory_allocations
            - before.device_memory_allocations,
        pipeline_creations: after.pipeline_creations - before.pipeline_creations,
        uploaded_tensor_bytes: after.uploaded_tensor_bytes - before.uploaded_tensor_bytes,
        downloaded_tensor_bytes: after.downloaded_tensor_bytes - before.downloaded_tensor_bytes,
        host_waits: after.host_waits - before.host_waits,
        host_wait_ns: after.host_wait_ns - before.host_wait_ns,
        completion_polls: after.completion_polls - before.completion_polls,
        command_recordings: after.command_recordings - before.command_recordings,
        descriptor_writes: after.descriptor_writes - before.descriptor_writes,
        push_constant_bytes: after.push_constant_bytes - before.push_constant_bytes,
        host_waits_between_kernels: after.host_waits_between_kernels
            - before.host_waits_between_kernels,
        device_idle_calls: after.device_idle_calls - before.device_idle_calls,
    };
    println!("{name}, 100 passes in {elapsed:?}: {counters:?}");
    assert_eq!(
        counters,
        Counters {
            compute_submissions: 100,
            host_waits: 100,
            command_recordings: 100,
            host_wait_ns: counters.host_wait_ns,
            descriptor_writes: if name == "MLP" { 900 } else { 800 },
            push_constant_bytes: if name == "MLP" { 3_600 } else { 2_400 },
            ..Counters::default()
        },
        "{name}"
    );
    assert!(u128::from(counters.host_wait_ns) <= elapsed.as_nanos());
    error.max(compare(device, name, &output, shape, expected[1]))
}

fn edge_models(device: &Device) -> f64 {
    const D: usize = 3;
    const H: usize = 11;
    const O: usize = 5;
    let matrix = |n| {
        (0..n)
            .map(|i| ((i % 13) as i32 - 6) as f32 / 8.0)
            .collect::<Vec<_>>()
    };
    let w1 = matrix(D * H);
    let w2 = matrix(H * O);
    let centers = matrix(H * D);
    let widths: Vec<_> = (0..H).map(|i| 1.0 + i as f32 / 16.0).collect();
    let b1 = [0.125; H];
    let b2 = [0.125; O];
    let mlp = Mlp::new(
        linear(device, [D, H], &w1, &b1),
        linear(device, [H, O], &w2, &b2),
    )
    .unwrap();
    let rbf = RbfNet::new(
        GaussianRbf::new(device.upload([H, D], &centers).unwrap(), &widths).unwrap(),
        linear(device, [H, O], &w2, &b2),
    )
    .unwrap();
    let mut max_error = 0.0f64;
    for rows in [1, 17] {
        let x = matrix(rows * D);
        let other: Vec<_> = x.iter().map(|&v| -v).collect();
        let values = [&x, &other];
        let inputs = values.map(|v| device.upload([rows, D], v).unwrap());
        let mlp_ref = values.map(|v| {
            let hidden: Vec<_> = affine(
                &v.iter().copied().map(f64::from).collect::<Vec<_>>(),
                &w1,
                &b1,
                D,
            )
            .into_iter()
            .map(|v| v.max(0.0))
            .collect();
            affine(&hidden, &w2, &b2, H)
        });
        let rbf_ref = values.map(|v| affine(&gaussian(v, &centers, &widths, D), &w2, &b2, H));
        for (name, plan, expected) in [
            ("MLP", mlp.compile(device, rows).unwrap(), mlp_ref),
            ("RBF", rbf.compile(device, rows).unwrap(), rbf_ref),
        ] {
            if rows == 17 {
                max_error = max_error.max(measure(
                    device,
                    name,
                    &plan,
                    [&inputs[0], &inputs[1]],
                    [&expected[0], &expected[1]],
                    [rows, O],
                ));
            } else {
                let mut output = device.empty([rows, O]).unwrap();
                plan.submit(&inputs[0], &mut output)
                    .unwrap()
                    .wait()
                    .unwrap();
                max_error = max_error.max(compare(device, name, &output, [rows, O], &expected[0]));
            }
        }
    }
    max_error
}

#[test]
fn physical_gpu_forward() {
    let validation = std::env::var_os("VKTENSOR_VALIDATION").is_some();
    let device = Device::new(DeviceOptions {
        validation,
        ..DeviceOptions::default()
    })
    .expect(
        "M1 requires an eligible physical Vulkan GPU and the requested validation configuration",
    );
    println!("Device: {:?}", device.info());
    let version = device.info().api_version;
    println!(
        "Vulkan {}.{}.{}",
        ash::vk::api_version_major(version),
        ash::vk::api_version_minor(version),
        ash::vk::api_version_patch(version)
    );
    transfers_and_validation(&device, validation);
    let max_error = small_models(&device).max(edge_models(&device));
    println!("Maximum absolute error (FP64 reference): {max_error:.9e}");
    assert_eq!(device.validation_errors(), 0);
}
