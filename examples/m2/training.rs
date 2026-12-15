use crate::m2_data::{Dataset, Partition, Rng};
use vktensor::{Batch, TrainingModel, WIDTH_FLOOR};

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

pub fn batches(rows: usize, batch: usize, seed: u64, epoch: u64) -> impl Iterator<Item = Batch> {
    let mut rng = Rng(seed.wrapping_add(epoch.wrapping_mul(0xda942042e4dd58b5)));
    let start = rng.index(rows);
    // Bound the stride so the GPU's local batch index fits in a u32.
    let max_stride = (rows - 1)
        .min((u32::MAX as usize - (rows - 1)) / batch)
        .max(1);
    let stride = loop {
        let stride = 1 + rng.index(max_stride);
        if gcd(stride, rows) == 1 {
            break stride;
        }
    };
    (0..rows).step_by(batch).map(move |offset| Batch {
        start: ((start as u64 + offset as u64 * stride as u64) % rows as u64) as usize,
        stride,
        valid: batch.min(rows - offset),
    })
}

pub fn initial(
    model: TrainingModel,
    data: &Dataset,
    train: &Partition,
    h: usize,
    seed: u64,
) -> Vec<f32> {
    initial_with_width_floor(model, data, train, h, seed, 0.1)
}

pub fn initial_with_width_floor(
    model: TrainingModel,
    data: &Dataset,
    train: &Partition,
    h: usize,
    seed: u64,
    min_sigma: f32,
) -> Vec<f32> {
    let mut rng = Rng(seed ^ 0x32bc3342);
    let mut p = Vec::new();
    if model == TrainingModel::Mlp {
        p.extend((0..data.d * h).map(|_| rng.normal() * (2. / data.d as f32).sqrt()));
        p.resize((data.d + 1) * h, 0.);
    } else {
        for _ in 0..h {
            let row = rng.index(train.ids.len());
            p.extend_from_slice(&train.x[row * data.d..(row + 1) * data.d]);
        }
        let mut widths: Vec<_> = p
            .chunks_exact(data.d)
            .map(|a| {
                let closest = p
                    .chunks_exact(data.d)
                    .map(|b| {
                        a.iter()
                            .zip(b)
                            .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
                            .sum::<f64>()
                    })
                    .filter(|&d| d > 0.)
                    .fold(f64::INFINITY, f64::min);
                if closest.is_finite() {
                    (2. * closest.sqrt()).max(f64::from(min_sigma)) as f32
                } else {
                    1_f32.max(min_sigma)
                }
            })
            .collect();
        if model == TrainingModel::TrainableRbf {
            for value in &mut widths {
                let effective = f64::from(*value - WIDTH_FLOOR);
                *value = (effective + (-(-effective).exp_m1()).ln()) as f32;
            }
        }
        p.extend(widths);
    }
    let mut head = Rng(seed ^ 0x86d143aa);
    p.extend((0..h * data.o).map(|_| head.normal() * (1. / h as f32).sqrt()));
    p.resize(p.len() + data.o, 0.);
    p
}
