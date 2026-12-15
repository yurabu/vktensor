use crate::m2_data::{Dataset, Partition, Rng, initialization};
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
        p.resize((data.d + 1) * h, 0.);
        initialization::hidden(&mut p[..data.d * h], data.d, seed);
    } else {
        for _ in 0..h {
            let row = rng.index(train.ids.len());
            p.extend_from_slice(&train.x[row * data.d..(row + 1) * data.d]);
        }
        let widths = initialization::widths(
            &p,
            data.d,
            min_sigma,
            (model == TrainingModel::TrainableRbf).then_some(WIDTH_FLOOR),
            1.,
        );
        p.extend(widths);
    }
    initialization::head(&mut p, h, data.o, seed);
    p
}
