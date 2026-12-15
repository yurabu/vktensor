use super::random::Rng;

pub fn hidden(p: &mut [f32], inputs: usize, seed: u64) {
    let mut rng = Rng(seed ^ 0x32bc3342);
    for weight in p {
        *weight = rng.normal() * (2. / inputs as f32).sqrt();
    }
}

pub fn widths(
    centers: &[f32],
    inputs: usize,
    min_sigma: f32,
    trainable_floor: Option<f32>,
    scale: f32,
) -> Vec<f32> {
    centers
        .chunks_exact(inputs)
        .map(|a| {
            let nearest = centers
                .chunks_exact(inputs)
                .map(|b| {
                    a.iter()
                        .zip(b)
                        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
                        .sum::<f64>()
                })
                .filter(|&v| v > 0.)
                .fold(f64::INFINITY, f64::min);
            let sigma = if nearest.is_finite() {
                (2. * nearest.sqrt()).max(f64::from(min_sigma)) as f32
            } else {
                1_f32.max(min_sigma)
            };
            let sigma = (sigma * scale).max(min_sigma);
            if let Some(floor) = trainable_floor {
                let v = f64::from(sigma - floor);
                (v + (-(-v).exp_m1()).ln()) as f32
            } else {
                sigma
            }
        })
        .collect()
}

pub fn head(p: &mut Vec<f32>, hidden: usize, outputs: usize, seed: u64) {
    let mut rng = Rng(seed ^ 0x86d143aa);
    p.extend((0..hidden * outputs).map(|_| rng.normal() * (1. / hidden as f32).sqrt()));
    p.resize(p.len() + outputs, 0.);
}
