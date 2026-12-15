use crate::{Error, Result, random::Rng};

pub(super) const SAMPLE_LIMIT: usize = 2048;

pub(super) fn estimate(rows: usize, dims: usize, count: usize) -> Option<usize> {
    let rows = rows.min(SAMPLE_LIMIT);
    // Sample, assignments/weights, sampled indices, and three FP32 center arrays
    // (initial parameters, current centers and Lloyd sums).
    rows.checked_mul(dims.checked_mul(4)?.checked_add(8 + size_of::<usize>())?)?
        .checked_add(count.checked_mul(dims.checked_mul(12)?.checked_add(size_of::<usize>())?)?)
}

pub(super) fn picks(rows: usize, mut rng: Rng) -> Vec<usize> {
    let n = rows.min(SAMPLE_LIMIT);
    let base = rows / n;
    let extra = rows % n;
    (0..n)
        .map(|i| i * base + i.min(extra) + rng.index(base + usize::from(i < extra)))
        .collect()
}

fn distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| (x - y) * (x - y)).sum()
}

pub(super) fn cluster(sample: &[f32], dims: usize, count: usize, mut rng: Rng) -> Result<Vec<f32>> {
    let rows = sample.len() / dims;
    let mut centers = Vec::with_capacity(dims * count);
    let mut weights = vec![f32::INFINITY; rows];
    let mut selected = rng.index(rows);
    for k in 0..count {
        let center = &sample[selected * dims..(selected + 1) * dims];
        centers.extend_from_slice(center);
        if k + 1 == count {
            break;
        }
        for (weight, x) in weights.iter_mut().zip(sample.chunks_exact(dims)) {
            *weight = weight.min(distance(x, center));
        }
        let total: f64 = weights.iter().copied().map(f64::from).sum();
        if !total.is_finite() {
            return Err(Error::InvalidTraining("non-finite RBF clustering distance"));
        }
        if total == 0. {
            // Fewer distinct points than centers: preserve the requested shape.
            selected = rng.index(rows);
        } else {
            let threshold = rng.unit() * total;
            let mut prefix = 0.;
            selected = weights
                .iter()
                .rposition(|&w| w > 0.)
                .expect("positive total");
            for (i, &w) in weights.iter().enumerate() {
                prefix += f64::from(w);
                if prefix > threshold {
                    selected = i;
                    break;
                }
            }
        }
    }
    let mut sums = vec![0.; centers.len()];
    let mut counts = vec![0usize; count];
    for _ in 0..3 {
        sums.fill(0.);
        counts.fill(0);
        for row in sample.chunks_exact(dims) {
            let mut best = 0;
            let mut nearest = f32::INFINITY;
            for (i, center) in centers.chunks_exact(dims).enumerate() {
                let d = distance(row, center);
                if d < nearest {
                    best = i;
                    nearest = d;
                }
            }
            if !nearest.is_finite() {
                return Err(Error::InvalidTraining("non-finite RBF clustering distance"));
            }
            for (sum, &v) in sums[best * dims..(best + 1) * dims].iter_mut().zip(row) {
                *sum += v;
            }
            counts[best] += 1;
        }
        for ((center, sum), n) in centers
            .chunks_exact_mut(dims)
            .zip(sums.chunks_exact(dims))
            .zip(counts.iter().copied())
        {
            if n > 0 {
                for (v, &s) in center.iter_mut().zip(sum) {
                    *v = s / n as f32;
                }
            }
        }
    }
    Ok(centers)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centers_cover_both_clusters_and_accept_duplicates() {
        let mut centers = cluster(&[0., 2., 0., 2., 98., 100., 98., 100.], 1, 2, Rng(5)).unwrap();
        centers.sort_by(f32::total_cmp);
        assert_eq!(centers, [1., 99.]);
        assert_eq!(cluster(&[4., 4., 4.], 1, 2, Rng(5)).unwrap(), [4., 4.]);
        let ids = picks(4099, Rng(5));
        assert_eq!(ids.len(), SAMPLE_LIMIT);
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(ids[SAMPLE_LIMIT - 1] < 4099);
    }
}
