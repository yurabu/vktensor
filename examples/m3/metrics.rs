use crate::Result;
use crate::m2_data::invalid;
use std::io::Write;

pub struct Classification {
    classes: usize,
    counts: Vec<u64>,
    rows: u64,
    loss: f64,
}

pub fn scores(logits: &[f32]) -> Result<(usize, f64, Vec<f64>)> {
    if logits.is_empty() || logits.iter().any(|v| !v.is_finite()) {
        return Err(invalid("non-finite or empty logits during evaluation").into());
    }
    let mut best = 0;
    for j in 1..logits.len() {
        if logits[j] > logits[best] {
            best = j;
        }
    }
    let max = f64::from(logits[best]);
    let exp: Vec<_> = logits.iter().map(|&v| (f64::from(v) - max).exp()).collect();
    let sum = exp.iter().sum::<f64>();
    Ok((best, sum.ln(), exp.into_iter().map(|e| e / sum).collect()))
}

impl Classification {
    pub fn new(classes: usize) -> Result<Self> {
        let size = classes
            .checked_mul(classes)
            .ok_or_else(|| invalid("confusion size overflow"))?;
        if classes < 2 {
            return Err(invalid("classification needs at least two classes").into());
        }
        Ok(Self {
            classes,
            counts: vec![0; size],
            rows: 0,
            loss: 0.,
        })
    }

    pub fn add(&mut self, logits: &[f32], truth: &[u32]) -> Result<()> {
        if !logits.len().is_multiple_of(self.classes) || logits.len() / self.classes != truth.len()
        {
            return Err(invalid("classification prediction and truth shape mismatch").into());
        }
        for (row, &class) in logits.chunks_exact(self.classes).zip(truth) {
            let class = class as usize;
            if class >= self.classes {
                return Err(invalid("class index out of bounds").into());
            }
            let (best, log_sum, _) = scores(row)?;
            let n = self
                .rows
                .checked_add(1)
                .ok_or_else(|| invalid("evaluation count overflow"))?;
            let count = &mut self.counts[class * self.classes + best];
            *count = count
                .checked_add(1)
                .ok_or_else(|| invalid("confusion count overflow"))?;
            self.rows = n;
            self.loss += log_sum - (f64::from(row[class]) - f64::from(row[best]));
        }
        Ok(())
    }

    pub fn cross_entropy(&self) -> f64 {
        self.loss / self.rows as f64
    }

    pub fn accuracy(&self) -> f64 {
        let correct = (0..self.classes)
            .map(|c| self.counts[c * (self.classes + 1)])
            .sum::<u64>();
        correct as f64 / self.rows as f64
    }

    fn ratios(&self, class: usize) -> (f64, f64, f64) {
        let tp = self.counts[class * (self.classes + 1)] as f64;
        // Every row/column sum is bounded by the checked total.
        let predicted = (0..self.classes)
            .map(|r| self.counts[r * self.classes + class])
            .sum::<u64>();
        let actual = self.counts[class * self.classes..(class + 1) * self.classes]
            .iter()
            .sum::<u64>();
        let divide = |n, d| if d == 0. { 0. } else { n / d };
        (
            divide(tp, predicted as f64),
            divide(tp, actual as f64),
            divide(2. * tp, predicted as f64 + actual as f64),
        )
    }

    pub fn macro_f1(&self) -> f64 {
        (0..self.classes).map(|c| self.ratios(c).2).sum::<f64>() / self.classes as f64
    }

    pub fn write_details(
        &self,
        mut out: impl Write,
        epoch: u64,
        partition: &str,
        names: &[&str],
    ) -> Result<()> {
        for (c, name) in names.iter().enumerate() {
            let (precision, recall, f1) = self.ratios(c);
            for (p, predicted) in names.iter().enumerate() {
                writeln!(
                    out,
                    "{epoch},{partition},{name},{predicted},{},{precision},{recall},{f1}",
                    self.counts[c * self.classes + p]
                )?;
            }
        }
        Ok(())
    }
}

pub enum Metrics {
    Classification(Classification),
    Regression { mse: f64, mae: f64, r2: Option<f64> },
}

impl Metrics {
    pub const COLUMNS: &str = "cross_entropy,accuracy,macro_f1,mse,rmse,mae,r2";

    pub fn regression(predictions: impl Iterator<Item = f64>, truth: &[f64]) -> Result<Self> {
        let n = truth.len() as f64;
        let mean = truth.iter().sum::<f64>() / n;
        let mut squared = 0.;
        let mut absolute = 0.;
        for (prediction, &actual) in predictions.zip(truth) {
            if !prediction.is_finite() {
                return Err(invalid("non-finite regression prediction").into());
            }
            let d = prediction - actual;
            squared += d * d;
            absolute += d.abs();
        }
        let total = truth.iter().map(|&v| (v - mean).powi(2)).sum::<f64>();
        Ok(Self::Regression {
            mse: squared / n,
            mae: absolute / n,
            r2: (total > 0.).then(|| 1. - squared / total),
        })
    }

    pub fn score(&self) -> f64 {
        match self {
            Self::Classification(m) => m.cross_entropy(),
            Self::Regression { mse, .. } => mse.sqrt(),
        }
    }

    pub fn quality(&self) -> f64 {
        match self {
            Self::Classification(m) => m.accuracy(),
            Self::Regression { mse, .. } => mse.sqrt(),
        }
    }

    pub fn csv(&self) -> String {
        match self {
            Self::Classification(m) => format!(
                "{},{},{},,,,",
                m.cross_entropy(),
                m.accuracy(),
                m.macro_f1()
            ),
            Self::Regression { mse, mae, r2 } => format!(
                ",,,{mse},{},{mae},{}",
                mse.sqrt(),
                r2.map(|v| v.to_string()).unwrap_or_default()
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confusion_and_fp64_loss_are_batch_independent() -> Result<()> {
        let labels = [0, 0, 1, 1, 2];
        let logits = [2., 2., 0., 0., 1., 0., 0., 1., 0., 0., 1., 0., 0., 1., 0.];
        let mut counts = Classification::new(3)?;
        counts.add(&logits, &labels)?;
        let mut split = Classification::new(3)?;
        split.add(&logits[..12], &labels[..4])?;
        split.add(&logits[12..], &labels[4..])?;
        assert_eq!(split.counts, [1, 1, 0, 0, 2, 0, 0, 1, 0]);
        assert_eq!(split.counts, counts.counts);
        assert_eq!(split.cross_entropy(), counts.cross_entropy());
        assert_eq!(split.accuracy(), 0.6);
        assert!((split.macro_f1() - 4. / 9.).abs() < 1e-14);
        let mut extreme = Classification::new(3)?;
        extreme.add(&[1000., 0., -1000.], &[2])?;
        assert_eq!(extreme.cross_entropy(), 2000.);
        let mut shifted = Classification::new(3)?;
        shifted.add(&[1e8, 1e8, 1e8], &[1])?;
        assert_eq!(shifted.cross_entropy(), 3_f64.ln());
        Ok(())
    }
}
