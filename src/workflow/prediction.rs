use super::*;

pub(super) fn scores(row: &[f32]) -> Result<(usize, f64)> {
    if row.is_empty() {
        return Err(Error::Data("empty prediction row".into()));
    }
    if row.iter().any(|v| !v.is_finite()) {
        return Err(Error::Data("non-finite prediction".into()));
    }
    let best = (1..row.len()).fold(0, |i, j| if row[j] > row[i] { j } else { i });
    let max = f64::from(row[best]);
    let sum = row.iter().map(|&v| (f64::from(v) - max).exp()).sum::<f64>();
    Ok((best, sum))
}

pub(super) fn cross_entropy(row: &[f32], class: usize, best: usize, sum: f64) -> f64 {
    sum.ln() - (f64::from(row[class]) - f64::from(row[best]))
}

pub(super) struct RowScore {
    pub(super) error: f64,
    pub(super) loss: f64,
    prediction: usize,
    class: Option<usize>,
}

pub(super) fn row_score(row: &[f32], target: f32) -> Result<RowScore> {
    if row.len() == 1 {
        let error = adaptive::regression_error(row[0], target)?;
        return Ok(RowScore {
            error,
            loss: error.powi(2),
            prediction: 0,
            class: None,
        });
    }
    let class = target as usize;
    if class >= row.len() || class as f32 != target {
        return Err(Error::Data("invalid evaluation class".into()));
    }
    let (prediction, sum) = scores(row)?;
    let error = cross_entropy(row, class, prediction, sum);
    Ok(RowScore {
        error,
        loss: error,
        prediction,
        class: Some(class),
    })
}

pub(super) struct Accumulator {
    metrics: Metrics,
    correct: usize,
}

impl Accumulator {
    pub(super) fn new(outputs: usize) -> Result<Self> {
        let size = if outputs == 1 {
            0
        } else {
            outputs.checked_mul(outputs).ok_or(OVERFLOW)?
        };
        let mut confusion = Vec::new();
        confusion
            .try_reserve_exact(size)
            .map_err(|_| Error::ResourceLimit("confusion matrix too large"))?;
        confusion.resize(size, 0);
        Ok(Self {
            metrics: Metrics {
                confusion,
                ..Metrics::default()
            },
            correct: 0,
        })
    }

    pub(super) fn add(&mut self, row: &[f32], target: f32) -> Result<RowScore> {
        let score = row_score(row, target)?;
        if let Some(class) = score.class {
            self.metrics.confusion[class * row.len() + score.prediction] += 1;
            self.correct += usize::from(class == score.prediction);
        }
        self.metrics.loss += score.loss;
        self.metrics.rows += 1;
        Ok(score)
    }

    pub(super) fn finish(mut self) -> Result<Metrics> {
        let n = self.metrics.rows as f64;
        if n == 0. || !self.metrics.loss.is_finite() {
            return Err(Error::Data("empty or non-finite evaluation".into()));
        }
        self.metrics.loss /= n;
        if self.metrics.confusion.is_empty() {
            self.metrics.loss = self.metrics.loss.sqrt();
        } else {
            self.metrics.accuracy = Some(self.correct as f64 / n);
        }
        Ok(self.metrics)
    }
}

/// Dataset-independent, batched inference from an M3 or M4 checkpoint.
pub struct Predictor {
    /// Ordered feature names; input rows must list values in this order.
    pub features: Vec<String>,
    /// Ordered class names for classification; empty for regression.
    pub classes: Vec<String>,
    means: Vec<f64>,
    scales: Vec<f64>,
    transform: Option<(Vec<f64>, Vec<f64>)>,
    batch: usize,
    outputs: usize,
    buffers: Buffers,
    plan: TrainingPlan,
    x: Vec<f32>,
    out: Vec<f32>,
}

impl Predictor {
    /// Load an M3 or M4 checkpoint and compile its inference plan on `device`.
    /// The original dataset is not needed.
    pub fn load(device: &Device, path: &Path) -> Result<Self> {
        let s = checkpoint::load_for_inference(path).map_err(data_error)?;
        let (classes, transform) = match s.target {
            Target::Classification { classes } => (classes, None),
            Target::Regression { means, scales } => (Vec::new(), Some((means, scales))),
        };
        let batch = s.batch_size;
        let plan = TrainingPlan::new(
            device,
            s.model,
            batch,
            s.inputs,
            s.hidden,
            s.outputs,
            &s.parameters,
        )?;
        let buffers = Buffers::new(
            device,
            batch,
            s.inputs,
            s.outputs,
            !classes.is_empty(),
            batch,
        )?;
        Ok(Self {
            features: s.features,
            classes,
            means: s.input_means,
            scales: s.input_scales,
            transform,
            batch,
            outputs: s.outputs,
            buffers,
            plan,
            x: Vec::with_capacity(batch * s.inputs),
            out: vec![0.; batch * s.outputs],
        })
    }

    /// Accept raw row-major features; emit one original-unit prediction or probability vector per row.
    pub fn predict(
        &mut self,
        raw: &[f32],
        mut sink: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let d = self.means.len();
        if raw.is_empty() || !raw.len().is_multiple_of(d) || raw.iter().any(|v| !v.is_finite()) {
            return Err(Error::Shape("expected complete finite prediction rows"));
        }
        for chunk in raw.chunks(d * self.batch) {
            self.x.clear();
            self.x.extend(
                chunk.iter().enumerate().map(|(i, &v)| {
                    ((f64::from(v) - self.means[i % d]) / self.scales[i % d]) as f32
                }),
            );
            if self.x.iter().any(|v| !v.is_finite()) {
                return Err(Error::Data("normalization overflow".into()));
            }
            self.buffers.upload(&self.x, &[])?;
            let n = chunk.len() / d;
            self.plan
                .predict(&self.buffers.x, 0, n, &mut self.buffers.prediction)?
                .wait()?;
            self.buffers.read(&mut self.out)?;
            for row in self.out.chunks_exact_mut(self.outputs).take(n) {
                if let Some((means, scales)) = &self.transform {
                    for (i, v) in row.iter_mut().enumerate() {
                        *v = (f64::from(*v) * scales[i] + means[i]) as f32;
                    }
                    if row.iter().any(|v| !v.is_finite()) {
                        return Err(Error::Data("non-finite regression prediction".into()));
                    }
                } else {
                    let (best, sum) = scores(row)?;
                    let max = f64::from(row[best]);
                    for v in row.iter_mut() {
                        *v = ((f64::from(*v) - max).exp() / sum) as f32;
                    }
                }
                sink(row)?;
            }
        }
        Ok(())
    }
}
