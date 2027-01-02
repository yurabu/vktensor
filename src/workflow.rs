//! Adaptive training with resident data or a bounded upload slot.
//! [`fit`] is the durable workflow; [`Config::fit`] is the fixed-rate baseline.
use crate::{
    AdamW, Batch, Device, Error, Loss, Optimizer, ResidentTraining, Result, Tensor, TrainingModel,
    TrainingPlan, TrainingState,
    checkpoint::{self, Best, Checkpoint, Target, WORKFLOW_ORDER},
    dataset::{Dataset, Order, Split},
    initialization,
    random::Rng,
    transfer::{Buffers, plan_bytes},
};
use std::{fs, path::Path, time::Instant};

pub mod adaptive;
pub use adaptive::{AdaptiveEpoch, AdaptiveReport, BestModel, Lineage, Run, fit};
mod centers;
mod prediction;
use prediction::Accumulator;
pub use prediction::Predictor;

struct Session<'a> {
    config: &'a Config,
    data: &'a Dataset,
    buffers: Buffers,
    x: Vec<f32>,
    y: Vec<f32>,
    predictions: Vec<f32>,
    loss: Tensor,
    rows: usize,
    chunk: usize,
}

impl<'a> Session<'a> {
    fn new(config: &'a Config, device: &Device, data: &'a Dataset, memory: Memory) -> Result<Self> {
        let (chunk, rows) = config.layout(data)?;
        let d = data.features.len();
        let o = data.classes.len().max(1);
        let mut buffers = Buffers::new(device, rows, d, o, o > 1, config.batch)?;
        let (host, gpu) = buffers.allocated_bytes()?;
        if host > memory.staging || gpu > memory.device {
            return Err(Error::ResourceLimit(
                "allocated dataset buffers exceed estimate",
            ));
        }
        let mut x = Vec::with_capacity(rows * d);
        let mut y = Vec::with_capacity(rows);
        if config.mode == Mode::Resident {
            for (split, expected) in [Split::Train, Split::Validation, Split::Test]
                .into_iter()
                .zip(data.counts)
            {
                let before = y.len();
                data.visit(split, chunk, Order::Sequential, |_, features, target| {
                    if y.len() - before >= expected {
                        return Err(Error::Data("extra resident row".into()));
                    }
                    x.extend_from_slice(features);
                    y.push(target);
                    Ok(())
                })?;
                if y.len() - before != expected {
                    return Err(Error::Data("missing resident rows".into()));
                }
            }
            buffers.upload(&x, &y)?;
            x = Vec::new();
        }
        Ok(Self {
            config,
            data,
            buffers,
            x,
            y,
            predictions: vec![0.; config.batch * o],
            loss: device.empty([1])?,
            rows,
            chunk,
        })
    }

    fn batches(
        &mut self,
        split: Split,
        epoch: u64,
        stats: &mut Epoch,
        run: impl FnMut(
            &mut Buffers,
            &mut Tensor,
            &mut [f32],
            usize,
            &[f32],
            &mut Epoch,
        ) -> Result<()>,
    ) -> Result<()> {
        self.batches_from(split, epoch, 0, stats, run)
    }

    fn batches_from(
        &mut self,
        split: Split,
        epoch: u64,
        skip: usize,
        stats: &mut Epoch,
        mut run: impl FnMut(
            &mut Buffers,
            &mut Tensor,
            &mut [f32],
            usize,
            &[f32],
            &mut Epoch,
        ) -> Result<()>,
    ) -> Result<()> {
        let cfg = self.config;
        let idx = match split {
            Split::Train => 0,
            Split::Validation => 1,
            Split::Test => 2,
        };
        let expected = self.data.counts[idx];
        if skip >= expected {
            return Err(Error::InvalidTraining("empty batch range"));
        }
        let mut block = |start: usize, x: &[f32], y: &[f32]| -> Result<()> {
            if !x.is_empty() {
                let now = Instant::now();
                self.buffers.upload(x, y)?;
                stats.upload_seconds += now.elapsed().as_secs_f64();
                stats.upload_bytes += ((x.len() + y.len()) * 4) as u64;
            }
            for (i, truth) in y.chunks(cfg.batch).enumerate() {
                run(
                    &mut self.buffers,
                    &mut self.loss,
                    &mut self.predictions,
                    start + i * cfg.batch,
                    truth,
                    stats,
                )?;
            }
            Ok(())
        };
        if cfg.mode == Mode::Resident {
            let start = self.data.counts[..idx].iter().sum::<usize>();
            return block(start + skip, &[], &self.y[start + skip..start + expected]);
        }
        let order = if epoch != 0 && matches!(cfg.mode, Mode::Streaming { shuffle: true, .. }) {
            Order::ChunkShuffle {
                seed: cfg.seed,
                epoch,
            }
        } else {
            Order::Sequential
        };
        self.x.clear();
        self.y.clear();
        let mut seen = 0;
        self.data
            .visit(split, self.chunk, order, |_, features, target| {
                seen += 1;
                if seen <= skip {
                    return Ok(());
                }
                self.x.extend_from_slice(features);
                self.y.push(target);
                if self.y.len() == self.rows {
                    block(0, &self.x, &self.y)?;
                    self.x.clear();
                    self.y.clear();
                }
                Ok(())
            })?;
        if seen != expected {
            return Err(Error::Data("source row count changed".into()));
        }
        if !self.y.is_empty() {
            block(0, &self.x, &self.y)?;
        }
        Ok(())
    }

    fn train(
        &mut self,
        plan: &mut TrainingPlan,
        epoch: u64,
        rate: f32,
        limit: Option<usize>,
    ) -> Result<Epoch> {
        let cfg = self.config;
        let mut row = Epoch {
            epoch,
            ..Epoch::default()
        };
        let now = Instant::now();
        let mut steps = 0;
        self.batches(
            Split::Train,
            epoch,
            &mut row,
            |buf, loss, _, start, truth, stats| {
                if limit.is_some_and(|n| steps >= n) {
                    return Ok(());
                }
                let batch = Batch {
                    start,
                    stride: 1,
                    valid: truth.len(),
                };
                let begin = Instant::now();
                let work = match (&buf.y, &buf.labels) {
                    (Some(y), None) => plan.step(&buf.x, y, batch, rate, loss)?,
                    (None, Some(labels)) => {
                        plan.step_classes(&buf.x, labels, batch, rate, loss)?
                    }
                    _ => return Err(Error::InvalidTraining("missing target storage")),
                };
                stats.submission_seconds += begin.elapsed().as_secs_f64();
                work.wait()?;
                stats.compute_seconds += begin.elapsed().as_secs_f64();
                if let Some(stages) = plan.elapsed()? {
                    *stats.gpu_seconds.get_or_insert(0.) += stages.iter().sum::<f64>();
                }
                steps += 1;
                Ok(())
            },
        )?;
        let status_start = Instant::now();
        self.buffers.check_finite(plan)?;
        row.status_seconds = status_start.elapsed().as_secs_f64();
        row.train_seconds = now.elapsed().as_secs_f64();
        let updates = self.data.counts[0].div_ceil(cfg.batch);
        if steps != limit.unwrap_or(updates) {
            return Err(Error::InvalidTraining(
                "unexpected update count or warmup longer than epoch",
            ));
        }
        row.updates = (epoch as u32 - 1) * updates as u32 + steps as u32;
        Ok(row)
    }

    fn evaluate(&mut self, plan: &TrainingPlan, split: Split) -> Result<Metrics> {
        let o = self.data.classes.len().max(1);
        let mut metrics = Accumulator::new(o)?;
        self.batches(
            split,
            0,
            &mut Epoch::default(),
            |buf, _, out, start, truth, _| {
                plan.predict(&buf.x, start, truth.len(), &mut buf.prediction)?
                    .wait()?;
                buf.read(out)?;
                for (pred, &target) in out.chunks_exact(o).zip(truth) {
                    metrics.add(pred, target)?;
                }
                Ok(())
            },
        )?;
        metrics.finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// How dataset rows reach the GPU.
pub enum Mode {
    /// All three partitions are uploaded once and stay resident on the device.
    Resident,
    /// Reuse one upload slot; each visit streams at most `chunk` rows,
    /// optionally shuffled within chunks.
    Streaming { chunk: usize, shuffle: bool },
}

#[derive(Clone, Debug)]
/// Training configuration for one fixed workflow run. Clone the config and
/// keep it stable across a resume: seed, batch, model and order are checked
/// against the checkpoint.
pub struct Config {
    /// Model layout to fit.
    pub model: TrainingModel,
    /// Hidden unit (center) count `H`.
    pub hidden: usize,
    /// Scale applied to nearest-center Gaussian widths before enforcing the minimum.
    pub rbf_width_scale: f32,
    /// Use K-means++ followed by three refinement passes on at most 2,048 training rows.
    pub rbf_kmeans: bool,
    /// Fixed batch size for training and evaluation.
    pub batch: usize,
    /// Optimizer and hyperparameters.
    pub optimizer: Optimizer,
    /// Learning rate; must be finite and positive.
    pub lr: f32,
    /// Seed for initialization and shuffling; must match a resumed run.
    pub seed: u64,
    /// Total epoch budget, including epochs completed before a restart.
    pub epochs: u64,
    /// Early-stop after this many epochs without a validation improvement;
    /// `None` runs the full budget.
    pub patience: Option<u64>,
    /// Data movement mode.
    pub mode: Mode,
    /// Train through the GPU-resident replay path instead of per-step dispatches.
    /// Requires [`Mode::Resident`]: the dataset stays on the device and AdamW bias
    /// correction runs on-device, so SGD is bit-identical to the streaming path
    /// while AdamW matches within floating-point tolerance.
    pub resident_replay: bool,
    /// Limits in bytes for dataset buffers, separate from the fixed training plan.
    pub host_limit: usize,
    pub device_limit: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: TrainingModel::Mlp,
            hidden: 128,
            rbf_width_scale: 1.,
            rbf_kmeans: false,
            batch: 256,
            optimizer: Optimizer::AdamW(AdamW::default()),
            lr: 0.001,
            seed: 0,
            epochs: 20,
            patience: None,
            mode: Mode::Resident,
            resident_replay: false,
            host_limit: usize::MAX,
            device_limit: usize::MAX,
        }
    }
}

#[derive(Clone, Copy, Debug)]
/// Byte estimates for one run, computed before any allocation.
pub struct Memory {
    /// Host bytes for dataset buffers, staging and preprocessing.
    pub host: usize,
    /// Device bytes for dataset buffers.
    pub device: usize,
    /// Device bytes for packed parameters.
    pub parameters: usize,
    /// Device bytes for the gradient workspace.
    pub gradients: usize,
    /// Device bytes for AdamW moments (zero for SGD).
    pub optimizer: usize,
    /// Device bytes for activations and other scratch.
    pub scratch: usize,
    /// Bytes reserved by the staging ring.
    pub staging: usize,
    /// Host bytes for preprocessing (RBF center sampling, shuffles).
    pub preprocessing: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Metrics {
    /// Root mean squared error or mean cross-entropy.
    pub loss: f64,
    /// Fraction of correctly predicted classes; `None` for regression.
    pub accuracy: Option<f64>,
    /// Row-major counts indexed by true class, then predicted class.
    pub confusion: Vec<u64>,
    /// Rows evaluated.
    pub rows: usize,
}

#[derive(Clone, Debug, Default)]
/// One measured epoch: training activity, validation metrics and timings.
pub struct Epoch {
    /// Zero-based epoch index; zero is the initial evaluation.
    pub epoch: u64,
    /// Training updates accepted during this epoch.
    pub updates: u32,
    /// Validation metrics for this epoch.
    pub validation: Metrics,
    /// Host elapsed time for training submissions including completion waits.
    pub compute_seconds: f64,
    /// Vulkan timestamp interval, only collected by `measure` on supported queues.
    pub gpu_seconds: Option<f64>,
    /// Device memory allocations during the measured pass.
    pub allocations: u64,
    /// Compute pipelines created during the measured pass.
    pub pipeline_creations: u64,
    /// Device-wide idle calls (zero in this library).
    pub idle_calls: u64,
    /// Host timeline wait calls during the measured pass, including transfers.
    pub host_waits: u64,
    /// Host time spent in those waits, including the status readback wait.
    pub host_wait_seconds: f64,
    /// Time spent checking final update status; included in training time.
    pub status_seconds: f64,
    /// Compute and transfer command buffers recorded during the measured pass.
    pub command_recordings: u64,
    /// Non-blocking completion polls during the measured pass.
    pub completion_polls: u64,
    /// Upload/download transfer submissions during the measured pass.
    pub transfer_submissions: u64,
    /// Compute submissions during the measured pass.
    pub compute_submissions: u64,
    /// Descriptor set writes during the measured pass.
    pub descriptor_writes: u64,
    /// Bytes pushed with `vkCmdPushConstants` during the measured pass.
    pub push_constant_bytes: u64,
    /// Bytes downloaded during the measured pass.
    pub download_bytes: u64,
    /// Host time spent recording and submitting work.
    pub submission_seconds: f64,
    /// Host time uploading dataset buffers to the device.
    pub upload_seconds: f64,
    /// Bytes uploaded to the device during the measured pass.
    pub upload_bytes: u64,
    /// Host time inside training updates (submission plus waits).
    pub train_seconds: f64,
}

#[derive(Debug)]
/// Outcome of a finished workflow run.
pub struct Report {
    /// Epoch selected by validation (the best checkpoint).
    pub best_epoch: u64,
    /// Last epoch executed, zero-based.
    pub last_epoch: u64,
    /// Test metrics for the best checkpoint; `None` when not requested.
    pub test: Option<Metrics>,
    /// Byte estimates for the run.
    pub memory: Memory,
}

fn data_error(e: impl std::fmt::Display) -> Error {
    Error::Data(e.to_string())
}

const OVERFLOW: Error = Error::ResourceLimit("workflow buffer size overflow");

impl Config {
    fn layout(&self, data: &Dataset) -> Result<(usize, usize)> {
        if !self.rbf_width_scale.is_finite()
            || self.rbf_width_scale <= 0.
            || (self.model == TrainingModel::Mlp && (self.rbf_width_scale != 1. || self.rbf_kmeans))
        {
            return Err(Error::InvalidTraining(
                "RBF options require an RBF model and a finite positive width scale",
            ));
        }
        if self.batch == 0
            || self.hidden == 0
            || self.epochs == 0
            || self.patience == Some(0)
            || !self.lr.is_finite()
            || self.lr <= 0.0
        {
            return Err(Error::InvalidTraining(
                "batch, hidden size, epochs, patience and rate must be positive",
            ));
        }
        if data.counts.contains(&0) || data.features.is_empty() || data.classes.len() == 1 {
            return Err(Error::InvalidTraining(
                "empty partition, missing features or single class",
            ));
        }
        if self.rbf_kmeans && self.hidden > data.counts[0].min(centers::SAMPLE_LIMIT) {
            return Err(Error::InvalidTraining(
                "RBF clustering needs at least one sampled training row per center",
            ));
        }
        if self.epochs > u64::from(u32::MAX) / data.counts[0].div_ceil(self.batch) as u64 {
            return Err(Error::ResourceLimit("epoch budget exceeds update counter"));
        }
        if self.resident_replay && !matches!(self.mode, Mode::Resident) {
            return Err(Error::InvalidTraining(
                "resident replay requires the resident data mode",
            ));
        }
        match self.mode {
            Mode::Resident => {
                let rows = data
                    .counts
                    .iter()
                    .try_fold(0usize, |n, &v| n.checked_add(v))
                    .ok_or(OVERFLOW)?;
                Ok((self.batch, rows))
            }
            Mode::Streaming { chunk: 0, .. } => {
                Err(Error::InvalidTraining("chunk size must be positive"))
            }
            Mode::Streaming { chunk, .. } => {
                // A full upload always ends on a batch boundary, independent of source chunks.
                Ok((chunk, (chunk / self.batch).max(1) * self.batch))
            }
        }
    }

    pub fn estimate(&self, device: &Device, data: &Dataset) -> Result<Memory> {
        let (chunk, rows) = self.layout(data)?;
        let d = data.features.len();
        let o = data.classes.len().max(1);
        let (parameters, gradients, optimizer, scratch) = plan_bytes(
            device,
            self.model,
            self.batch,
            d,
            self.hidden,
            o,
            self.optimizer,
        )?;
        let (staging, device) = Buffers::estimate(device, rows, d, o, o > 1, self.batch)?;
        let mut preprocessing = match self.mode {
            Mode::Streaming { shuffle: true, .. } => data.host_bytes(chunk)?,
            _ => data.host_bytes_for(chunk, Order::Sequential)?,
        };
        if self.rbf_kmeans {
            preprocessing = preprocessing
                .checked_add(centers::estimate(data.counts[0], d, self.hidden).ok_or(OVERFLOW)?)
                .ok_or(OVERFLOW)?;
        }
        let input = d
            .checked_add(1)
            .and_then(|n| n.checked_mul(rows))
            .ok_or(OVERFLOW)?;
        let output = o.checked_mul(self.batch).ok_or(OVERFLOW)?;
        let host = input
            .checked_add(output)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(staging))
            .and_then(|n| n.checked_add(preprocessing))
            .ok_or(OVERFLOW)?;
        if host > self.host_limit || device > self.device_limit {
            return Err(Error::Data(format!(
                "dataset needs {host} host and {device} device bytes; limits are {} and {}. Reduce chunk/batch size or select streaming",
                self.host_limit, self.device_limit
            )));
        }
        Ok(Memory {
            host,
            device,
            parameters,
            gradients,
            optimizer,
            scratch,
            staging,
            preprocessing,
        })
    }

    fn split_id(&self, data: &Dataset) -> u64 {
        let (chunk, shuffle) = match self.mode {
            Mode::Resident => (0, false),
            Mode::Streaming { chunk, shuffle } => (chunk, shuffle),
        };
        let hash = [
            data.split_id,
            chunk as u64,
            u64::from(shuffle),
            self.patience.unwrap_or(0),
        ]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .fold(0xcbf29ce484222325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
        if self.rbf_width_scale == 1. && !self.rbf_kmeans {
            hash
        } else {
            self.rbf_width_scale
                .to_bits()
                .to_le_bytes()
                .into_iter()
                .chain([u8::from(self.rbf_kmeans)])
                .fold(hash, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3))
        }
    }

    fn initialize(&self, device: &Device, data: &Dataset) -> Result<TrainingPlan> {
        let d = data.features.len();
        let o = data.classes.len().max(1);
        let h = self.hidden;
        let mut p = vec![0.; d * h];
        if self.model == TrainingModel::Mlp {
            initialization::hidden(&mut p, d, self.seed);
            p.resize((d + 1) * h, 0.);
        } else {
            if self.rbf_kmeans {
                let ids = centers::picks(data.counts[0], Rng(self.seed ^ 0x32bc3342));
                let mut sample = Vec::with_capacity(ids.len() * d);
                let mut ordinal = 0;
                let mut next = 0;
                data.visit(
                    Split::Train,
                    self.layout(data)?.0,
                    Order::Sequential,
                    |_, x, _| {
                        if ids.get(next) == Some(&ordinal) {
                            sample.extend_from_slice(x);
                            next += 1;
                        }
                        ordinal += 1;
                        Ok(())
                    },
                )?;
                if next != ids.len() {
                    return Err(Error::Data(
                        "not enough training rows for RBF initialization".into(),
                    ));
                }
                p = centers::cluster(&sample, d, h, Rng(self.seed ^ 0xf6948512))?;
            } else {
                // Sample with replacement without retaining the training split on the host.
                let mut rng = Rng(self.seed ^ 0x32bc3342);
                let mut picks: Vec<_> = (0..h).map(|i| (rng.index(data.counts[0]), i)).collect();
                picks.sort_unstable();
                let mut picks = picks.into_iter().peekable();
                let mut row = 0;
                data.visit(
                    Split::Train,
                    self.layout(data)?.0,
                    Order::Sequential,
                    |_, x, _| {
                        while let Some((_, i)) = picks.next_if(|&(r, _)| r == row) {
                            p[i * d..(i + 1) * d].copy_from_slice(x);
                        }
                        row += 1;
                        Ok(())
                    },
                )?;
            }
            p.extend(initialization::widths(
                &p,
                d,
                0.1,
                (self.model == TrainingModel::TrainableRbf).then_some(crate::WIDTH_FLOOR),
                self.rbf_width_scale,
            ));
        }
        initialization::head(&mut p, h, o, self.seed);
        TrainingPlan::with_options(
            device,
            self.model,
            self.batch,
            d,
            h,
            o,
            &p,
            if o > 1 { Loss::CrossEntropy } else { Loss::Mse },
            self.optimizer,
        )
    }

    fn validate_checkpoint(&self, data: &Dataset, saved: &Checkpoint) -> Result<()> {
        self.validate_snapshot(data, saved, WORKFLOW_ORDER, 0)
    }

    fn validate_snapshot(&self, data: &Dataset, saved: &Checkpoint, order: u32, inherited: u32) -> Result<()> {
        let state = &saved.state;
        let target_ok = match &saved.target {
            Target::Classification { classes } => *classes == data.classes,
            Target::Regression { means, scales } => {
                data.classes.is_empty() && means == &[0.] && scales == &[1.]
            }
        };
        if saved.shuffle_version != order
            || saved.dataset_checksum != data.fingerprint
            || saved.split_id != self.split_id(data)
            || saved.seed != self.seed
            || saved.learning_rate != self.lr
            || saved.features != data.features
            || !target_ok
            || saved
                .input_means
                .iter()
                .copied()
                .ne(data.means.iter().copied().map(f64::from))
            || saved
                .input_scales
                .iter()
                .copied()
                .ne(data.scales.iter().copied().map(f64::from))
            || state.batch_size != self.batch
            || state.hidden != self.hidden
            || state.model != self.model
            || state.optimizer != self.optimizer
            || saved.next_epoch - 1 > self.epochs
            || (saved.next_epoch - 1)
                .checked_mul(data.counts[0].div_ceil(self.batch) as u64)
                .and_then(|n| n.checked_add(u64::from(inherited)))
                != Some(u64::from(state.updates))
        {
            return Err(Error::InvalidTraining(
                "checkpoint does not match dataset, order, epoch budget or model settings",
            ));
        }
        Ok(())
    }

    fn snapshot(
        &self,
        data: &Dataset,
        state: TrainingState,
        epoch: u64,
        best: Best,
        order: u32,
    ) -> Checkpoint {
        Checkpoint {
            state,
            features: data.features.clone(),
            input_means: data.means.iter().copied().map(f64::from).collect(),
            input_scales: data.scales.iter().copied().map(f64::from).collect(),
            target: if data.classes.is_empty() {
                Target::Regression {
                    means: vec![0.],
                    scales: vec![1.],
                }
            } else {
                Target::Classification {
                    classes: data.classes.clone(),
                }
            },
            seed: self.seed,
            next_epoch: epoch + 1,
            dataset_checksum: data.fingerprint,
            split_id: self.split_id(data),
            shuffle_version: order,
            learning_rate: self.lr,
            best,
        }
    }

    fn save(
        &self,
        data: &Dataset,
        plan: &TrainingPlan,
        dir: &Path,
        epoch: u64,
        best: Best,
    ) -> Result<()> {
        let snapshot = self.snapshot(data, plan.state()?, epoch, best, WORKFLOW_ORDER);
        if best.epoch == epoch {
            checkpoint::save(dir.join(format!("best-{epoch}.vkt")), &snapshot)
                .map_err(data_error)?;
        }
        checkpoint::save(dir.join("latest.vkt"), &snapshot).map_err(data_error)
    }

    /// Save at epoch boundaries. `progress` runs after the epoch checkpoint is durable.
    pub fn fit(
        &self,
        device: &Device,
        data: &Dataset,
        dir: &Path,
        resume: bool,
        score_test: bool,
        mut progress: impl FnMut(&Epoch) -> Result<()>,
    ) -> Result<Report> {
        let memory = self.estimate(device, data)?;
        let latest = dir.join("latest.vkt");
        let best_path = |e: u64| dir.join(format!("best-{e}.vkt"));
        let (mut plan, mut next, mut best) = if resume {
            let s = checkpoint::load(&latest).map_err(data_error)?;
            self.validate_checkpoint(data, &s)?;
            let chosen = checkpoint::load(best_path(s.best.epoch)).map_err(data_error)?;
            self.verify_best(data, &chosen, s.best)?;
            (
                TrainingPlan::from_state(device, &s.state)?,
                s.next_epoch,
                s.best,
            )
        } else {
            if latest.try_exists().map_err(data_error)? {
                return Err(Error::InvalidTraining(
                    "latest.vkt exists; resume or use a fresh directory",
                ));
            }
            fs::create_dir_all(dir).map_err(data_error)?;
            (
                self.initialize(device, data)?,
                0,
                Best {
                    score: f64::INFINITY,
                    epoch: 0,
                },
            )
        };
        let mut session = Session::new(self, device, data, memory)?;
        // Resident replay trains a whole epoch on-device through one bound partition
        // and exports a checkpoint state per epoch. It needs the full dataset on the
        // device, so it is only valid in `Mode::Resident` (enforced by `layout`). The
        // loss follows the dataset task; the target tensor is whichever slot `Buffers`
        // populated, so the same binding serves regression and classification.
        let mut run = if self.resident_replay {
            let initial = plan.state()?;
            let target = session
                .buffers
                .y
                .as_ref()
                .or_else(|| session.buffers.labels.as_ref().map(|l| &l.tensor))
                .expect("a slot has one target tensor");
            Some(ResidentTraining::bind(
                device,
                &initial,
                &session.buffers.x,
                target,
                0..data.counts[0],
                self.lr,
            )?)
        } else {
            None
        };
        let updates = data.counts[0].div_ceil(self.batch) as u32;
        while next <= self.epochs
            && !self
                .patience
                .is_some_and(|n| next.saturating_sub(1) - best.epoch >= n)
        {
            let mut row = if next == 0 {
                Epoch::default()
            } else if let Some(run) = run.as_mut() {
                let now = Instant::now();
                let mut done = 0u32;
                while done < updates {
                    let chunk = (updates - done).min(ResidentTraining::MAX_WINDOW);
                    run.prepare_steps(chunk)?;
                    run.submit_steps(chunk)?.wait()?;
                    done += chunk;
                }
                let state = run.training_state()?;
                plan = TrainingPlan::from_state(device, &state)?;
                let mut row = Epoch {
                    epoch: next,
                    updates: state.updates,
                    ..Epoch::default()
                };
                row.train_seconds = now.elapsed().as_secs_f64();
                row
            } else {
                session.train(&mut plan, next, self.lr, None)?
            };
            row.validation = session.evaluate(&plan, Split::Validation)?;
            let previous = best.epoch;
            if row.validation.loss < best.score {
                best = Best {
                    score: row.validation.loss,
                    epoch: next,
                };
            }
            self.save(data, &plan, dir, next, best)?;
            if best.epoch != previous {
                fs::remove_file(best_path(previous)).map_err(data_error)?;
            }
            progress(&row)?;
            next += 1;
        }
        drop(plan);
        let test = if score_test {
            let s = checkpoint::load(best_path(best.epoch)).map_err(data_error)?;
            self.verify_best(data, &s, best)?;
            Some(session.evaluate(&TrainingPlan::from_state(device, &s.state)?, Split::Test)?)
        } else {
            None
        };
        Ok(Report {
            best_epoch: best.epoch,
            last_epoch: next - 1,
            test,
            memory,
        })
    }

    fn verify_best(&self, data: &Dataset, s: &Checkpoint, best: Best) -> Result<()> {
        self.validate_checkpoint(data, s)?;
        if s.next_epoch != best.epoch + 1
            || s.best.epoch != best.epoch
            || s.best.score != best.score
        {
            return Err(Error::InvalidTraining("inconsistent best checkpoint"));
        }
        Ok(())
    }

    /// Evaluate a saved M4 run on its original partition without a training update.
    pub fn evaluate(
        &self,
        device: &Device,
        data: &Dataset,
        path: &Path,
        split: Split,
    ) -> Result<Metrics> {
        let memory = self.estimate(device, data)?;
        let saved = checkpoint::load(path).map_err(data_error)?;
        self.validate_checkpoint(data, &saved)?;
        let plan = TrainingPlan::from_state(device, &saved.state)?;
        Session::new(self, device, data, memory)?.evaluate(&plan, split)
    }

    /// Warm up, then time one pass from the initial state. Pass counters include
    /// the final status check, but exclude setup, warm-up and state restoration.
    pub fn measure(&self, device: &Device, data: &Dataset, warmup: usize) -> Result<Epoch> {
        let memory = self.estimate(device, data)?;
        let mut session = Session::new(self, device, data, memory)?;
        let mut plan = self.initialize(device, data)?;
        let initial = plan.state()?;
        if warmup > 0 {
            session.train(&mut plan, 1, self.lr, Some(warmup))?;
            drop(plan);
            plan = TrainingPlan::from_state(device, &initial)?;
        }
        plan.enable_timing()?;
        let before = device.counters();
        let mut row = session.train(&mut plan, 1, self.lr, None)?;
        let after = device.counters();
        row.allocations = after.device_memory_allocations - before.device_memory_allocations;
        row.pipeline_creations = after.pipeline_creations - before.pipeline_creations;
        row.idle_calls = after.device_idle_calls - before.device_idle_calls;
        row.host_waits = after.host_waits - before.host_waits;
        row.host_wait_seconds = (after.host_wait_ns - before.host_wait_ns) as f64 * 1e-9;
        row.command_recordings = after.command_recordings - before.command_recordings;
        row.completion_polls = after.completion_polls - before.completion_polls;
        row.transfer_submissions = after.transfer_submissions - before.transfer_submissions;
        row.compute_submissions = after.compute_submissions - before.compute_submissions;
        row.descriptor_writes = after.descriptor_writes - before.descriptor_writes;
        row.push_constant_bytes = after.push_constant_bytes - before.push_constant_bytes;
        row.upload_bytes = after.uploaded_tensor_bytes - before.uploaded_tensor_bytes;
        row.download_bytes = after.downloaded_tensor_bytes - before.downloaded_tensor_bytes;
        Ok(row)
    }
}
