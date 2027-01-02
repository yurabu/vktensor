//! Portable, versioned snapshots of completed training state and workflow metadata.
//!
//! # Version 1 disk layout
//!
//! All integers and IEEE-754 floats are little-endian. There is no padding.
//! The file consists of `b"VKTCKPT\0"`, a `u32` version (`1`), a `u64` state
//! byte length, a `u64` metadata byte length, the two sections in that order,
//! and a `u32` IEEE CRC-32 of all preceding bytes. The checksum detects
//! accidental corruption, not malicious tampering. Extra bytes are invalid.
//!
//! **State section**, in order:
//! - `u32` model (0 = MLP, 1 = fixed RBF, 2 = trainable RBF).
//! - Four `u64`s: batch size, inputs (`D`), hidden units (`H`), outputs (`O`).
//! - `u32` loss (0 = MSE, 1 = cross-entropy) and `u32` optimizer (0 = SGD,
//!   1 = AdamW). AdamW only: four `f32`s, beta1, beta2, epsilon, decay.
//! - `u32` accepted update count.
//! - Three vectors: parameters, first moments, second moments. Each is
//!   encoded as a `u64` element count followed by that many `f32`s.
//!
//! Matrices are row-major. MLP packs hidden weights `[D,H]` then bias `[H]`;
//! both RBFs instead pack centers `[H,D]` then widths `[H]`. All models then
//! pack head weights `[H,O]` and bias `[O]`. Fixed widths are effective
//! sigmas; trainable widths are raw and represent `softplus(raw) + 1e-4_f32`.
//! Fixed centers and widths are serialized but have no moment slots. SGD
//! has no moments; AdamW moment vectors follow trainable parameter order.
//!
//! **Metadata section**, in order:
//! - Ordered feature-name vector, input means vector, input scales vector.
//! - `u32` target kind: 0 = regression followed by target means and scales
//!   vectors; 1 = classification followed by ordered class-name vector.
//!   Means and scales vectors use a `u64` count and `f64` elements; normalization
//!   is `(value - mean) / scale`. Name vectors use a `u64` count; each name
//!   is a `u64` byte length and that many UTF-8 bytes.
//! - Four `u64`s: run seed, next epoch, dataset checksum, split identity.
//! - `u32` shuffle version, `f32` learning rate, `f64` best validation score,
//!   and `u64` best epoch. Epoch zero is the initial evaluation, so the first
//!   next epoch is one. The best prediction checkpoint is a separate file.
//!
//! Shuffle version 1 uses the M2 cyclic order over an already shuffled
//! training split. For epoch `e`, initialize SplitMix64 with
//! `seed.wrapping_add(e.wrapping_mul(0xda942042e4dd58b5))`. Sample the start
//! in `0..rows`, then sample the stride in `1..=max_stride` until it is
//! coprime to `rows`, where
//! `max_stride = max(1, min(rows - 1, (u32::MAX - (rows - 1)) / batch_size))`.
//! Sample a zero-based value with bound `n` by rejecting RNG outputs below
//! `(-n mod 2^64) % n` and taking the first remaining output modulo `n`.
//! Visit rows by `(start + offset * stride) % rows`, masking the final
//! batch's tail. Dataset and split identities are workflow-supplied; the
//! caller must compare them against its dataset and split before resuming.
//!
//! Order version 4 is reserved for the M4 workflow. Its split identity
//! binds the source split to the mode, chunk size, shuffle policy and
//! patience. The patience counter is `next_epoch - 1 - best.epoch`.

use crate::{AdamW, Loss, Optimizer, Shape, TrainingModel, TrainingState};
use std::{
    collections::HashSet,
    error, fmt, fs,
    io::{self, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const MAGIC: [u8; 8] = *b"VKTCKPT\0";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 28;
const TRAILER_BYTES: usize = 4;

/// Shuffle algorithm supported by this checkpoint version.
pub const SHUFFLE_VERSION: u32 = 1;
pub(crate) const WORKFLOW_ORDER: u32 = 4;
pub(crate) const ADAPTIVE_ORDER: u32 = 5;

/// Output preprocessing in the model's output order.
#[derive(Clone, Debug)]
pub enum Target {
    /// Regression: decode each output with `value * scale + mean`.
    Regression {
        /// Per-output means recorded at save time.
        means: Vec<f64>,
        /// Per-output scales (positive).
        scales: Vec<f64>,
    },
    /// Classification: output columns correspond to these classes, in order.
    Classification {
        /// Ordered class names, one per output column.
        classes: Vec<String>,
    },
}

/// Validation selection recorded in the continuation checkpoint.
#[derive(Clone, Copy, Debug)]
pub struct Best {
    /// Best validation score (lower is better: MSE/RMSE or cross-entropy).
    pub score: f64,
    /// Epoch that produced `score`.
    pub epoch: u64,
}

/// Complete host-side state for prediction or epoch-boundary continuation.
#[derive(Debug)]
pub struct Checkpoint {
    /// Training state: model, dimensions, parameters, moments, update count.
    pub state: TrainingState,
    /// Ordered feature names, matching `state.inputs`.
    pub features: Vec<String>,
    /// Per-feature input means; normalization is `(value - mean) / scale`.
    pub input_means: Vec<f64>,
    /// Per-feature input scales (positive).
    pub input_scales: Vec<f64>,
    /// Target preprocessing.
    pub target: Target,
    /// Run seed used for initialization and shuffling.
    pub seed: u64,
    /// Next epoch to run (completed epochs plus one).
    pub next_epoch: u64,
    /// Fingerprint of the dataset the run used.
    pub dataset_checksum: u64,
    /// Identity of the split/mode/chunk/shuffle/patience configuration.
    pub split_id: u64,
    /// Shuffle algorithm version (see module docs).
    pub shuffle_version: u32,
    /// Learning rate used by the run.
    pub learning_rate: f32,
    /// Best validation selection so far.
    pub best: Best,
}

/// Parameters and preprocessing without optimizer state.
#[derive(Debug)]
pub struct InferenceCheckpoint {
    /// Model layout.
    pub model: TrainingModel,
    /// Batch size the plan was compiled for.
    pub batch_size: usize,
    /// Feature count `D`.
    pub inputs: usize,
    /// Hidden unit (center) count `H`.
    pub hidden: usize,
    /// Output count `O`.
    pub outputs: usize,
    /// Packed parameters in the layout described in the module docs.
    pub parameters: Vec<f32>,
    /// Ordered feature names, matching `inputs`.
    pub features: Vec<String>,
    /// Per-feature input means.
    pub input_means: Vec<f64>,
    /// Per-feature input scales (positive).
    pub input_scales: Vec<f64>,
    /// Target preprocessing.
    pub target: Target,
}

#[derive(Debug)]
pub enum CheckpointError {
    /// Filesystem error reading or writing the file.
    Io(io::Error),
    /// The file declares a checkpoint version this library does not read.
    UnsupportedVersion(u32),
    /// The trailing CRC-32 does not match the file contents.
    ChecksumMismatch,
    /// The file is truncated or a field is structurally invalid.
    InvalidFormat(&'static str),
    /// The file decodes but the embedded training state fails validation.
    InvalidState(crate::Error),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "checkpoint I/O: {error}"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported checkpoint version {version}")
            }
            Self::ChecksumMismatch => f.write_str("checkpoint checksum mismatch"),
            Self::InvalidFormat(message) => write!(f, "invalid checkpoint: {message}"),
            Self::InvalidState(error) => write!(f, "invalid checkpoint training state: {error}"),
        }
    }
}

impl error::Error for CheckpointError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::InvalidState(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for CheckpointError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

type Result<T> = std::result::Result<T, CheckpointError>;

const LENGTH_OVERFLOW: CheckpointError = CheckpointError::InvalidFormat("size overflows");

fn checked_sum(sizes: &[usize]) -> Result<usize> {
    sizes.iter().try_fold(0usize, |total, size| {
        total.checked_add(*size).ok_or(LENGTH_OVERFLOW)
    })
}

fn bytes_for(count: usize, element_bytes: usize) -> Result<usize> {
    count.checked_mul(element_bytes).ok_or(LENGTH_OVERFLOW)
}

fn with_capacity<T>(count: usize) -> Result<Vec<T>> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(count)
        .map_err(|_| CheckpointError::InvalidFormat("section too large to allocate"))?;
    Ok(vec)
}

fn names_valid(names: &[String], count: usize) -> bool {
    if names.len() != count {
        return false;
    }
    let mut seen = HashSet::new();
    names
        .iter()
        .all(|name| !name.is_empty() && seen.insert(name.as_str()))
}

fn transform_valid(means: &[f64], scales: &[f64], count: usize) -> bool {
    means.len() == count
        && scales.len() == count
        && means.iter().all(|value| value.is_finite())
        && scales.iter().all(|value| value.is_finite() && *value > 0.0)
}

impl Checkpoint {
    /// Validate the state and metadata without a device or dataset.
    pub fn validate(&self) -> Result<()> {
        self.state
            .validate()
            .map_err(CheckpointError::InvalidState)?;
        self.validate_metadata()
    }

    fn validate_metadata(&self) -> Result<()> {
        if !names_valid(&self.features, self.state.inputs)
            || !transform_valid(&self.input_means, &self.input_scales, self.state.inputs)
        {
            return Err(CheckpointError::InvalidFormat(
                "invalid feature preprocessing",
            ));
        }
        let target_valid = match (&self.target, self.state.loss) {
            (Target::Regression { means, scales }, Loss::Mse) => {
                transform_valid(means, scales, self.state.outputs)
            }
            (Target::Classification { classes }, Loss::CrossEntropy) => {
                names_valid(classes, self.state.outputs)
            }
            _ => false,
        };
        if !target_valid {
            return Err(CheckpointError::InvalidFormat(
                "invalid or incompatible target preprocessing",
            ));
        }
        if !matches!(self.shuffle_version, SHUFFLE_VERSION | WORKFLOW_ORDER | ADAPTIVE_ORDER)
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || !self.best.score.is_finite()
            || self.best.score < 0.0
            || self.best.epoch >= self.next_epoch
        {
            return Err(CheckpointError::InvalidFormat(
                "invalid continuation metadata",
            ));
        }
        Ok(())
    }
}

fn float_vec_size(count: usize, width: usize) -> Result<usize> {
    checked_sum(&[8, bytes_for(count, width)?])
}

fn names_size(names: &[String]) -> Result<usize> {
    names
        .iter()
        .try_fold(8, |size, name| checked_sum(&[size, 8, name.len()]))
}

fn section_sizes(checkpoint: &Checkpoint) -> Result<(usize, usize)> {
    let state = &checkpoint.state;
    let optimizer_bytes = if matches!(state.optimizer, Optimizer::AdamW(_)) {
        16
    } else {
        0
    };
    let state_bytes = checked_sum(&[
        48,
        optimizer_bytes,
        float_vec_size(state.parameters.len(), 4)?,
        float_vec_size(state.first_moments.len(), 4)?,
        float_vec_size(state.second_moments.len(), 4)?,
    ])?;
    let target_bytes = match &checkpoint.target {
        Target::Regression { means, scales } => checked_sum(&[
            float_vec_size(means.len(), 8)?,
            float_vec_size(scales.len(), 8)?,
        ])?,
        Target::Classification { classes } => names_size(classes)?,
    };
    let metadata_bytes = checked_sum(&[
        names_size(&checkpoint.features)?,
        float_vec_size(checkpoint.input_means.len(), 8)?,
        float_vec_size(checkpoint.input_scales.len(), 8)?,
        4,
        target_bytes,
        56,
    ])?;
    Ok((state_bytes, metadata_bytes))
}

pub(crate) struct Crc32(u32);

impl Crc32 {
    pub(crate) fn new() -> Self {
        Self(u32::MAX)
    }

    pub(crate) fn update(&mut self, bytes: &[u8]) {
        const TABLE: [u32; 256] = {
            let mut table = [0; 256];
            let mut i = 0;
            while i < 256 {
                let mut value = i as u32;
                let mut bit = 0;
                while bit < 8 {
                    value = if value & 1 == 0 {
                        value >> 1
                    } else {
                        (value >> 1) ^ 0xedb8_8320
                    };
                    bit += 1;
                }
                table[i] = value;
                i += 1;
            }
            table
        };
        for &byte in bytes {
            self.0 = TABLE[((self.0 as u8) ^ byte) as usize] ^ (self.0 >> 8);
        }
    }

    pub(crate) fn finish(self) -> u32 {
        !self.0
    }
}

struct Encoder<W> {
    writer: W,
    checksum: Crc32,
}

impl<W: Write> Encoder<W> {
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        self.writer.write_all(bytes)?;
        self.checksum.update(bytes);
        Ok(())
    }

    fn u32(&mut self, value: u32) -> Result<()> {
        self.put(&value.to_le_bytes())
    }

    fn u64(&mut self, value: u64) -> Result<()> {
        self.put(&value.to_le_bytes())
    }

    fn f32s(&mut self, values: &[f32]) -> Result<()> {
        self.u64(values.len() as u64)?;
        for value in values {
            self.put(&value.to_le_bytes())?;
        }
        Ok(())
    }

    fn f64s(&mut self, values: &[f64]) -> Result<()> {
        self.u64(values.len() as u64)?;
        for value in values {
            self.put(&value.to_le_bytes())?;
        }
        Ok(())
    }

    fn names(&mut self, names: &[String]) -> Result<()> {
        self.u64(names.len() as u64)?;
        for name in names {
            self.u64(name.len() as u64)?;
            self.put(name.as_bytes())?;
        }
        Ok(())
    }
}

fn write_checkpoint(
    writer: impl Write,
    checkpoint: &Checkpoint,
    (state_bytes, metadata_bytes): (usize, usize),
) -> Result<()> {
    let mut enc = Encoder {
        writer,
        checksum: Crc32::new(),
    };
    enc.put(&MAGIC)?;
    enc.u32(VERSION)?;
    enc.u64(state_bytes as u64)?;
    enc.u64(metadata_bytes as u64)?;
    let state = &checkpoint.state;
    enc.u32(match state.model {
        TrainingModel::Mlp => 0,
        TrainingModel::FixedRbf => 1,
        TrainingModel::TrainableRbf => 2,
    })?;
    for dim in [state.batch_size, state.inputs, state.hidden, state.outputs] {
        enc.u64(dim as u64)?;
    }
    enc.u32(match state.loss {
        Loss::Mse => 0,
        Loss::CrossEntropy => 1,
    })?;
    match state.optimizer {
        Optimizer::Sgd => enc.u32(0)?,
        Optimizer::AdamW(options) => {
            enc.u32(1)?;
            for value in [options.beta1, options.beta2, options.epsilon, options.decay] {
                enc.put(&value.to_le_bytes())?;
            }
        }
    }
    enc.u32(state.updates)?;
    enc.f32s(&state.parameters)?;
    enc.f32s(&state.first_moments)?;
    enc.f32s(&state.second_moments)?;
    enc.names(&checkpoint.features)?;
    enc.f64s(&checkpoint.input_means)?;
    enc.f64s(&checkpoint.input_scales)?;
    match &checkpoint.target {
        Target::Regression { means, scales } => {
            enc.u32(0)?;
            enc.f64s(means)?;
            enc.f64s(scales)?;
        }
        Target::Classification { classes } => {
            enc.u32(1)?;
            enc.names(classes)?;
        }
    }
    enc.u64(checkpoint.seed)?;
    enc.u64(checkpoint.next_epoch)?;
    enc.u64(checkpoint.dataset_checksum)?;
    enc.u64(checkpoint.split_id)?;
    enc.u32(checkpoint.shuffle_version)?;
    enc.put(&checkpoint.learning_rate.to_le_bytes())?;
    enc.put(&checkpoint.best.score.to_le_bytes())?;
    enc.u64(checkpoint.best.epoch)?;
    enc.writer.write_all(&enc.checksum.finish().to_le_bytes())?;
    enc.writer.flush()?;
    Ok(())
}

/// Encode a validated checkpoint as a complete versioned file.
pub fn encode(checkpoint: &Checkpoint) -> Result<Vec<u8>> {
    checkpoint.validate()?;
    let sections = section_sizes(checkpoint)?;
    let mut bytes = with_capacity(checked_sum(&[
        HEADER_BYTES,
        sections.0,
        sections.1,
        TRAILER_BYTES,
    ])?)?;
    write_checkpoint(&mut bytes, checkpoint, sections)?;
    Ok(bytes)
}

fn read_exact(mut reader: impl Read, bytes: &mut [u8]) -> Result<()> {
    reader.read_exact(bytes).map_err(|error| {
        if error.kind() == io::ErrorKind::UnexpectedEof {
            CheckpointError::InvalidFormat("truncated file")
        } else {
            error.into()
        }
    })
}

struct Section<'a, R> {
    reader: &'a mut R,
    checksum: &'a mut Crc32,
    remaining: usize,
}

impl<R: Read> Section<'_, R> {
    fn check(&self, bytes: usize) -> Result<()> {
        if bytes > self.remaining {
            return Err(CheckpointError::InvalidFormat(
                "value exceeds section length",
            ));
        }
        Ok(())
    }

    fn read(&mut self, bytes: &mut [u8]) -> Result<()> {
        self.check(bytes.len())?;
        read_exact(&mut self.reader, bytes)?;
        self.checksum.update(bytes);
        self.remaining -= bytes.len();
        Ok(())
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut bytes = [0; N];
        self.read(&mut bytes)?;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn size(&mut self) -> Result<usize> {
        self.u64()?.try_into().map_err(|_| LENGTH_OVERFLOW)
    }

    fn count(&mut self, expected: usize, width: usize) -> Result<usize> {
        let count = self.size()?;
        if count != expected {
            return Err(CheckpointError::InvalidFormat("incompatible vector length"));
        }
        self.check(bytes_for(count, width)?)?;
        Ok(count)
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.array()?))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.array()?))
    }

    fn floats32(
        &mut self,
        count: usize,
        retain: bool,
        nonnegative: bool,
        require_zero: bool,
    ) -> Result<Vec<f32>> {
        let count = self.count(count, 4)?;
        let mut values = with_capacity(if retain { count } else { 0 })?;
        for _ in 0..count {
            let value = self.f32()?;
            if !value.is_finite() || (nonnegative && value < 0.0) || (require_zero && value != 0.0)
            {
                return Err(CheckpointError::InvalidFormat(
                    "invalid parameter or moment",
                ));
            }
            if retain {
                values.push(value);
            }
        }
        Ok(values)
    }

    fn floats64(&mut self, count: usize) -> Result<Vec<f64>> {
        let count = self.count(count, 8)?;
        let mut values = with_capacity(count)?;
        for _ in 0..count {
            values.push(self.f64()?);
        }
        Ok(values)
    }

    fn names(&mut self, count: usize) -> Result<Vec<String>> {
        let count = self.count(count, 8)?;
        let mut names = with_capacity(count)?;
        for _ in 0..count {
            let bytes = self.size()?;
            self.check(bytes)?;
            let mut name = with_capacity(bytes)?;
            name.resize(bytes, 0);
            self.read(&mut name)?;
            names.push(
                String::from_utf8(name)
                    .map_err(|_| CheckpointError::InvalidFormat("name is not UTF-8"))?,
            );
        }
        Ok(names)
    }

    fn finish(self) -> Result<()> {
        if self.remaining != 0 {
            return Err(CheckpointError::InvalidFormat("extra bytes in section"));
        }
        Ok(())
    }
}

fn read_state(section: &mut Section<'_, impl Read>, moments: bool) -> Result<TrainingState> {
    let model = match section.u32()? {
        0 => TrainingModel::Mlp,
        1 => TrainingModel::FixedRbf,
        2 => TrainingModel::TrainableRbf,
        _ => return Err(CheckpointError::InvalidFormat("unknown model")),
    };
    let batch_size = section.size()?;
    let inputs = section.size()?;
    let hidden = section.size()?;
    let outputs = section.size()?;
    let loss = match section.u32()? {
        0 => Loss::Mse,
        1 => Loss::CrossEntropy,
        _ => return Err(CheckpointError::InvalidFormat("unknown loss")),
    };
    let optimizer = match section.u32()? {
        0 => Optimizer::Sgd,
        1 => {
            let options = AdamW {
                beta1: section.f32()?,
                beta2: section.f32()?,
                epsilon: section.f32()?,
                decay: section.f32()?,
            };
            if !(0.0..1.0).contains(&options.beta1)
                || !(0.0..1.0).contains(&options.beta2)
                || !options.epsilon.is_finite()
                || options.epsilon <= 0.0
                || !options.decay.is_finite()
                || options.decay < 0.0
            {
                return Err(CheckpointError::InvalidFormat(
                    "invalid AdamW hyperparameters",
                ));
            }
            Optimizer::AdamW(options)
        }
        _ => return Err(CheckpointError::InvalidFormat("unknown optimizer")),
    };
    let updates = section.u32()?;
    let shape = |dims: &[usize]| Shape::new(dims).map_err(CheckpointError::InvalidState);
    shape(&[batch_size, inputs])?;
    shape(&[batch_size, hidden])?;
    shape(&[batch_size, outputs])?;
    let prefix = checked_sum(&[shape(&[inputs, hidden])?.len(), hidden])?;
    let head = checked_sum(&[shape(&[hidden, outputs])?.len(), outputs])?;
    let parameter_count = checked_sum(&[prefix, head])?;
    shape(&[parameter_count])?;
    let moment_count = match optimizer {
        Optimizer::Sgd => 0,
        Optimizer::AdamW(_) if model == TrainingModel::FixedRbf => head,
        Optimizer::AdamW(_) => parameter_count,
    };
    let parameters = section.floats32(parameter_count, true, false, false)?;
    let first_moments = section.floats32(moment_count, moments, false, updates == 0)?;
    let second_moments = section.floats32(moment_count, moments, true, updates == 0)?;
    let state = TrainingState {
        model,
        batch_size,
        inputs,
        hidden,
        outputs,
        loss,
        optimizer: if moments { optimizer } else { Optimizer::Sgd },
        parameters,
        first_moments,
        second_moments,
        updates,
    };
    Ok(state)
}

fn read_metadata(section: &mut Section<'_, impl Read>, state: TrainingState) -> Result<Checkpoint> {
    let features = section.names(state.inputs)?;
    let input_means = section.floats64(state.inputs)?;
    let input_scales = section.floats64(state.inputs)?;
    let target = match section.u32()? {
        0 => Target::Regression {
            means: section.floats64(state.outputs)?,
            scales: section.floats64(state.outputs)?,
        },
        1 => Target::Classification {
            classes: section.names(state.outputs)?,
        },
        _ => return Err(CheckpointError::InvalidFormat("unknown target kind")),
    };
    Ok(Checkpoint {
        state,
        features,
        input_means,
        input_scales,
        target,
        seed: section.u64()?,
        next_epoch: section.u64()?,
        dataset_checksum: section.u64()?,
        split_id: section.u64()?,
        shuffle_version: section.u32()?,
        learning_rate: section.f32()?,
        best: Best {
            score: section.f64()?,
            epoch: section.u64()?,
        },
    })
}

fn read_checkpoint(mut reader: impl Read, len: usize, moments: bool) -> Result<Checkpoint> {
    let mut checksum = Crc32::new();
    let mut header = Section {
        reader: &mut reader,
        checksum: &mut checksum,
        remaining: HEADER_BYTES,
    };
    if header.array::<8>()? != MAGIC {
        return Err(CheckpointError::InvalidFormat("incorrect magic"));
    }
    let version = header.u32()?;
    if version != VERSION {
        return Err(CheckpointError::UnsupportedVersion(version));
    }
    let state_bytes = header.size()?;
    let metadata_bytes = header.size()?;
    if checked_sum(&[HEADER_BYTES, state_bytes, metadata_bytes, TRAILER_BYTES])? != len {
        return Err(CheckpointError::InvalidFormat(
            "file length does not match section lengths",
        ));
    }
    let mut state = Section {
        reader: &mut reader,
        checksum: &mut checksum,
        remaining: state_bytes,
    };
    let decoded = read_state(&mut state, moments)?;
    state.finish()?;
    let mut metadata = Section {
        reader: &mut reader,
        checksum: &mut checksum,
        remaining: metadata_bytes,
    };
    let checkpoint = read_metadata(&mut metadata, decoded)?;
    metadata.finish()?;
    let mut trailer = [0; TRAILER_BYTES];
    read_exact(&mut reader, &mut trailer)?;
    if u32::from_le_bytes(trailer) != checksum.finish() {
        return Err(CheckpointError::ChecksumMismatch);
    }
    if reader.read(&mut [0])? != 0 {
        return Err(CheckpointError::InvalidFormat("extra bytes after checksum"));
    }
    checkpoint.validate()?;
    Ok(checkpoint)
}

/// Decode and validate a complete checkpoint without constructing a plan.
pub fn decode(bytes: &[u8]) -> Result<Checkpoint> {
    read_checkpoint(bytes, bytes.len(), true)
}

fn read_file(path: &Path, moments: bool) -> Result<Checkpoint> {
    let file = fs::File::open(path)?;
    let len = file
        .metadata()?
        .len()
        .try_into()
        .map_err(|_| LENGTH_OVERFLOW)?;
    read_checkpoint(BufReader::new(file), len, moments)
}

/// Load and validate a complete training checkpoint.
pub fn load(path: impl AsRef<Path>) -> Result<Checkpoint> {
    read_file(path.as_ref(), true)
}

/// Load parameters and preprocessing. Optimizer bytes are checked but not stored.
pub fn load_for_inference(path: impl AsRef<Path>) -> Result<InferenceCheckpoint> {
    let checkpoint = read_file(path.as_ref(), false)?;
    let state = checkpoint.state;
    Ok(InferenceCheckpoint {
        model: state.model,
        batch_size: state.batch_size,
        inputs: state.inputs,
        hidden: state.hidden,
        outputs: state.outputs,
        parameters: state.parameters,
        features: checkpoint.features,
        input_means: checkpoint.input_means,
        input_scales: checkpoint.input_scales,
        target: checkpoint.target,
    })
}

static TEMP_ID: AtomicU64 = AtomicU64::new(0);

fn create_temp(path: &Path) -> Result<(PathBuf, fs::File)> {
    let directory = path.parent().unwrap_or_else(|| Path::new(""));
    let pid = std::process::id();
    for _ in 0..128 {
        let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let temporary = directory.join(format!(".vktensor-checkpoint-{pid}-{id}.tmp"));
        if temporary
            .file_name()
            .zip(path.file_name())
            .is_some_and(|(temp, destination)| {
                temp.to_string_lossy().eq_ignore_ascii_case(
                    destination.to_string_lossy().trim_end_matches(['.', ' ']),
                )
            })
        {
            continue;
        }
        match fs::File::create_new(&temporary) {
            Ok(file) => return Ok((temporary, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "no unused checkpoint temporary name",
    )
    .into())
}

pub(crate) fn replace(path: &Path, write: impl FnOnce(&mut fs::File) -> Result<()>) -> Result<()> {
    let (temporary, mut file) = create_temp(path)?;
    let result = write(&mut file).and_then(|()| file.sync_all().map_err(Into::into));
    drop(file);
    let result = result.and_then(|()| fs::rename(&temporary, path).map_err(Into::into));
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

/// Save using a synced temporary sibling file and an atomic replacement.
///
/// The previous destination is untouched on error. This does not guarantee
/// directory-entry durability after power loss; the directory is not synced.
pub fn save(path: impl AsRef<Path>, checkpoint: &Checkpoint) -> Result<()> {
    checkpoint.validate()?;
    let sections = section_sizes(checkpoint)?;
    replace(path.as_ref(), |file| {
        write_checkpoint(BufWriter::new(file), checkpoint, sections)
    })
}

#[cfg(test)]
#[path = "checkpoint/tests.rs"]
mod tests;
