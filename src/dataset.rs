//! Repeatable row sources. Row IDs are zero-based source positions, excluding
//! the header. Keep input files and the prepared metadata immutable during use.

mod idx;
mod table;
#[cfg(test)]
mod tests;

use crate::{Error, Result, random::Rng};
use std::path::Path;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// The three fixed partitions of a dataset, in file order.
pub enum Split {
    /// Training rows.
    Train,
    /// Validation rows (early stopping and best-epoch selection).
    Validation,
    /// Held-out test rows, scored once at the end.
    Test,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Order {
    /// Source order: rows in file position.
    Sequential,
    /// Fisher-Yates v1, independently within each partition-local chunk.
    /// Changing chunk size changes the permutation. This is not global shuffle.
    ChunkShuffle { seed: u64, epoch: u64 },
}

#[derive(Clone, Debug)]
/// How a table column is identified.
pub enum Column {
    /// Zero-based, for headerless input.
    Index(usize),
    /// Header name, when `Schema::header` is set.
    Name(String),
}

#[derive(Clone, Debug)]
/// The modeling task.
pub enum Task {
    /// One numeric target column; the workflow fits MSE.
    Regression,
    /// Empty means infer lexicographic order from training labels.
    Classification(Vec<String>),
}

#[derive(Clone, Debug)]
/// Column selection, task and partitioning for a table source.
pub struct Schema {
    /// Whether the first row is a header named by `Column::Name`.
    pub header: bool,
    /// Feature columns, in order; this order defines the input layout.
    pub features: Vec<Column>,
    /// The single target column.
    pub target: Column,
    /// The task; classification may fix the class order.
    pub task: Task,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Partition {
    /// Contiguous train, validation, test partitions, in that order.
    Counts([usize; 3]),
    /// Sample without replacement from remaining quotas (70/15/15 v1).
    Seeded(u64),
}

#[derive(Debug)]
enum Source {
    Table(table::Table),
    Mnist(idx::Mnist),
    Extended {
        parent: Box<Dataset>,
        shards: Vec<table::Shard>,
        ids: (usize, Option<usize>),
    },
}

/// Training-fitted metadata and a reopenable source. Counts use `Split` order.
#[derive(Debug)]
pub struct Dataset {
    /// Ordered feature names; length is the input width.
    pub features: Vec<String>,
    /// Ordered class names; empty for regression.
    pub classes: Vec<String>,
    /// Per-feature training means used by normalization.
    pub means: Vec<f32>,
    /// Per-feature training scales (positive) used by normalization.
    pub scales: Vec<f32>,
    /// Row counts per [`Split`], in order.
    pub counts: [usize; 3],
    /// Per-split counts of each class, in `classes` order; empty for regression.
    pub class_counts: [Vec<usize>; 3],
    /// Content fingerprint of the source; compare before resuming a run.
    pub fingerprint: u64,
    /// Identity of the partitioning and seed; combine with the workflow
    /// split id before resuming a run.
    pub split_id: u64,
    source: Source,
}

impl Dataset {
    /// Append CSV training shards using the original table layout and transforms.
    ///
    /// Example IDs must be unique unsigned integers across all splits and
    /// shards. If supplied, group IDs must be unsigned integers and no new
    /// group may overlap a held-out group. Neither column may be a feature or
    /// target. Paths must remain unchanged while training. `id_budget` bounds
    /// the in-memory ID index; larger datasets are rejected, not repartitioned.
    pub fn with_training_shards(
        self,
        paths: &[std::path::PathBuf],
        example_id: Column,
        group_id: Option<Column>,
        id_budget: usize,
    ) -> Result<Self> {
        if paths.is_empty() {
            return Err(Error::Data(
                "at least one training shard is required".into(),
            ));
        }
        let table = self.root_table()?;
        let id = table.id_column(&example_id)?;
        let group = group_id
            .as_ref()
            .map(|col| table.id_column(col))
            .transpose()?;
        let ids = (id, group);
        if group == Some(id)
            || matches!(&self.source, Source::Extended { ids: previous, .. } if *previous != ids)
        {
            return Err(Error::Data("incompatible extension ID columns".into()));
        }
        #[derive(Clone, Copy)]
        struct Id {
            id: u64,
            group: Option<u64>,
            split: Split,
            added: bool,
        }
        let mut index = Vec::<Id>::new();
        let limit = id_budget / size_of::<Id>();
        let mut insert = |id, group, split, added| -> Result<()> {
            if index.len() == limit {
                return Err(Error::ResourceLimit(
                    "extension ID index exceeds its host budget",
                ));
            }
            if index.len() == index.capacity() {
                let additional = index.len().max(64).min(limit - index.len());
                index
                    .try_reserve_exact(additional)
                    .map_err(|_| Error::ResourceLimit("cannot allocate extension ID index"))?;
            }
            index.push(Id {
                id,
                group,
                split,
                added,
            });
            Ok(())
        };
        self.visit_ids(table, ids, &mut |id, group, split| {
            insert(id, group, split, false)
        })?;
        let mut counts = self.counts;
        let mut class_counts = self.class_counts.clone();
        let mut fingerprint = Digest::new();
        fingerprint.add(b"training-shards-v1");
        fingerprint.add(&self.fingerprint.to_le_bytes());
        fingerprint.add(&(id as u64).to_le_bytes());
        fingerprint.add(&(group.unwrap_or(usize::MAX) as u64).to_le_bytes());
        let mut shards = Vec::new();
        for path in paths {
            let shard = table.shard(path.clone(), &self.classes, ids, |id, group, y| {
                insert(id, group, Split::Train, true)?;
                if !self.classes.is_empty() {
                    class_counts[0][y as usize] += 1;
                }
                Ok(())
            })?;
            fingerprint.add(&shard.fingerprint.to_le_bytes());
            counts[0] = counts[0]
                .checked_add(shard.rows)
                .ok_or(Error::ResourceLimit("training row count overflow"))?;
            shards.push(shard);
        }
        counts
            .iter()
            .try_fold(0usize, |a, &n| a.checked_add(n))
            .ok_or(Error::ResourceLimit("dataset row count overflow"))?;
        index.sort_unstable_by_key(|entry| entry.id);
        if index.windows(2).any(|pair| pair[0].id == pair[1].id) {
            return Err(Error::Data(
                "duplicate example ID across parent or training shards".into(),
            ));
        }
        if group.is_some() {
            index.sort_unstable_by_key(|entry| entry.group);
            for entries in index.chunk_by(|a, b| a.group == b.group) {
                if entries.iter().any(|entry| entry.added)
                    && entries.iter().any(|entry| entry.split != Split::Train)
                {
                    return Err(Error::Data(
                        "training shard group overlaps held-out data".into(),
                    ));
                }
            }
        }
        Ok(Self {
            features: self.features.clone(),
            classes: self.classes.clone(),
            means: self.means.clone(),
            scales: self.scales.clone(),
            split_id: self.split_id,
            fingerprint: fingerprint.0,
            counts,
            class_counts,
            source: Source::Extended {
                parent: Box::new(self),
                shards,
                ids,
            },
        })
    }

    pub(crate) fn parent(&self) -> Option<&Self> {
        match &self.source {
            Source::Extended { parent, .. } => Some(parent),
            _ => None,
        }
    }

    fn root_table(&self) -> Result<&table::Table> {
        match &self.source {
            Source::Table(table) => Ok(table),
            Source::Extended { parent, .. } => parent.root_table(),
            Source::Mnist(_) => Err(Error::Data(
                "training shards require a tabular dataset".into(),
            )),
        }
    }

    fn visit_ids(
        &self,
        table: &table::Table,
        ids: (usize, Option<usize>),
        emit: &mut dyn FnMut(u64, Option<u64>, Split) -> Result<()>,
    ) -> Result<()> {
        if let Source::Extended { parent, shards, .. } = &self.source {
            parent.visit_ids(table, ids, emit)?;
            for shard in shards {
                table.visit_shard(shard, &self.classes, ids, |_, _, _, id, group| {
                    emit(id, group, Split::Train)
                })?;
            }
            Ok(())
        } else {
            table.ids(ids.0, ids.1, emit)
        }
    }

    /// When `schema.header` is true, include the header as the first row.
    pub fn rows(rows: Vec<Vec<String>>, schema: Schema, split: Partition) -> Result<Self> {
        table::prepare(table::Input::Memory(rows), schema, split, None)
    }

    /// UTF-8, comma-delimited, trimmed fields. Quoted fields and doubled quotes
    /// are supported; records must fit on one line of at most 64 KiB.
    pub fn csv(path: impl AsRef<Path>, schema: Schema, split: Partition) -> Result<Self> {
        table::prepare(
            table::Input::File(path.as_ref().into()),
            schema,
            split,
            None,
        )
    }

    /// Full decompressed UCI HIGGS with its prescribed 10M/500K/500K split.
    pub fn higgs(path: impl AsRef<Path>) -> Result<Self> {
        Self::higgs_prefix(path, 10_000_000)
    }

    /// Performance subset of the full file; retain official validation/test rows.
    pub fn higgs_prefix(path: impl AsRef<Path>, training_rows: usize) -> Result<Self> {
        if !(1..=10_000_000).contains(&training_rows) {
            return Err(Error::Data(
                "expected 1..=10000000 HIGGS training rows".into(),
            ));
        }
        table::prepare(
            table::Input::File(path.as_ref().into()),
            Schema {
                header: false,
                features: (1..=28).map(Column::Index).collect(),
                target: Column::Index(0),
                task: Task::Classification(vec!["0".into(), "1".into()]),
            },
            Partition::Counts([10_000_000, 500_000, 500_000]),
            Some(training_rows),
        )
    }

    /// Uncompressed official `train-` and `t10k-` IDX pairs. The seed controls
    /// only the stratified validation selection from the training pair.
    pub fn mnist(dir: impl AsRef<Path>, seed: u64) -> Result<Self> {
        idx::prepare(dir.as_ref(), seed)
    }

    /// Upper bound for source buffers, including a full shuffle chunk.
    pub fn host_bytes(&self, chunk: usize) -> Result<usize> {
        self.host_bytes_for(chunk, Order::ChunkShuffle { seed: 0, epoch: 0 })
    }

    /// Sequential visits stream directly from one reusable row.
    pub fn host_bytes_for(&self, chunk: usize, order: Order) -> Result<usize> {
        if chunk == 0 {
            return Err(Error::Data("chunk size must be positive".into()));
        }
        let d = self.features.len() as u128;
        let source = match &self.source {
            Source::Table(t) => t.host_bytes(),
            Source::Mnist(_) => idx::BUFFER_BYTES as u128,
            Source::Extended { parent, shards, .. } => {
                (parent.host_bytes_for(1, Order::Sequential)? as u128).max(table::FILE_BUFFER_BYTES)
                    + (shards.capacity() * size_of::<table::Shard>()) as u128
                    + shards.iter().map(table::Shard::path_bytes).sum::<u128>()
            }
        };
        let per_row = 4 * d + size_of::<(usize, f32)>() as u128 + size_of::<usize>() as u128;
        let shuffle = match order {
            Order::Sequential => 0,
            Order::ChunkShuffle { .. } => per_row * chunk as u128,
        };
        // Include transforms and both FP64 Welford vectors during fitting.
        let metadata = [&self.features, &self.classes]
            .into_iter()
            .map(|v| {
                (v.capacity() * size_of::<String>()) as u128
                    + v.iter().map(|s| s.capacity() as u128).sum::<u128>()
            })
            .sum::<u128>()
            + self
                .class_counts
                .iter()
                .map(|v| (v.capacity() * size_of::<usize>()) as u128)
                .sum::<u128>();
        let total = source + metadata + d * (4 + 8 + 16) + shuffle;
        if total > isize::MAX as u128 {
            return Err(Error::Data("dataset host buffer size overflow".into()));
        }
        Ok(total as usize)
    }

    /// Yield normalized features and a raw regression value or class index.
    pub fn visit(
        &self,
        split: Split,
        chunk: usize,
        order: Order,
        mut row: impl FnMut(usize, &[f32], f32) -> Result<()>,
    ) -> Result<()> {
        self.host_bytes_for(chunk, order)?;
        let width = self.features.len();
        let mut shuffle = match order {
            Order::Sequential => None,
            Order::ChunkShuffle { seed, epoch } => Some(Shuffle::new(
                chunk.min(self.counts[split as usize]),
                width,
                seed,
                epoch,
            )?),
        };
        let mut visited = 0;
        let mut emit = |id: usize, x: &mut [f32], y: f32| {
            for (j, value) in x.iter_mut().enumerate() {
                *value = ((*value as f64 - self.means[j] as f64) / self.scales[j] as f64) as f32;
                if !value.is_finite() {
                    return Err(Error::Data(format!(
                        "row {id}, feature {}: normalization overflow",
                        self.features[j]
                    )));
                }
            }
            visited += 1;
            if let Some(buf) = &mut shuffle {
                buf.values.extend_from_slice(x);
                buf.labels.push((id, y));
                if buf.labels.len() == chunk {
                    buf.flush(&mut row)?;
                }
                Ok(())
            } else {
                row(id, x, y)
            }
        };
        self.visit_raw(split, &mut emit)?;
        if visited != self.counts[split as usize] {
            return Err(Error::Data("source partition length changed".into()));
        }
        if let Some(mut buf) = shuffle {
            buf.flush(&mut row)?;
        }
        Ok(())
    }

    fn visit_raw(
        &self,
        split: Split,
        emit: &mut dyn FnMut(usize, &mut [f32], f32) -> Result<()>,
    ) -> Result<()> {
        match &self.source {
            Source::Table(t) => t.visit(split, &self.classes, &mut |id, x, y| emit(id, x, y)),
            Source::Mnist(m) => m.visit(split, &mut |id, x, y| emit(id, x, y)),
            Source::Extended {
                parent,
                shards,
                ids,
            } => {
                parent.visit_raw(split, emit)?;
                if split == Split::Train {
                    let mut offset: usize = parent.counts.iter().sum();
                    let table = self.root_table()?;
                    for shard in shards {
                        table.visit_shard(shard, &self.classes, *ids, |i, x, y, _, _| {
                            emit(offset + i, x, y)
                        })?;
                        offset += shard.rows;
                    }
                }
                Ok(())
            }
        }
    }
}

struct Shuffle {
    values: Vec<f32>,
    labels: Vec<(usize, f32)>,
    indices: Vec<usize>,
    width: usize,
    key: Digest,
    number: u64,
}

impl Shuffle {
    fn new(n: usize, width: usize, seed: u64, epoch: u64) -> Result<Self> {
        fn buffer<T>(n: usize) -> Result<Vec<T>> {
            let mut v = Vec::new();
            v.try_reserve_exact(n)
                .map_err(|e| Error::Data(format!("shuffle allocation: {e}")))?;
            Ok(v)
        }
        let mut key = Digest::new();
        key.add(&seed.to_le_bytes());
        key.add(&epoch.to_le_bytes());
        Ok(Self {
            values: buffer(n * width)?,
            labels: buffer(n)?,
            indices: buffer(n)?,
            width,
            key,
            number: 0,
        })
    }

    fn flush(&mut self, row: &mut impl FnMut(usize, &[f32], f32) -> Result<()>) -> Result<()> {
        self.indices.extend(0..self.labels.len());
        let mut key = Digest(self.key.0);
        key.add(&self.number.to_le_bytes());
        Rng(key.0).shuffle(&mut self.indices);
        for &i in &self.indices {
            let (id, y) = self.labels[i];
            row(id, &self.values[i * self.width..(i + 1) * self.width], y)?;
        }
        self.values.clear();
        self.labels.clear();
        self.indices.clear();
        self.number += 1;
        Ok(())
    }
}

// FNV-1a over length-delimited fields; independent of host endianness.
struct Digest(u64);
impl Digest {
    fn new() -> Self {
        Self(0xcbf29ce484222325)
    }

    fn add(&mut self, bytes: &[u8]) {
        for b in (bytes.len() as u64).to_le_bytes().iter().chain(bytes) {
            self.0 = (self.0 ^ u64::from(*b)).wrapping_mul(0x100000001b3);
        }
    }
}
