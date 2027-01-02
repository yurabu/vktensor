use super::{Controller, ErrorStats, MAX_CUTS, STALE_BEFORE_CUT, Screening, data as data_error};
use crate::{
    Result,
    checkpoint::{self, ADAPTIVE_ORDER, Best, Checkpoint, Crc32},
    dataset::Dataset,
    workflow::Config,
};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

const MAGIC: &[u8; 8] = b"VKADP002";
const WORDS: usize = 16;
const SIZE: usize = MAGIC.len() + WORDS * 8 + 4;

#[derive(Clone, Copy)]
pub(super) struct Point {
    pub epoch: u64,
    pub best: Best,
    pub errors: ErrorStats,
    pub controller: Controller,
    pub best_cuts: u32,
    pub lineage: Option<Lineage>,
}

#[derive(Clone, Copy, Debug)]
pub struct Lineage {
    pub parent_data: u64,
    pub parent_epoch: u64,
    pub parent_snapshot_crc: u32,
    pub inherited_updates: u32,
    pub screening: Screening,
}

pub(super) fn rate_after(mut rate: f32, cuts: u32) -> f32 {
    for _ in 0..cuts {
        rate /= 2.;
    }
    rate
}

impl Point {
    fn encode(self, cap: u64) -> [u8; SIZE] {
        let [
            parent_data,
            parent_epoch,
            parent_crc,
            updates,
            rows,
            flagged,
        ] = self.lineage.map_or([0; 6], |parent| {
            [
                parent.parent_data,
                parent.parent_epoch,
                u64::from(parent.parent_snapshot_crc),
                u64::from(parent.inherited_updates),
                parent.screening.rows as u64,
                parent.screening.flagged as u64,
            ]
        });
        let words = [
            self.epoch,
            self.best.epoch,
            self.best.score.to_bits(),
            self.errors.mean.to_bits(),
            self.errors.m2.to_bits(),
            self.controller.anchor_epoch,
            u64::from(self.controller.stale),
            u64::from(self.controller.cuts),
            cap,
            u64::from(self.best_cuts),
            parent_data,
            parent_epoch,
            parent_crc,
            updates,
            rows,
            flagged,
        ];
        let mut bytes = [0; SIZE];
        bytes[..8].copy_from_slice(MAGIC);
        for (slot, word) in bytes[8..SIZE - 4].chunks_exact_mut(8).zip(words) {
            slot.copy_from_slice(&word.to_le_bytes());
        }
        let checksum = crc(&bytes[..SIZE - 4]);
        bytes[SIZE - 4..].copy_from_slice(&checksum.to_le_bytes());
        bytes
    }

    fn decode(bytes: [u8; SIZE], config: &Config, data: &Dataset) -> Result<Self> {
        if &bytes[..8] != MAGIC || bytes[SIZE - 4..] != crc(&bytes[..SIZE - 4]).to_le_bytes() {
            return Err(data_error("unsupported or corrupt adaptive manifest"));
        }
        let mut words = [0; WORDS];
        for (word, input) in words.iter_mut().zip(bytes[8..SIZE - 4].chunks_exact(8)) {
            let mut raw = [0; 8];
            raw.copy_from_slice(input);
            *word = u64::from_le_bytes(raw);
        }
        let [
            epoch,
            best_epoch,
            score,
            mean,
            m2,
            anchor_epoch,
            stale,
            cuts,
            cap,
            best_cuts,
            parent_data,
            parent_epoch,
            parent_crc,
            updates,
            new_rows,
            flagged,
        ] = words;
        let score = f64::from_bits(score);
        if epoch > cap
            || cap == 0
            || cap > config.epochs
            || best_epoch > epoch
            || anchor_epoch > epoch
            || !score.is_finite()
            || score < 0.
            || cuts > u64::from(MAX_CUTS)
            || stale > u64::from(STALE_BEFORE_CUT)
            || (stale == u64::from(STALE_BEFORE_CUT) && cuts != u64::from(MAX_CUTS))
            || cuts * u64::from(STALE_BEFORE_CUT) + stale > epoch
            || stale > epoch - anchor_epoch
            || best_cuts > cuts
            || best_cuts * u64::from(STALE_BEFORE_CUT) > best_epoch
        {
            return Err(data_error(
                "inconsistent adaptive manifest state or epoch budget",
            ));
        }
        let mut controller = Controller::new(config.lr)?;
        controller.anchor_epoch = anchor_epoch;
        controller.stale = stale as u32;
        controller.cuts = cuts as u32;
        controller.rate = rate_after(config.lr, controller.cuts);
        let lineage = if let Some(parent) = data.parent() {
            let rows = data.counts[0]
                .checked_sub(parent.counts[0])
                .filter(|&rows| rows != 0 && rows as u64 == new_rows)
                .ok_or_else(|| data_error("inconsistent training shard count in manifest"))?;
            if parent_data != parent.fingerprint || flagged > new_rows {
                return Err(data_error("inconsistent extension lineage in manifest"));
            }
            Some(Lineage {
                parent_data,
                parent_epoch,
                parent_snapshot_crc: u32::try_from(parent_crc).map_err(data_error)?,
                inherited_updates: u32::try_from(updates).map_err(data_error)?,
                screening: Screening {
                    rows,
                    flagged: flagged as usize,
                    fraction: flagged as f64 / rows as f64,
                },
            })
        } else if [
            parent_data,
            parent_epoch,
            parent_crc,
            updates,
            new_rows,
            flagged,
        ] == [0; 6]
        {
            None
        } else {
            return Err(data_error(
                "extension manifest requires its original training shards",
            ));
        };
        Ok(Self {
            epoch,
            best: Best {
                epoch: best_epoch,
                score,
            },
            errors: ErrorStats::from_moments(
                data.counts[1],
                f64::from_bits(mean),
                f64::from_bits(m2),
            )?,
            controller,
            best_cuts: best_cuts as u32,
            lineage,
        })
    }

    fn epochs(self) -> [u64; 3] {
        [self.epoch, self.best.epoch, self.controller.anchor_epoch()]
    }

    pub fn inherited_updates(self) -> u32 {
        self.lineage.map_or(0, |lineage| lineage.inherited_updates)
    }
}

fn crc(bytes: &[u8]) -> u32 {
    let mut crc = Crc32::new();
    crc.update(bytes);
    crc.finish()
}

pub(super) struct Store<'a> {
    dir: &'a Path,
    _lock: File,
}

impl<'a> Store<'a> {
    pub fn open(dir: &'a Path, resume: bool) -> Result<Self> {
        if !resume {
            fs::create_dir(dir).map_err(data_error)?;
        }
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("adaptive.lock"))
            .map_err(data_error)?;
        lock.try_lock().map_err(data_error)?;
        Ok(Self { dir, _lock: lock })
    }

    fn manifest(&self) -> PathBuf {
        self.dir.join("adaptive.manifest")
    }

    fn snapshot(&self, epoch: u64) -> PathBuf {
        self.dir.join(format!("epoch-{epoch}.vkt"))
    }

    pub fn load(&self, config: &Config, data: &Dataset) -> Result<Point> {
        let mut bytes = [0; SIZE];
        let mut file = File::open(self.manifest()).map_err(data_error)?;
        file.read_exact(&mut bytes).map_err(data_error)?;
        if file.read(&mut [0]).map_err(data_error)? != 0 {
            return Err(data_error("extra bytes in adaptive manifest"));
        }
        Point::decode(bytes, config, data)
    }

    pub fn read_snapshot(
        &self,
        config: &Config,
        data: &Dataset,
        point: Point,
        epoch: u64,
    ) -> Result<Checkpoint> {
        let snapshot = checkpoint::load(self.snapshot(epoch)).map_err(data_error)?;
        config.validate_snapshot(data, &snapshot, ADAPTIVE_ORDER, point.inherited_updates())?;
        if snapshot.next_epoch != epoch + 1 {
            return Err(data_error(
                "adaptive snapshot epoch does not match its reference",
            ));
        }

        Ok(snapshot)
    }

    pub fn snapshot_crc(&self, epoch: u64) -> Result<u32> {
        let mut file = File::open(self.snapshot(epoch)).map_err(data_error)?;
        file.seek(SeekFrom::End(-4)).map_err(data_error)?;
        let mut bytes = [0; 4];
        file.read_exact(&mut bytes).map_err(data_error)?;
        Ok(u32::from_le_bytes(bytes))
    }

    pub fn publish(
        &self,
        point: Point,
        snapshot: &Checkpoint,
        cap: u64,
        previous: Option<Point>,
    ) -> Result<()> {
        checkpoint::save(self.snapshot(point.epoch), snapshot).map_err(data_error)?;
        checkpoint::replace(&self.manifest(), |file| {
            file.write_all(&point.encode(cap)).map_err(Into::into)
        })
        .map_err(data_error)?;
        if let Some(previous) = previous {
            let mut epochs = previous.epochs();
            epochs.sort_unstable();
            for (i, &epoch) in epochs.iter().enumerate() {
                if (i == 0 || epoch != epochs[i - 1]) && !point.epochs().contains(&epoch) {
                    fs::remove_file(self.snapshot(epoch)).map_err(data_error)?;
                }
            }
        }
        Ok(())
    }
}
