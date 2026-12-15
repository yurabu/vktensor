use super::{Dataset, Digest, Error, Result, Rng, Source, Split};
use std::{
    fs::File,
    io::{BufReader, Read},
    path::{Path, PathBuf},
};

const PIXELS: usize = 28 * 28;
const TRAIN: usize = 60_000;
const TEST: usize = 10_000;
const VALID: usize = 5_000;
const IO: usize = 64 * 1024;
pub(super) const BUFFER_BYTES: usize = IO * 2 + PIXELS;

#[derive(Debug)]
pub(super) struct Mnist {
    dir: PathBuf,
    seed: u64,
    totals: [usize; 10],
    checksums: [u64; 2],
}

struct Idx {
    file: BufReader<File>,
    path: PathBuf,
}

impl Idx {
    fn open(dir: &Path, test: bool, images: bool) -> Result<Self> {
        let prefix = if test { "t10k" } else { "train" };
        let suffix = if images {
            "images-idx3-ubyte"
        } else {
            "labels-idx1-ubyte"
        };
        let path = dir.join(format!("{prefix}-{suffix}"));
        let io = |e| Error::Data(format!("{}: {e}", path.display()));
        let file = File::open(&path).map_err(io)?;
        let bytes = file.metadata().map_err(io)?.len();
        let count = if test { TEST } else { TRAIN };
        let expected = if images {
            16 + PIXELS * count
        } else {
            8 + count
        };
        if bytes != expected as u64 {
            return Err(Error::Data(format!(
                "{}: expected {expected} bytes, got {bytes}",
                path.display()
            )));
        }
        let mut reader = Self {
            path,
            file: BufReader::with_capacity(IO, file),
        };
        let magic = if images { 2051 } else { 2049 };
        for (name, value) in [
            ("magic", magic),
            ("count", count),
            ("height", 28),
            ("width", 28),
        ] {
            let actual = u32::from_be_bytes(reader.read(0)?);
            if actual as usize != value {
                return Err(Error::Data(format!(
                    "{}: expected {name} {value}, got {actual}",
                    reader.path.display()
                )));
            }
            if name == "count" && !images {
                break;
            }
        }
        Ok(reader)
    }

    fn read<const N: usize>(&mut self, row: usize) -> Result<[u8; N]> {
        let mut bytes = [0; N];
        self.file
            .read_exact(&mut bytes)
            .map_err(|e| Error::Data(format!("{} row {row}: {e}", self.path.display())))?;
        Ok(bytes)
    }

    fn label(&mut self, row: usize) -> Result<usize> {
        let [digit] = self.read(row)?;
        if digit > 9 {
            return Err(Error::Data(format!(
                "{} row {row}: invalid digit {digit}",
                self.path.display()
            )));
        }
        Ok(digit as usize)
    }
}

// Largest-remainder allocation followed by sequential sampling without
// replacement within each digit. No stored per-image permutation or split.
fn quotas(totals: [usize; 10]) -> [usize; 10] {
    let mut valid = totals.map(|n| n * VALID / TRAIN);
    let mut digits: [usize; 10] = std::array::from_fn(|i| i);
    digits.sort_unstable_by_key(|&i| (std::cmp::Reverse(totals[i] * VALID % TRAIN), i));
    let extra = VALID - valid.iter().sum::<usize>();
    for &i in &digits[..extra] {
        valid[i] += 1;
    }
    valid
}

impl Mnist {
    fn scan(
        &self,
        test: bool,
        mut row: impl FnMut(usize, Split, &[u8; PIXELS], usize) -> Result<()>,
    ) -> Result<u64> {
        let mut images = Idx::open(&self.dir, test, true)?;
        let mut labels = Idx::open(&self.dir, test, false)?;
        let mut remaining = self.totals;
        let mut valid = quotas(remaining);
        let mut rng = Rng(self.seed);
        let mut checksum = Digest::new();
        let count = if test { TEST } else { TRAIN };
        for i in 0..count {
            let digit = labels.label(i + 1)?;
            let image = images.read(i + 1)?;
            checksum.add(&[digit as u8]);
            checksum.add(&image);
            let split = if test {
                Split::Test
            } else {
                if remaining[digit] == 0 {
                    return Err(Error::Data(format!(
                        "{} row {}: digit counts changed",
                        labels.path.display(),
                        i + 1
                    )));
                }
                let held = rng.index(remaining[digit]) < valid[digit];
                remaining[digit] -= 1;
                if held {
                    valid[digit] -= 1;
                    Split::Validation
                } else {
                    Split::Train
                }
            };
            row(if test { TRAIN + i } else { i }, split, &image, digit)?;
        }
        Ok(checksum.0)
    }

    pub(super) fn visit(
        &self,
        split: Split,
        emit: &mut impl FnMut(usize, &mut [f32], f32) -> Result<()>,
    ) -> Result<()> {
        let mut x = [0f32; PIXELS];
        let test = split == Split::Test;
        let checksum = self.scan(test, |id, part, image, digit| {
            if part == split {
                for (v, &pixel) in x.iter_mut().zip(image) {
                    *v = pixel as f32;
                }
                emit(id, &mut x, digit as f32)?;
            }
            Ok(())
        })?;
        if checksum != self.checksums[usize::from(test)] {
            return Err(Error::Data(format!(
                "{}: IDX content changed",
                self.dir.display()
            )));
        }
        Ok(())
    }
}

pub(super) fn prepare(dir: &Path, seed: u64) -> Result<Dataset> {
    let mut source = Mnist {
        dir: dir.into(),
        seed,
        totals: [0; 10],
        checksums: [0; 2],
    };
    let mut labels = Idx::open(dir, false, false)?;
    for i in 1..=TRAIN {
        source.totals[labels.label(i)?] += 1;
    }
    drop(labels);
    let mut fingerprint = Digest::new();
    let mut split_id = Digest::new();
    split_id.add(b"mnist-stratified-splitmix64-v1");
    split_id.add(&seed.to_le_bytes());
    let mut class_counts = std::array::from_fn(|_| vec![0usize; 10]);
    for test in [false, true] {
        let checksum = source.scan(test, |_, part, _, digit| {
            class_counts[part as usize][digit] += 1;
            split_id.add(&[part as u8]);
            Ok(())
        })?;
        fingerprint.add(&checksum.to_le_bytes());
        source.checksums[usize::from(test)] = checksum;
    }
    Ok(Dataset {
        features: (0..PIXELS).map(|j| format!("pixel{j}")).collect(),
        classes: (0..10).map(|j| j.to_string()).collect(),
        means: vec![0.; PIXELS],
        scales: vec![255.; PIXELS],
        counts: [TRAIN - VALID, VALID, TEST],
        class_counts,
        fingerprint: fingerprint.0,
        split_id: split_id.0,
        source: Source::Mnist(source),
    })
}
