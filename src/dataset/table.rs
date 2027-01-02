use super::{Column, Dataset, Digest, Error, Partition, Result, Rng, Schema, Source, Split, Task};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::PathBuf,
};

const LINE: usize = 64 * 1024;
const IO: usize = 64 * 1024;
pub(super) const FILE_BUFFER_BYTES: u128 =
    (IO + 2 * LINE + 1) as u128 + size_of::<Cow<'_, str>>() as u128 * (LINE + 1) as u128;

#[derive(Debug)]
pub(super) enum Input {
    Memory(Vec<Vec<String>>),
    File(PathBuf),
}

#[derive(Debug)]
pub(super) struct Table {
    input: Input,
    header: bool,
    width: usize,
    features: Vec<usize>,
    target: usize,
    partition: Partition,
    counts: [usize; 3],
    higgs: Option<usize>,
    offsets: [u64; 3],
    checksums: [u64; 3],
    header_names: Vec<String>,
}

fn fields(mut line: &str) -> std::result::Result<Vec<Cow<'_, str>>, String> {
    let mut out = Vec::with_capacity(line.bytes().filter(|&b| b == b',').count() + 1);
    loop {
        line = line.trim_start();
        let (value, rest) = if let Some(quoted) = line.strip_prefix('"') {
            let mut pos = 0;
            loop {
                pos += quoted[pos..]
                    .find('"')
                    .ok_or_else(|| format!("column {}: unterminated quote", out.len() + 1))?;
                if !quoted[pos + 1..].starts_with('"') {
                    break;
                }
                pos += 2;
            }
            let field = quoted[..pos].trim();
            let value = if field.contains('"') {
                Cow::Owned(field.replace("\"\"", "\""))
            } else {
                Cow::Borrowed(field)
            };
            let tail = quoted[pos + 1..].trim_start();
            if !tail.is_empty() && !tail.starts_with(',') {
                return Err(format!(
                    "column {}: text after closing quote",
                    out.len() + 1
                ));
            }
            (value, tail)
        } else {
            let (field, tail) = line.split_at(line.find(',').unwrap_or(line.len()));
            if field.contains('"') {
                return Err(format!("column {}: misplaced quote", out.len() + 1));
            }
            (Cow::Borrowed(field.trim()), tail)
        };
        out.push(value);
        let Some(next) = rest.strip_prefix(',') else {
            break;
        };
        line = next;
    }
    Ok(out)
}

impl Input {
    fn name(&self) -> String {
        match self {
            Self::Memory(_) => "memory".into(),
            Self::File(path) => path.display().to_string(),
        }
    }

    // The byte offset is used only for contiguous CSV partitions.
    fn scan(
        &self,
        offset: u64,
        start: usize,
        limit: usize,
        mut row: impl FnMut(usize, u64, &[Cow<'_, str>]) -> Result<()>,
    ) -> Result<usize> {
        match self {
            Self::Memory(rows) => {
                let mut n = 0;
                for (i, values) in rows.iter().enumerate().skip(start).take(limit) {
                    let cells: Vec<_> = values.iter().map(|s| Cow::Borrowed(s.trim())).collect();
                    row(i, 0, &cells)?;
                    n += 1;
                }
                Ok(n)
            }
            Self::File(path) => {
                let io = |e| Error::Data(format!("{}: {e}", path.display()));
                let mut file = BufReader::with_capacity(IO, File::open(path).map_err(io)?);
                file.seek(SeekFrom::Start(offset)).map_err(io)?;
                let mut line = Vec::with_capacity(LINE + 1);
                let mut position = offset;
                for n in 0..limit {
                    let i = start + n;
                    let at =
                        |e: String| Error::Data(format!("{} row {}: {e}", path.display(), i + 1));
                    line.clear();
                    let bytes = file
                        .by_ref()
                        .take((LINE + 1) as u64)
                        .read_until(b'\n', &mut line)
                        .map_err(|e| at(e.to_string()))?;
                    if bytes == 0 {
                        return Ok(n);
                    }
                    if bytes > LINE {
                        return Err(at("record exceeds 64 KiB".into()));
                    }
                    let text = std::str::from_utf8(&line).map_err(|e| at(e.to_string()))?;
                    let cells = fields(text).map_err(at)?;
                    row(i, position, &cells)?;
                    position += bytes as u64;
                }
                Ok(limit)
            }
        }
    }
}

struct Schedule {
    remaining: [usize; 3],
    random: Option<Rng>,
}

impl Schedule {
    fn next(&mut self) -> Split {
        let mut n = self
            .random
            .as_mut()
            .map_or(0, |r| r.index(self.remaining.iter().sum()));
        for split in [Split::Train, Split::Validation, Split::Test] {
            let left = &mut self.remaining[split as usize];
            if n < *left {
                *left -= 1;
                return split;
            }
            n -= *left;
        }
        unreachable!("source length checked before assignment")
    }
}

struct Scan {
    offsets: [u64; 3],
    digests: [Digest; 3],
    source: Digest,
}

impl Table {
    pub(super) fn host_bytes(&self) -> u128 {
        let cow = size_of::<Cow<'_, str>>() as u128;
        let source = match &self.input {
            Input::Memory(rows) => {
                (rows.capacity() * size_of::<Vec<String>>()) as u128
                    + rows
                        .iter()
                        .map(|row| {
                            (row.capacity() * size_of::<String>()) as u128
                                + row.iter().map(|s| s.capacity() as u128).sum::<u128>()
                        })
                        .sum::<u128>()
                    + cow * self.width as u128
            }
            Input::File(_) => FILE_BUFFER_BYTES,
        };
        source
            + (self.features.capacity() * size_of::<usize>()) as u128
            + (self.header_names.capacity() * size_of::<String>()) as u128
            + self
                .header_names
                .iter()
                .map(|name| name.capacity() as u128)
                .sum::<u128>()
    }

    fn walk(
        &self,
        select: Option<Split>,
        mut row: impl FnMut(usize, Split, &mut [f32], &str, &[Cow<'_, str>]) -> Result<()>,
    ) -> Result<Scan> {
        let name = self.input.name();
        let header = usize::from(self.header);
        let total = self.counts.iter().sum::<usize>();
        let mut schedule = Schedule {
            remaining: self.counts,
            random: match self.partition {
                Partition::Seeded(seed) => Some(Rng(seed)),
                Partition::Counts(_) => None,
            },
        };
        let mut scan = Scan {
            offsets: [0; 3],
            digests: std::array::from_fn(|_| Digest::new()),
            source: Digest::new(),
        };
        let mut seen = [false; 3];
        let mut x = vec![0.; self.features.len()];
        let direct = select.filter(|_| schedule.random.is_none());
        let (offset, start, limit) = if let Some(part) = direct {
            let s = part as usize;
            (
                self.offsets[s],
                header + self.counts[..s].iter().sum::<usize>(),
                if s == 0 {
                    self.higgs.unwrap_or(self.counts[s])
                } else {
                    self.counts[s]
                },
            )
        } else {
            (0, 0, usize::MAX)
        };
        let lines = self.input.scan(offset, start, limit, |i, pos, cells| {
            let at = |msg: String| Error::Data(format!("{name} row {}: {msg}", i + 1));
            if cells.len() != self.width {
                return Err(at(format!(
                    "expected {} columns, got {}",
                    self.width,
                    cells.len()
                )));
            }
            if i < header {
                for field in cells {
                    scan.source.add(field.as_bytes());
                }
                return Ok(());
            }
            let id = i - header;
            if id >= total {
                return Err(at(format!("more than {total} data rows")));
            }
            let split = direct.unwrap_or_else(|| schedule.next());
            let s = split as usize;
            if !seen[s] {
                scan.offsets[s] = pos;
                seen[s] = true;
            }
            if select.is_some_and(|p| p != split) {
                return Ok(());
            }
            let mut record = Digest::new();
            for (j, field) in cells.iter().enumerate() {
                if field.is_empty() {
                    return Err(at(format!("column {}: missing field", j + 1)));
                }
                record.add(field.as_bytes());
            }
            scan.source.add(&record.0.to_le_bytes());
            for (value, &j) in x.iter_mut().zip(&self.features) {
                *value = number(&cells[j])
                    .ok_or_else(|| at(format!("column {}: expected finite number", j + 1)))?;
            }
            let mut label: &str = &cells[self.target];
            if let Some(prefix) = self.higgs {
                label = match label.parse::<f64>() {
                    Ok(0.0) => "0",
                    Ok(1.0) => "1",
                    _ => return Err(at("column 1: expected binary HIGGS label".into())),
                };
                if s == 0 && id >= prefix {
                    return Ok(());
                }
            }
            scan.digests[s].add(&record.0.to_le_bytes());
            row(id, split, &mut x, label, cells)
        })?;
        let expected = if direct.is_some() {
            limit
        } else {
            total + header
        };
        if lines != expected {
            return Err(Error::Data(format!(
                "{name}: expected {expected} rows, read {lines}"
            )));
        }
        Ok(scan)
    }

    fn target_error(&self, id: usize, msg: &str) -> Error {
        Error::Data(format!(
            "{} row {}, column {}: {msg}",
            self.input.name(),
            id + 1 + usize::from(self.header),
            self.target + 1
        ))
    }

    pub(super) fn visit(
        &self,
        split: Split,
        classes: &[String],
        emit: &mut impl FnMut(usize, &mut [f32], f32) -> Result<()>,
    ) -> Result<()> {
        let scan = self.walk(Some(split), |id, _, x, target, _| {
            let y = if classes.is_empty() {
                number(target).ok_or_else(|| self.target_error(id, "expected finite number"))?
            } else {
                classes
                    .iter()
                    .position(|s| s == target)
                    .ok_or_else(|| self.target_error(id, "unknown class"))? as f32
            };
            emit(id, x, y)
        })?;
        let s = split as usize;
        if self.checksums[s] != scan.digests[s].0 {
            return Err(Error::Data(format!(
                "{}: source contents changed",
                self.input.name()
            )));
        }
        Ok(())
    }

    pub(super) fn id_column(&self, column: &Column) -> Result<usize> {
        let index = match column {
            Column::Index(i) if !self.header && *i < self.width => Some(*i),
            Column::Name(name) if self.header => self.header_names.iter().position(|n| n == name),
            _ => None,
        };
        index
            .filter(|i| *i != self.target && !self.features.contains(i))
            .ok_or_else(|| Error::Data("extension ID must be a separate table column".into()))
    }

    pub(super) fn ids(
        &self,
        id_column: usize,
        group_column: Option<usize>,
        mut emit: impl FnMut(u64, Option<u64>, Split) -> Result<()>,
    ) -> Result<()> {
        let scan = self.walk(None, |_, split, _, _, cells| {
            let (id, group) = identifiers(cells, id_column, group_column)?;
            emit(id, group, split)
        })?;
        if self.checksums != scan.digests.map(|d| d.0) {
            return Err(Error::Data("parent table contents changed".into()));
        }
        Ok(())
    }

    pub(super) fn shard(
        &self,
        path: PathBuf,
        classes: &[String],
        ids: (usize, Option<usize>),
        mut emit: impl FnMut(u64, Option<u64>, f32) -> Result<()>,
    ) -> Result<Shard> {
        let mut shard = Shard {
            input: Input::File(path),
            rows: 0,
            fingerprint: 0,
        };
        let (fingerprint, rows) = self.scan_shard(&shard, classes, ids, |_, _, y, id, group| {
            emit(id, group, y)
        })?;
        shard.fingerprint = fingerprint;
        shard.rows = rows;
        Ok(shard)
    }

    fn scan_shard(
        &self,
        shard: &Shard,
        classes: &[String],
        ids: (usize, Option<usize>),
        mut emit: impl FnMut(usize, &mut [f32], f32, u64, Option<u64>) -> Result<()>,
    ) -> Result<(u64, usize)> {
        let mut digest = Digest::new();
        let mut x = vec![0.; self.features.len()];
        let header = usize::from(self.header);
        let rows = shard
            .input
            .scan(0, 0, usize::MAX, |line, _, cells| {
                let at = |message| {
                    Error::Data(format!(
                        "{} row {}: {message}",
                        shard.input.name(),
                        line + 1
                    ))
                };
                if cells.len() != self.width || cells.iter().any(|value| value.is_empty()) {
                    return Err(at("missing fields or incompatible column count"));
                }
                if line < header
                    && cells
                        .iter()
                        .map(|s| s.as_ref())
                        .ne(self.header_names.iter().map(String::as_str))
                {
                    return Err(at("shard header does not match parent"));
                }
                for cell in cells {
                    digest.add(cell.as_bytes());
                }
                if line < header {
                    return Ok(());
                }
                for (value, &column) in x.iter_mut().zip(&self.features) {
                    *value = number(&cells[column]).ok_or_else(|| at("expected finite feature"))?;
                }
                let y = if classes.is_empty() {
                    number(&cells[self.target]).ok_or_else(|| at("expected finite target"))?
                } else {
                    classes
                        .iter()
                        .position(|class| class == cells[self.target].as_ref())
                        .ok_or_else(|| at("unknown class"))? as f32
                };
                let (id, group) = identifiers(cells, ids.0, ids.1)?;
                emit(line - header, &mut x, y, id, group)
            })?
            .saturating_sub(header);
        if rows == 0 {
            return Err(Error::Data(format!(
                "{}: empty training shard",
                shard.input.name()
            )));
        }
        Ok((digest.0, rows))
    }

    pub(super) fn visit_shard(
        &self,
        shard: &Shard,
        classes: &[String],
        ids: (usize, Option<usize>),
        emit: impl FnMut(usize, &mut [f32], f32, u64, Option<u64>) -> Result<()>,
    ) -> Result<()> {
        if self.scan_shard(shard, classes, ids, emit)? != (shard.fingerprint, shard.rows) {
            return Err(Error::Data(format!(
                "{}: training shard changed",
                shard.input.name()
            )));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(super) struct Shard {
    input: Input,
    pub rows: usize,
    pub fingerprint: u64,
}

impl Shard {
    pub(super) fn path_bytes(&self) -> u128 {
        match &self.input {
            Input::File(path) => path.capacity() as u128,
            Input::Memory(_) => 0,
        }
    }
}

fn identifiers(
    cells: &[Cow<'_, str>],
    id: usize,
    group: Option<usize>,
) -> Result<(u64, Option<u64>)> {
    let parse = |i: usize| {
        cells[i].parse::<u64>().map_err(|_| {
            Error::Data(format!(
                "column {}: expected unsigned integer identifier",
                i + 1
            ))
        })
    };
    Ok((parse(id)?, group.map(parse).transpose()?))
}

fn number(s: &str) -> Option<f32> {
    s.parse::<f32>().ok().filter(|x| x.is_finite())
}

pub(super) fn prepare(
    input: Input,
    schema: Schema,
    partition: Partition,
    higgs: Option<usize>,
) -> Result<Dataset> {
    let invalid = |msg: &str| Error::Data(format!("{}: {msg}", input.name()));
    let mut first = Vec::new();
    input.scan(0, 0, 1, |_, _, cells| {
        first = cells.iter().map(|s| s.to_string()).collect();
        Ok(())
    })?;
    if first.is_empty() || schema.features.is_empty() {
        return Err(invalid("empty source or feature list"));
    }
    if schema.header {
        let mut names = HashSet::new();
        for (j, field) in first.iter().enumerate() {
            if field.is_empty() || !names.insert(field) {
                return Err(invalid(&format!(
                    "row 1, column {}: missing or duplicate header",
                    j + 1
                )));
            }
        }
    }
    if higgs.is_some() && first.len() != 29 {
        return Err(invalid("row 1: expected 29 HIGGS columns"));
    }
    let mut used = HashSet::new();
    let mut resolve = |column: &Column| {
        let pos = match column {
            Column::Index(j) if !schema.header && *j < first.len() => Some(*j),
            Column::Name(name) if schema.header => first.iter().position(|s| s == name),
            _ => None,
        };
        pos.filter(|j| used.insert(*j))
            .ok_or_else(|| invalid(&format!("invalid or duplicate column {column:?}")))
    };
    let features = schema
        .features
        .iter()
        .map(&mut resolve)
        .collect::<Result<Vec<_>>>()?;
    let target = resolve(&schema.target)?;
    let names = features
        .iter()
        .map(|&j| {
            if schema.header {
                first[j].clone()
            } else {
                format!("x{j}")
            }
        })
        .collect();
    let mut split_id = Digest::new();
    let counts = match partition {
        Partition::Counts(counts) => {
            split_id.add(b"contiguous-v1");
            counts
        }
        Partition::Seeded(seed) => {
            split_id.add(b"quota-splitmix64-v1");
            split_id.add(&seed.to_le_bytes());
            let n = input
                .scan(0, 0, usize::MAX, |_, _, _| Ok(()))?
                .saturating_sub(usize::from(schema.header));
            let held = ((n as u128 * 15 + 50) / 100) as usize;
            [n - 2 * held, held, held]
        }
    };
    if counts.contains(&0)
        || counts
            .iter()
            .try_fold(usize::from(schema.header), |a, &b| a.checked_add(b))
            .is_none()
    {
        return Err(invalid(
            "partition counts must be positive and fit in usize",
        ));
    }
    for value in counts
        .into_iter()
        .chain([higgs.unwrap_or(0), target])
        .chain(features.iter().copied())
    {
        split_id.add(&(value as u64).to_le_bytes());
    }
    split_id.add(&[
        schema.header as u8,
        matches!(schema.task, Task::Classification(_)) as u8,
    ]);
    if let Task::Classification(order) = &schema.task {
        for class in order {
            split_id.add(class.as_bytes());
        }
    }
    let mut table = Table {
        input,
        width: first.len(),
        header: schema.header,
        features,
        target,
        partition,
        counts,
        higgs,
        offsets: [0; 3],
        checksums: [0; 3],
        header_names: if schema.header { first } else { Vec::new() },
    };
    let mut counts = counts;
    if let Some(n) = higgs {
        counts[0] = n;
    }
    let mut means = vec![0f64; table.features.len()];
    let mut m2 = vec![0f64; means.len()];
    let mut n = 0usize;
    let mut labels = BTreeMap::<String, ([usize; 3], usize)>::new();
    let scan = table.walk(None, |id, split, x, target, _| {
        if matches!(schema.task, Task::Classification(_)) {
            if !labels.contains_key(target) {
                if labels.len() >= 65_536 {
                    return Err(table.target_error(id, "more than 65536 classes"));
                }
                labels.insert(target.to_owned(), ([0; 3], id));
            }
            labels.get_mut(target).unwrap().0[split as usize] += 1;
        } else if number(target).is_none() {
            return Err(table.target_error(id, "expected finite number"));
        }
        if split == Split::Train {
            n += 1;
            for (j, &value) in x.iter().enumerate() {
                let delta = value as f64 - means[j];
                means[j] += delta / n as f64;
                m2[j] += delta * (value as f64 - means[j]);
            }
        }
        Ok(())
    })?;
    table.offsets = scan.offsets;
    table.checksums = scan.digests.map(|d| d.0);
    let mut classes = Vec::new();
    let mut class_counts: [Vec<usize>; 3] = Default::default();
    if let Task::Classification(order) = schema.task {
        classes = if order.is_empty() {
            labels
                .iter()
                .filter(|(_, (ns, _))| ns[0] != 0)
                .map(|(s, _)| s.clone())
                .collect()
        } else {
            order
        };
        let mut unique = HashSet::new();
        for label in &classes {
            if label.is_empty() || label.trim() != label || !unique.insert(label) {
                return Err(Error::Data(format!(
                    "{}: invalid or duplicate class {label:?}",
                    table.input.name()
                )));
            }
            let (ns, _) = labels.remove(label).unwrap_or_default();
            for (v, count) in class_counts.iter_mut().zip(ns) {
                v.push(count);
            }
        }
        if let Some((label, (_, id))) = labels.into_iter().next() {
            return Err(table.target_error(id, &format!("unknown class {label:?}")));
        }
        if classes.len() < 2 || classes.len() > 65_536 {
            return Err(Error::Data(format!(
                "{}: expected 2..=65536 classes",
                table.input.name()
            )));
        }
    }
    let scales = m2
        .into_iter()
        .map(|ss| {
            if ss == 0. {
                return Ok(1.);
            }
            let scale = (ss / n as f64).sqrt() as f32;
            if !scale.is_finite() || scale <= 0. {
                return Err(Error::Data(format!(
                    "{}: unrepresentable scale",
                    table.input.name()
                )));
            }
            Ok(scale)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Dataset {
        features: names,
        classes,
        counts,
        class_counts,
        means: means.into_iter().map(|v| v as f32).collect(),
        scales,
        fingerprint: scan.source.0,
        split_id: split_id.0,
        source: Source::Table(table),
    })
}
