//! Matched real-data comparison of adaptive extension and retraining.
use std::{
    collections::BTreeMap,
    env,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};
use vktensor::{
    Device, DeviceOptions,
    dataset::{Column, Dataset, Partition, Schema, Task},
    workflow::{Config, Epoch, Metrics, Mode, Run, adaptive::Decision, fit},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const BATCH: usize = 32;
const PARENT_EPOCHS: u64 = 8;
const CHILD_EPOCHS: u64 = 16;
const SEEDS: [u64; 3] = [17, 29, 41];

struct Input {
    features: usize,
    group_features: usize,
    rows: usize,
    separator: char,
    classes: &'static [&'static str],
    lr: f32,
}

type Groups = [Vec<Vec<String>>; 4];

impl Input {
    fn kind(name: &str) -> Result<Self> {
        let (features, group_features, rows, separator, classes, lr) = match name {
            "concrete" => (8, 7, 1030, ',', &[][..], 0.015),
            "wine-white" => (
                11,
                11,
                4898,
                ';',
                &["3", "4", "5", "6", "7", "8", "9"][..],
                0.005,
            ),
            "iris" => (
                4,
                4,
                150,
                ',',
                &["Iris-setosa", "Iris-versicolor", "Iris-virginica"][..],
                0.01,
            ),
            _ => return Err("expected concrete, wine-white, or iris".into()),
        };
        Ok(Self {
            features,
            group_features,
            rows,
            separator,
            classes,
            lr,
        })
    }

    fn load(&self, path: &Path) -> Result<(Schema, Vec<Vec<Vec<String>>>)> {
        let mut groups: BTreeMap<Vec<u32>, Vec<Vec<String>>> = BTreeMap::new();
        let mut count = 0;
        for (line, text) in fs::read_to_string(path)?.lines().enumerate() {
            if text.trim().is_empty() {
                continue;
            }
            if line == 0
                && (text.starts_with("Cement")
                    || text.starts_with("\"Cement")
                    || text.starts_with("\"fixed acidity\""))
            {
                continue;
            }
            let mut row: Vec<_> = text
                .split(self.separator)
                .map(|s| s.trim().to_owned())
                .collect();
            if row.len() != self.features + 1
                || row
                    .iter()
                    .any(|value| value.is_empty() || value.contains([',', '"', '\r', '\n']))
            {
                return Err(format!("invalid row {} in {}", line + 1, path.display()).into());
            }
            let key = row[..self.features]
                .iter()
                .map(|field| {
                    let x = field.parse::<f32>()?;
                    if !x.is_finite() {
                        return Err("non-finite feature".into());
                    }
                    Ok(if x == 0. { 0 } else { x.to_bits() })
                })
                .take(self.group_features)
                .collect::<Result<Vec<_>>>()?;
            row.push(count.to_string());
            let group = groups.entry(key).or_default();
            row.push(
                group
                    .first()
                    .map_or(count.to_string(), |first| first[self.features + 2].clone()),
            );
            group.push(row);
            count += 1;
        }
        if count != self.rows {
            return Err(format!("expected {} data rows, got {count}", self.rows).into());
        }
        let task = if self.classes.is_empty() {
            Task::Regression
        } else {
            Task::Classification(
                self.classes
                    .iter()
                    .map(|label| (*label).to_owned())
                    .collect(),
            )
        };
        Ok((
            Schema {
                header: false,
                features: (0..self.features).map(Column::Index).collect(),
                target: Column::Index(self.features),
                task,
            },
            groups.into_values().collect(),
        ))
    }
}

fn split(groups: &[Vec<Vec<String>>], seed: u64, rows: usize) -> Groups {
    // SplitMix64 permutation of stable group indices; split boundaries are in rows.
    let key = |index: usize| {
        let mut z = (index as u64 ^ seed).wrapping_add(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    };
    let mut order: Vec<_> = (0..groups.len()).collect();
    order.sort_unstable_by_key(|&i| key(i));
    let mut parts: Groups = Default::default();
    let mut seen = 0;
    for i in order {
        let part = [40, 54, 77]
            .iter()
            .filter(|&&pct| 100 * seen >= pct * rows)
            .count();
        parts[part].extend(groups[i].iter().cloned());
        seen += groups[i].len();
    }
    parts
}

struct Timer<'a> {
    device: &'a Device,
    start: Instant,
    up: u64,
    down: u64,
}

impl<'a> Timer<'a> {
    fn start(device: &'a Device) -> Self {
        let counters = device.counters();
        device.peak_allocated_bytes(true);
        Self {
            device,
            start: Instant::now(),
            up: counters.uploaded_tensor_bytes,
            down: counters.downloaded_tensor_bytes,
        }
    }

    fn finish(self) -> (f64, u64, u64, u64) {
        let seconds = self.start.elapsed().as_secs_f64();
        let counters = self.device.counters();
        (
            seconds,
            self.device.peak_allocated_bytes(false),
            counters.uploaded_tensor_bytes - self.up,
            counters.downloaded_tensor_bytes - self.down,
        )
    }
}

fn classification(metrics: &Metrics) -> (String, String) {
    let Some(accuracy) = metrics.accuracy else {
        return (String::new(), String::new());
    };
    let classes = metrics.confusion.len().isqrt();
    let mut recall = 0.;
    let mut present = 0;
    for (class, row) in metrics.confusion.chunks_exact(classes).enumerate() {
        let count: u64 = row.iter().sum();
        if count != 0 {
            recall += row[class] as f64 / count as f64;
            present += 1;
        }
    }
    (
        format!("{accuracy:.8}"),
        format!("{:.8}", recall / f64::from(present)),
    )
}

struct Trace {
    epoch: Epoch,
    best_epoch: u64,
    rate: Option<f32>,
    next: Option<Decision>,
    threshold: Option<f64>,
    gain: Option<(f64, f64)>,
}

struct Trial<'a> {
    seed: u64,
    root: &'a Path,
    device: &'a Device,
    summary: &'a mut BufWriter<File>,
    trace: &'a mut BufWriter<File>,
}

impl Trial<'_> {
    fn run(
        &mut self,
        phase: &str,
        cfg: &Config,
        data: &Dataset,
        run: Option<Run<'_>>,
    ) -> Result<Option<f32>> {
        let timer = Timer::start(self.device);
        let mut trace = Vec::new();
        let (best_epoch, test, screening, rate) = if let Some(run) = run {
            let report = fit(cfg, self.device, data, run, true, |row| {
                trace.push(Trace {
                    epoch: row.training.clone(),
                    best_epoch: row.best_epoch,
                    rate: row.used_rate,
                    next: Some(row.decision),
                    threshold: Some(row.error_limit.limit()),
                    gain: row
                        .paired_gain
                        .map(|(g, cut)| Ok((g.mean()?, cut)))
                        .transpose()?,
                });
                Ok(())
            })?;
            (
                report.best.epoch,
                report.test,
                report.lineage.map(|l| l.screening),
                Some(report.best.next_rate),
            )
        } else {
            let report = cfg.fit(
                self.device,
                data,
                &self.root.join(phase),
                false,
                true,
                |row| {
                    trace.push(Trace {
                        epoch: row.clone(),
                        best_epoch: 0,
                        rate: (row.epoch != 0).then_some(cfg.lr),
                        next: None,
                        threshold: None,
                        gain: None,
                    });
                    Ok(())
                },
            )?;
            (report.best_epoch, report.test, None, None)
        };
        let (seconds, peak, up, down) = timer.finish();
        let first = trace.first().ok_or("missing baseline")?;
        let last = trace.last().ok_or("missing final epoch")?;
        let best = trace
            .iter()
            .find(|row| row.epoch.epoch == best_epoch)
            .ok_or("missing best epoch")?;
        let (test_loss, accuracy, recall) =
            test.as_ref().map_or_else(Default::default, |metrics| {
                let (accuracy, recall) = classification(metrics);
                (format!("{:.8}", metrics.loss), accuracy, recall)
            });
        let number = |v: Option<f64>| v.map_or(String::new(), |v| format!("{v:.8}"));
        let [train, val, test] = data.counts;
        let updates = last.epoch.updates - first.epoch.updates;
        let majority = data.class_counts[0]
            .iter()
            .enumerate()
            .max_by_key(|&(class, count)| (count, std::cmp::Reverse(class)))
            .map(|(class, _)| data.class_counts[2][class] as f64 / test as f64);
        writeln!(
            self.summary,
            "{},{phase},{train},{val},{test},{},{},{updates},{},{best_epoch},{:.8},{test_loss},{accuracy},{recall},{},{},{},{},{seconds:.6},{peak},{up},{down},{:016x}",
            self.seed,
            cfg.epochs,
            last.epoch.epoch,
            first.epoch.updates,
            best.epoch.validation.loss,
            number(majority),
            number(best.threshold),
            screening.map_or(String::new(), |s| s.rows.to_string()),
            number(screening.map(|s| s.fraction)),
            data.fingerprint
        )?;
        for row in trace {
            let next = match row.next {
                Some(Decision::Continue { rate }) => rate.to_string(),
                Some(Decision::Stop(_)) => "plateau".into(),
                None => String::new(),
            };
            writeln!(
                self.trace,
                "{},{phase},{},{},{:.8},{},{},{next},{},{},{},{:.6}",
                self.seed,
                row.epoch.epoch,
                row.epoch.updates,
                row.epoch.validation.loss,
                if row.next.is_some() {
                    row.best_epoch.to_string()
                } else {
                    String::new()
                },
                number(row.rate.map(f64::from)),
                number(row.threshold),
                number(row.gain.map(|g| g.0)),
                number(row.gain.map(|g| g.1)),
                row.epoch.train_seconds
            )?;
        }
        self.summary.flush()?;
        self.trace.flush()?;
        Ok(rate)
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if !(3..=4).contains(&args.len()) {
        return Err("usage: adaptive_benchmark <concrete|wine-white|iris> <input> <new-output-dir> [device-index]".into());
    }
    let input = Input::kind(&args[0])?;
    let (schema, groups) = input.load(Path::new(&args[1]))?;
    let device = Device::new(DeviceOptions {
        device_index: args.get(3).map(|index| index.parse()).transpose()?,
        validation: env::var_os("VKTENSOR_VALIDATION").is_some(),
        ..DeviceOptions::default()
    })?;
    let output = Path::new(&args[2]);
    fs::create_dir(output)?;
    let mut summary = BufWriter::new(File::create(output.join("summary.csv"))?);
    let mut trace = BufWriter::new(File::create(output.join("epochs.csv"))?);
    fs::write(output.join("device.txt"), format!("{:#?}\n", device.info()))?;
    writeln!(
        summary,
        "seed,phase,train,val,test,epoch_cap,last_epoch,phase_steps,inherited_steps,best_epoch,val_loss,test_loss,accuracy,macro_recall,majority_test_accuracy,error_limit,screened,flag_rate,seconds,peak_vulkan_bytes,upload_bytes,download_bytes,data_fingerprint"
    )?;
    writeln!(
        trace,
        "seed,phase,epoch,global_step,val_loss,best_epoch,used_rate,next_decision,error_limit,gain,gain_cutoff,train_seconds"
    )?;
    for seed in SEEDS {
        let partitions = split(&groups, seed, input.rows);
        let [base, incoming, val, test] = &partitions;
        let root = output.join(seed.to_string());
        fs::create_dir(&root)?;
        let make = |parts: &[usize]| {
            Dataset::rows(
                parts
                    .iter()
                    .flat_map(|&p| partitions[p].iter().cloned())
                    .collect(),
                schema.clone(),
                Partition::Counts([
                    parts[..parts.len() - 2]
                        .iter()
                        .map(|&p| partitions[p].len())
                        .sum(),
                    val.len(),
                    test.len(),
                ]),
            )
        };
        let shard = root.join("incoming.csv");
        let mut file = BufWriter::new(File::create(&shard)?);
        for row in incoming {
            writeln!(file, "{}", row.join(","))?;
        }
        file.flush()?;
        drop(file);
        let parent = make(&[0, 2, 3])?;
        let scratch = make(&[0, 1, 2, 3])?;
        let parent_dir = root.join("parent");
        let child_dir = root.join("extension");
        let scratch_dir = root.join("adaptive-scratch");
        let parent_config = Config {
            hidden: 32,
            batch: BATCH,
            seed,
            lr: input.lr,
            epochs: PARENT_EPOCHS,
            mode: Mode::Streaming {
                chunk: 256,
                shuffle: true,
            },
            ..Config::default()
        };
        let full_batches = (base.len() + incoming.len()).div_ceil(BATCH) as u64;
        let scratch_cap =
            CHILD_EPOCHS + PARENT_EPOCHS * base.len().div_ceil(BATCH) as u64 / full_batches;
        let scratch_config = Config {
            epochs: scratch_cap,
            ..parent_config.clone()
        };
        let mut trial = Trial {
            seed,
            root: &root,
            device: &device,
            summary: &mut summary,
            trace: &mut trace,
        };
        if seed == 29 {
            trial.run("fixed-scratch", &scratch_config, &scratch, None)?;
            trial.run(
                "adaptive-scratch",
                &scratch_config,
                &scratch,
                Some(Run::Start(&scratch_dir)),
            )?;
        }
        let lr = trial
            .run(
                "parent",
                &parent_config,
                &parent,
                Some(Run::Start(&parent_dir)),
            )?
            .ok_or("missing parent rate")?;
        let child = parent.with_training_shards(
            &[shard],
            Column::Index(input.features + 1),
            Some(Column::Index(input.features + 2)),
            1024 * 1024,
        )?;
        trial.run(
            "extension",
            &Config {
                epochs: CHILD_EPOCHS,
                lr,
                ..parent_config.clone()
            },
            &child,
            Some(Run::Extend {
                dir: &child_dir,
                parent: &parent_dir,
                parent_config: &parent_config,
            }),
        )?;
        if seed != 29 {
            trial.run(
                "adaptive-scratch",
                &scratch_config,
                &scratch,
                Some(Run::Start(&scratch_dir)),
            )?;
            trial.run("fixed-scratch", &scratch_config, &scratch, None)?;
        }
    }
    if device.validation_errors() != 0 {
        return Err(format!("{} Vulkan validation errors", device.validation_errors()).into());
    }
    Ok(())
}
