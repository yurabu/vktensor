use crate::{AdamW, Config, Dataset, Mode, Optimizer, Reports, Result, TrainingModel, report::Run};
use std::{path::Path, time::Instant};
use vktensor::checkpoint;

const MODELS: [TrainingModel; 3] = [
    TrainingModel::Mlp,
    TrainingModel::FixedRbf,
    TrainingModel::TrainableRbf,
];
const LIMIT: usize = 128 << 20;
const CHUNK: usize = 65_536;
const PREFIX: usize = 262_144;
const GRID: [f32; 3] = [0.0003, 0.001, 0.003];

pub fn run(command: &str, reports: &Reports, path: &Path) -> Result<()> {
    match command {
        "mnist-pilot" | "mnist-rbf-pilot" | "mnist-rbf-cluster-pilot" | "mnist-score" => {
            let data = Dataset::mnist(path, 0)?;
            reports.dataset(&data)?;
            match command {
                "mnist-pilot" => pilot(reports, &data),
                "mnist-rbf-pilot" => rbf_pilot(reports, &data, false),
                "mnist-rbf-cluster-pilot" => rbf_pilot(reports, &data, true),
                _ => score(reports, &data),
            }
        }
        "higgs" | "higgs-resume" => higgs(reports, path, command == "higgs-resume"),
        "perf" => perf(reports, path),
        _ => Err("unknown command; see --help".into()),
    }
}

fn reference() -> Config {
    Config {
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
        host_limit: 1024 << 20,
        device_limit: 1024 << 20,
    }
}

fn rbf_pilot(r: &Reports, data: &Dataset, clustered: bool) -> Result<()> {
    r.append(
        "rbf-trials.csv",
        "run,clustered,width_scale,best_epoch,validation_ce,validation_accuracy",
    )?;
    for model in [TrainingModel::FixedRbf, TrainingModel::TrainableRbf] {
        let scales: &[f32] = if clustered {
            &[0.25, 0.5]
        } else {
            &[0.25, 0.5, 1., 2.]
        };
        for &width in scales {
            let id = format!("width-{model:?}-{width}");
            let cfg = Config {
                model,
                lr: 0.003,
                rbf_width_scale: width,
                rbf_kmeans: clustered,
                ..reference()
            };
            let run = r.fit(&id, &cfg, data, false, false, Instant::now())?;
            let best = run
                .history
                .iter()
                .find(|row| row.epoch == run.report.best_epoch)
                .ok_or("missing selected validation epoch")?;
            let acc = best.accuracy.ok_or("missing validation accuracy")?;
            r.append(
                "rbf-trials.csv",
                format_args!(
                    "{id},{clustered},{width},{},{},{acc}",
                    best.epoch, best.loss
                ),
            )?;
        }
    }
    Ok(())
}

fn pilot(r: &Reports, data: &Dataset) -> Result<()> {
    r.append("trials.csv", "run,lr,best_validation_ce,best_epoch,status")?;
    let mut failed = false;
    for model in MODELS {
        for lr in GRID {
            let id = format!("pilot-{model:?}-{lr}");
            let cfg = Config {
                model,
                lr,
                ..reference()
            };
            match r.fit(&id, &cfg, data, false, false, Instant::now()) {
                Ok(run) => {
                    let epoch = run.report.best_epoch;
                    let loss = run
                        .history
                        .iter()
                        .find(|v| v.epoch == epoch)
                        .ok_or("missing selected validation epoch")?
                        .loss;
                    r.append("trials.csv", format_args!("{id},{lr},{loss},{epoch},ok"))?;
                }
                Err(e) => {
                    failed = true;
                    r.failure(&id, e.as_ref())?;
                    r.append("trials.csv", format_args!("{id},{lr},,,failed"))?;
                }
            }
        }
    }
    if failed {
        return Err("one or more pilot trials failed".into());
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct FrozenModel {
    rate: f32,
    gate: f64,
    width_scale: f32,
    clustered: bool,
}

// Read only a reviewed, build-time freeze in the spec, never runtime tuning flags.
fn freeze(spec: &str, fingerprint: u64, split: u64) -> Result<[FrozenModel; 3]> {
    let mut markers = spec.lines().filter_map(|line| {
        line.strip_prefix("CLASS-04-FROZEN-V2 ")
            .map(|line| (line, true))
            .or_else(|| {
                line.strip_prefix("CLASS-04-FROZEN-V1 ")
                    .map(|line| (line, false))
            })
    });
    let (line, with_init) = markers
        .next()
        .ok_or("CLASS-04 unverified: pilot and freeze the specification before test scoring")?;
    let prefix = format!("{fingerprint:016x} {split:016x} ");
    let mut fields = line
        .strip_prefix(&prefix)
        .ok_or("frozen dataset/split mismatch")?
        .split_whitespace();
    let mut values = [FrozenModel::default(); 3];
    for (i, setting) in values.iter_mut().enumerate() {
        setting.rate = fields
            .next()
            .ok_or("missing frozen learning rate")?
            .parse()?;
        setting.gate = fields
            .next()
            .ok_or("missing frozen accuracy gate")?
            .parse()?;
        if !GRID.contains(&setting.rate) || !(0. < setting.gate && setting.gate <= 1.) {
            return Err("invalid frozen rate or gate".into());
        }
        setting.width_scale = 1.;
        if with_init && i != 0 {
            setting.width_scale = fields
                .next()
                .ok_or("missing frozen Gaussian width scale")?
                .parse()?;
            if !setting.width_scale.is_finite() || setting.width_scale <= 0. {
                return Err("invalid frozen Gaussian width scale".into());
            }
            setting.clustered = match fields.next() {
                Some("sample") => false,
                Some("kmeans") => true,
                _ => return Err("invalid frozen Gaussian center method".into()),
            };
        }
    }
    if markers.next().is_some() || fields.next().is_some() {
        return Err("ambiguous CLASS-04 freeze".into());
    }
    if values[1].width_scale != values[2].width_scale || values[1].clustered != values[2].clustered
    {
        return Err("CLASS-04 requires paired Gaussian initialization".into());
    }
    Ok(values)
}

fn states_match(a: &Path, b: &Path) -> Result<bool> {
    let a = checkpoint::load(a)?.state;
    let b = checkpoint::load(b)?.state;
    Ok(a.updates == b.updates
        && [
            (a.parameters, b.parameters),
            (a.first_moments, b.first_moments),
            (a.second_moments, b.second_moments),
        ]
        .iter()
        .all(|(x, y)| {
            x.len() == y.len()
                && x.iter()
                    .zip(y)
                    .all(|(u, v)| (u - v).abs() <= 1e-4 + 1e-3 * u.abs())
        }))
}

fn agreement(a: &Run, b: &Run) -> bool {
    let close = |x: f64, y: f64| (x - y).abs() <= 1e-4 + 1e-3 * x.abs();
    let (Some(test), Some(other)) = (&a.report.test, &b.report.test) else {
        return false;
    };
    a.report.best_epoch == b.report.best_epoch
        && close(test.loss, other.loss)
        && test.confusion == other.confusion
        && a.history.len() == b.history.len()
        && a.history.iter().zip(&b.history).all(|(x, y)| {
            x.epoch == y.epoch
                && x.updates == y.updates
                && close(x.loss, y.loss)
                && x.accuracy == y.accuracy
        })
}

fn score(r: &Reports, data: &Dataset) -> Result<()> {
    let frozen = freeze(
        include_str!("../../docs/specs/m4-scalable-training.md"),
        data.fingerprint,
        data.split_id,
    )?;
    r.append("crossings.csv", "run,target,epoch,updates,train_s")?;
    r.append(
        "gates.csv",
        "model,completed,median_accuracy,target,stream_agreement,passed",
    )?;
    let mut passed = true;
    for (model, setting) in MODELS.into_iter().zip(frozen) {
        let target = setting.gate;
        let mut scores = Vec::new();
        let mut paired = false;
        let mut first = None;
        for (seed, streaming) in [(0, false), (1, false), (2, false), (0, true)] {
            let mode = if streaming {
                Mode::Streaming {
                    chunk: 4096,
                    shuffle: false,
                }
            } else {
                Mode::Resident
            };
            let id = format!(
                "{model:?}-{seed}-{}",
                if streaming { "stream" } else { "resident" }
            );
            let cfg = Config {
                model,
                lr: setting.rate,
                rbf_width_scale: setting.width_scale,
                rbf_kmeans: setting.clustered,
                seed,
                mode,
                ..reference()
            };
            match r.fit(&id, &cfg, data, false, true, Instant::now()) {
                Ok(run) => {
                    let crossing = run
                        .history
                        .iter()
                        .find(|v| v.accuracy.is_some_and(|a| a >= target))
                        .map(|v| format!("{},{},{}", v.epoch, v.updates, v.seconds))
                        .unwrap_or_else(|| "not reached,,".into());
                    r.append("crossings.csv", format_args!("{id},{target},{crossing}"))?;
                    if streaming {
                        let resident = r.root.join(format!("{model:?}-0-resident"));
                        let stream = r.root.join(&id);
                        let best = format!("best-{}.vkt", run.report.best_epoch);
                        paired = first.as_ref().is_some_and(|a| agreement(a, &run))
                            && states_match(
                                &resident.join("latest.vkt"),
                                &stream.join("latest.vkt"),
                            )?
                            && states_match(&resident.join(&best), &stream.join(&best))?;
                    } else {
                        scores.push(
                            run.report
                                .test
                                .as_ref()
                                .and_then(|m| m.accuracy)
                                .ok_or("no test accuracy")?,
                        );
                        if seed == 0 {
                            first = Some(run);
                        }
                    }
                }
                Err(e) => r.failure(&id, e.as_ref())?,
            }
        }
        scores.sort_by(f64::total_cmp);
        let median = (scores.len() == 3).then(|| scores[1]);
        let ok = paired && median.is_some_and(|v| v >= target);
        r.append(
            "gates.csv",
            format_args!(
                "{model:?},{},{},{target},{paired},{ok}",
                scores.len(),
                median
                    .map(|m| m.to_string())
                    .unwrap_or_else(|| "unverified".into())
            ),
        )?;
        passed &= ok;
    }
    if !passed {
        return Err("CLASS-04 gate or agreement failure".into());
    }
    Ok(())
}

fn higgs(r: &Reports, path: &Path, resume: bool) -> Result<()> {
    let start = Instant::now();
    if resume {
        let previous = checkpoint::load(r.root.join("run").join("latest.vkt"))?;
        if !(2..=3).contains(&previous.next_epoch) {
            return Err("expected an incomplete HIGGS run through at least epoch one".into());
        }
    }
    let data = Dataset::higgs(path)?;
    r.dataset(&data)?;
    let cfg = Config {
        epochs: if resume { 3 } else { 1 },
        batch: 1024,
        mode: Mode::Streaming {
            chunk: CHUNK,
            shuffle: true,
        },
        host_limit: LIMIT,
        device_limit: LIMIT,
        ..reference()
    };
    let run = r.fit("run", &cfg, &data, resume, resume, start)?;
    let m = &run.report.memory;
    if data.counts != [10_000_000, 500_000, 500_000]
        || m.host > LIMIT
        || m.device > LIMIT
        || run.report.last_epoch != cfg.epochs
        || run.history.last().map(|v| u64::from(v.updates)) != Some(9766 * cfg.epochs)
    {
        return Err("HIGGS count, budget or update failure".into());
    }
    if resume {
        let train = &data.class_counts[0];
        let majority = usize::from(train[1] > train[0]);
        let baseline = data.class_counts[2][majority] as f64 / data.counts[2] as f64;
        let accuracy = run
            .report
            .test
            .and_then(|m| m.accuracy)
            .ok_or("no test accuracy")?;
        r.append("gates.csv", "majority_class,baseline,accuracy,passed")?;
        r.append(
            "gates.csv",
            format_args!("{majority},{baseline},{accuracy},{}", accuracy > baseline),
        )?;
        if accuracy <= baseline {
            return Err("HIGGS did not beat training majority".into());
        }
    } else {
        eprintln!("Epoch one saved. Continue in a new process with higgs-resume.");
    }
    Ok(())
}

const SWEEP: [(usize, usize); 6] = [
    (32, 128),
    (256, 128),
    (1024, 128),
    (2048, 128),
    (1024, 64),
    (1024, 512),
];
const COUNTERS: [&str; 13] = [
    "samples_s",
    "updates_s",
    "compute_samples_s",
    "compute_updates_s",
    "train_s",
    "compute_s",
    "upload_bytes",
    "upload_s",
    "submission_s",
    "tracked_peak_bytes",
    "pass_wall_s",
    "host_wait_s",
    "status_s",
];
const ACTIVITY: [&str; 11] = [
    "allocations",
    "pipeline_creations",
    "idle_calls",
    "host_waits",
    "command_recordings",
    "completion_polls",
    "transfer_submissions",
    "compute_submissions",
    "descriptor_writes",
    "push_constant_bytes",
    "download_bytes",
];

fn range<T: std::fmt::Display + PartialOrd>(mut values: [T; 3]) -> String {
    values.sort_by(|a, b| a.partial_cmp(b).expect("finite counters"));
    format!("{},{},{}", values[0], values[1], values[2])
}

fn gpu_range(values: [Option<f64>; 3]) -> String {
    match values {
        [Some(a), Some(b), Some(c)] => range([a, b, c]),
        _ => "unavailable,unavailable,unavailable".into(),
    }
}

fn pass_headers(r: &Reports) -> Result<()> {
    r.append(
        "passes.csv",
        format_args!(
            "run,pass,{},gpu_s,{}",
            COUNTERS.join(","),
            ACTIVITY.join(",")
        ),
    )?;
    r.append("aggregate.csv", "run,counter,min,median,max")?;
    Ok(())
}

fn measure(r: &Reports, id: &str, cfg: &Config, data: &Dataset) -> Result<()> {
    r.plan(id, cfg, data)?;
    let rows = data.counts[0];
    let mut passes = [[0.; COUNTERS.len()]; 3];
    let mut gpu = [None; 3];
    let mut activity = [[0; ACTIVITY.len()]; 3];
    let mut unexpected_sync = false;
    for (index, counters) in passes.iter_mut().enumerate() {
        r.device.peak_allocated_bytes(true);
        let start = Instant::now();
        let e = cfg.measure(r.device, data, 10)?;
        let wall = start.elapsed().as_secs_f64();
        if e.updates as usize != rows.div_ceil(cfg.batch)
            || e.train_seconds <= 0.
            || e.compute_seconds <= 0.
        {
            return Err("incomplete or untimed pass".into());
        }
        *counters = [
            rows as f64 / e.train_seconds,
            e.updates as f64 / e.train_seconds,
            rows as f64 / e.compute_seconds,
            e.updates as f64 / e.compute_seconds,
            e.train_seconds,
            e.compute_seconds,
            e.upload_bytes as f64,
            e.upload_seconds,
            e.submission_seconds,
            r.device.peak_allocated_bytes(false) as f64,
            wall,
            e.host_wait_seconds,
            e.status_seconds,
        ];
        gpu[index] = e.gpu_seconds;
        activity[index] = [
            e.allocations,
            e.pipeline_creations,
            e.idle_calls,
            e.host_waits,
            e.command_recordings,
            e.completion_polls,
            e.transfer_submissions,
            e.compute_submissions,
            e.descriptor_writes,
            e.push_constant_bytes,
            e.download_bytes,
        ];
        let submissions = e.compute_submissions + e.transfer_submissions;
        unexpected_sync |= e.compute_submissions != u64::from(e.updates)
            || e.host_waits != submissions
            || e.command_recordings != submissions
            || e.download_bytes != 2 * size_of::<f32>() as u64
            || (cfg.mode == Mode::Resident && (e.transfer_submissions != 1 || e.upload_bytes != 0));
        let values = counters
            .iter()
            .map(f64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let activity_values = activity[index]
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let seconds = e
            .gpu_seconds
            .map(|v| v.to_string())
            .unwrap_or_else(|| "unavailable".into());
        r.append(
            "passes.csv",
            format_args!("{id},{index},{values},{seconds},{activity_values}"),
        )?;
    }
    for (i, name) in COUNTERS.iter().enumerate() {
        r.append(
            "aggregate.csv",
            format_args!("{id},{name},{}", range(passes.map(|p| p[i]))),
        )?;
    }
    r.append(
        "aggregate.csv",
        format_args!("{id},gpu_s,{}", gpu_range(gpu)),
    )?;
    for (i, name) in ACTIVITY.iter().enumerate() {
        r.append(
            "aggregate.csv",
            format_args!("{id},{name},{}", range(activity.map(|p| p[i]))),
        )?;
    }
    if activity.iter().any(|row| row[..3] != [0; 3]) {
        return Err("unexpected allocation, pipeline creation or idle call after warm-up".into());
    }
    if unexpected_sync {
        return Err(
            "unexpected submission, wait, recording or transfer counts during M4 pass".into(),
        );
    }
    Ok(())
}

fn perf(r: &Reports, path: &Path) -> Result<()> {
    let start = Instant::now();
    let data = Dataset::higgs_prefix(path, PREFIX)?;
    let preprocessing = start.elapsed().as_secs_f64();
    r.dataset(&data)?;
    r.append(
        "metadata.txt",
        format_args!("warmup_updates=10\npreprocessing_s={preprocessing}\ngpu_seconds=passes.csv:gpu_s (Vulkan timestamps when supported)"),
    )?;
    pass_headers(r)?;
    let mut failed = false;
    for model in MODELS {
        for (batch, hidden) in SWEEP {
            for (name, mode) in [
                ("resident", Mode::Resident),
                (
                    "stream",
                    Mode::Streaming {
                        chunk: CHUNK,
                        shuffle: false,
                    },
                ),
            ] {
                let id = format!("{model:?}-{batch}-{hidden}-{name}");
                let cfg = Config {
                    model,
                    batch,
                    hidden,
                    mode,
                    epochs: 1,
                    ..reference()
                };
                let result = measure(r, &id, &cfg, &data).and_then(|()| {
                    // A distinct end-to-end pass includes preprocessing, evaluation and checkpoint I/O.
                    let start = Instant::now();
                    let fresh = Dataset::higgs_prefix(path, PREFIX)?;
                    if fresh.fingerprint != data.fingerprint || fresh.split_id != data.split_id {
                        return Err("HIGGS changed between passes".into());
                    }
                    r.fit(&id, &cfg, &fresh, false, true, start)
                });
                if let Err(e) = result {
                    failed = true;
                    r.failure(&id, e.as_ref())?;
                }
            }
        }
    }
    if failed {
        return Err("PERF-04 incomplete".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn measured_pass_reports_match_their_headers_and_aggregates() -> Result<()> {
        use std::{env, fs};
        use vktensor::{
            Device, DeviceOptions,
            dataset::{Column, Partition, Schema, Task},
        };

        let device = Device::new(DeviceOptions {
            validation: env::var_os("VKTENSOR_VALIDATION").is_some(),
            ..DeviceOptions::default()
        })?;
        let data = Dataset::rows(
            (0..4_007)
                .map(|i| vec![i.to_string(), (i % 3).to_string()])
                .collect(),
            Schema {
                header: false,
                features: vec![Column::Index(0)],
                target: Column::Index(1),
                task: Task::Regression,
            },
            Partition::Counts([3_999, 4, 4]),
        )?;
        let cfg = Config {
            batch: 4,
            hidden: 5,
            ..Config::default()
        };
        let root = env::temp_dir().join(format!("vktensor-m4-pass-{}", std::process::id()));
        fs::create_dir(&root)?;
        let result = (|| -> Result<_> {
            let reports = Reports::new(&device, &root, false)?;
            pass_headers(&reports)?;
            measure(&reports, "fixture", &cfg, &data)?;
            let dir = root.join("reports-0");
            Ok((
                fs::read_to_string(dir.join("passes.csv"))?,
                fs::read_to_string(dir.join("aggregate.csv"))?,
            ))
        })();
        fs::remove_dir_all(&root)?;
        let (passes, aggregate) = result?;
        let mut lines = passes.lines();
        let header: Vec<_> = lines.next().unwrap().split(',').collect();
        let passes: Vec<_> = lines
            .map(|line| line.split(',').collect::<Vec<_>>())
            .collect();
        assert_eq!(passes.len(), 3);
        assert!(passes.iter().all(|row| row.len() == header.len()));
        for (counter, value) in [
            ("compute_submissions", "1000"),
            ("host_waits", "1001"),
            ("transfer_submissions", "1"),
            ("download_bytes", "8"),
        ] {
            let col = header.iter().position(|&name| name == counter).unwrap();
            assert!(passes.iter().all(|row| row[col] == value));
            let expected = format!("fixture,{counter},{value},{value},{value}");
            assert!(aggregate.lines().any(|line| line == expected));
        }
        assert_eq!(device.validation_errors(), 0);
        Ok(())
    }

    #[test]
    fn gpu_range_requires_three_timestamped_passes() {
        assert_eq!(gpu_range([Some(3.), Some(1.), Some(2.)]), "1,2,3");
        assert_eq!(
            gpu_range([Some(1.), None, Some(2.)]),
            "unavailable,unavailable,unavailable"
        );
    }

    #[test]
    fn scoring_requires_one_exact_freeze() {
        let line =
            "CLASS-04-FROZEN-V1 000000000000000a 000000000000000b 0.001 0.95 0.003 0.85 0.001 0.90";
        let fixed = FrozenModel {
            rate: 0.003,
            gate: 0.85,
            width_scale: 1.,
            clustered: false,
        };
        assert_eq!(freeze(line, 10, 11).unwrap()[1], fixed);
        assert!(freeze("", 10, 11).is_err());
        assert!(freeze(line, 11, 11).is_err());
        assert!(freeze(line, 10, 10).is_err());
        assert!(freeze(&format!("{line}\n{line}"), 10, 11).is_err());
        assert!(freeze(&line.replace("0.95", "NaN"), 10, 11).is_err());
        let v2 = "CLASS-04-FROZEN-V2 000000000000000a 000000000000000b 0.001 0.95 0.003 0.85 0.25 kmeans 0.001 0.90 0.25 kmeans";
        assert_eq!(
            freeze(v2, 10, 11).unwrap()[1],
            FrozenModel {
                width_scale: 0.25,
                clustered: true,
                ..fixed
            }
        );
        assert!(freeze(&v2.replace("0.25", "0"), 10, 11).is_err());
        assert!(freeze(&v2.replace("0.90 0.25", "0.90 0.5"), 10, 11).is_err());
    }
}
