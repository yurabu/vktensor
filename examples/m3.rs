#[path = "m3/data.rs"]
mod data;
#[allow(dead_code)]
#[path = "m2/data.rs"]
mod m2_data;
#[path = "m3/metrics.rs"]
mod metrics;
#[path = "m2/training.rs"]
mod training;
#[path = "m3/workflow.rs"]
mod workflow;

use data::{Data, Split, parse_features};
use m2_data::{checksum, invalid};
use std::{
    collections::BTreeMap,
    env,
    ffi::OsString,
    fs,
    io::{BufWriter, Write},
    path::PathBuf,
    process::Command,
    time::Instant,
};
use vktensor::{AdamW, Device, DeviceOptions, Optimizer, TrainingModel, TrainingPlan, checkpoint};
use workflow::{KEY_COLUMNS, Run, Settings, Summary, key, model_name, optimizer_name};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const HELP: &str = "\
cargo run --release --example m3 -- <train|resume|predict|benchmark> [options]
train:     --dataset <iris|concrete|smoke|smoke-regression> [--data FILE] --out DIR
           [--model <mlp|fixed-rbf|trainable-rbf>] [--optimizer <sgd|adamw>]
           [--epochs N] [--stop-after N] [--batch N] [--hidden N] [--seed N] [--lr RATE]
resume:    --dataset NAME [--data FILE] --out DIR --epochs TOTAL [--stop-after N]
predict:   --checkpoint FILE --input CSV [--output CSV]
benchmark: --iris FILE --concrete FILE --out DIR [--epochs N] [--seeds N] [--hidden N]
All modes: [--validation] [--allow-software] [--device N]
Predict from a best-<epoch>.vkt for validation-selected predictions. See examples/m3/README.md.";

#[derive(Default)]
struct Args(BTreeMap<String, OsString>);

impl Args {
    fn take(&mut self, option: &str) -> Option<OsString> {
        self.0.remove(option)
    }

    fn text(&mut self, option: &str) -> Result<Option<String>> {
        self.take(option)
            .map(|v| {
                v.into_string()
                    .map_err(|_| invalid(format!("non-Unicode {option}")).into())
            })
            .transpose()
    }

    fn value<T: std::str::FromStr>(&mut self, option: &str, default: Option<T>) -> Result<T> {
        match self.text(option)? {
            Some(v) => v
                .parse()
                .map_err(|_| invalid(format!("invalid {option}: {v}")).into()),
            None => default.ok_or_else(|| invalid(format!("specify {option}")).into()),
        }
    }

    fn path(&mut self, option: &str) -> Result<PathBuf> {
        self.take(option)
            .map(PathBuf::from)
            .ok_or_else(|| invalid(format!("specify {option}")).into())
    }

    fn device_options(&mut self) -> Result<DeviceOptions> {
        Ok(DeviceOptions {
            allow_software: self.take("--allow-software").is_some(),
            validation: self.take("--validation").is_some()
                || env::var("VKTENSOR_VALIDATION").as_deref() == Ok("1"),
            device_index: self.text("--device")?.map(|v| v.parse()).transpose()?,
        })
    }

    fn finish(&self) -> Result<()> {
        if let Some((flag, _)) = self.0.first_key_value() {
            return Err(invalid(format!("unsupported option {flag}")).into());
        }
        Ok(())
    }
}

fn parse_args() -> Result<Option<(String, Args)>> {
    let mut args = env::args_os().skip(1);
    let Some(mode) = args.next() else {
        return Ok(None);
    };
    if mode == "--help" || mode == "-h" {
        return Ok(None);
    }
    let mut options = Args::default();
    while let Some(flag) = args.next() {
        let flag = flag
            .into_string()
            .map_err(|_| invalid("non-Unicode flag"))?;
        if flag == "--help" || flag == "-h" {
            return Ok(None);
        }
        if !flag.starts_with("--") {
            return Err(invalid(format!("unexpected argument {flag}")).into());
        }
        let value = match flag.as_str() {
            "--allow-software" | "--validation" => OsString::new(),
            _ => args
                .next()
                .ok_or_else(|| invalid(format!("specify a value for {flag}")))?,
        };
        if options.0.insert(flag.clone(), value).is_some() {
            return Err(invalid(format!("duplicate argument {flag}")).into());
        }
    }
    Ok(Some((
        mode.into_string()
            .map_err(|_| invalid("non-Unicode mode"))?,
        options,
    )))
}

fn csv_quote(text: &str) -> String {
    format!(
        "\"{}\"",
        text.replace('"', "\"\"").replace(['\r', '\n'], " ")
    )
}

fn report(path: PathBuf, header: &str) -> Result<BufWriter<fs::File>> {
    let mut out = BufWriter::new(fs::File::create(path)?);
    writeln!(out, "{header}")?;
    Ok(out)
}

fn metadata(mut out: impl Write, device: &Device) -> Result<()> {
    let revision = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map_or_else(
            || "unknown".into(),
            |o| String::from_utf8_lossy(&o.stdout).trim().to_owned(),
        );
    let dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| !o.stdout.is_empty());
    writeln!(
        out,
        "revision={revision}\nworking_tree_dirty={dirty:?}\ndevice={:#?}",
        device.info()
    )?;
    writeln!(
        out,
        "debug_assertions={}\ncommand_args={:?}",
        cfg!(debug_assertions),
        env::args_os().collect::<Vec<_>>()
    )?;
    writeln!(
        out,
        "split_hash=fnv1a64\nshuffle_version={}\nsgd_grid={:?}\nadamw_grid={:?}\n\
        adamw={:?}\nbatch_order=paired by seed\nwarmup_updates=1 (benchmark only)\n\
        trials_per_run=3\ntrial_epochs=min(10, epochs)\nresident_equal_time_budget_seconds=1",
        checkpoint::SHUFFLE_VERSION,
        workflow::SGD_RATES,
        workflow::ADAMW_RATES,
        AdamW::default()
    )?;
    Ok(())
}

fn split_metadata(
    mut out: impl Write,
    data: &Data,
    split: &Split,
    settings: Settings,
) -> Result<()> {
    writeln!(
        out,
        "dataset={}\nsource={}\ndata_checksum={:016x}\nsplit_id={:016x}\n\
        seed={}\nfeatures={:?}\nclasses={:?}\nclass_counts_train_valid_test={:?}\nrows_train_valid_test={:?}\n\
        input_means={:?}\ninput_scales={:?}\ntarget={:?}",
        data.raw.name,
        data.raw.source,
        data.raw.checksum,
        split.prepared.split_id,
        settings.seed,
        data.features,
        data.classes,
        split.class_counts,
        split.prepared.parts.each_ref().map(|p| p.ids.len()),
        split
            .prepared
            .x_scale
            .iter()
            .map(|s| s.mean)
            .collect::<Vec<_>>(),
        split
            .prepared
            .x_scale
            .iter()
            .map(|s| s.sd)
            .collect::<Vec<_>>(),
        split.target
    )?;
    Ok(())
}

fn reference_inputs(epochs: u64, hidden: usize, batch: usize, stop: u64) -> Result<()> {
    if epochs == 0
        || hidden == 0
        || batch == 0
        || stop > epochs
        || hidden > 4096
        || batch > 4096
        || epochs > u64::from(u32::MAX)
    {
        return Err(invalid(
            "invalid epoch, batch or hidden budget (batch and hidden must be 1..=4096)",
        )
        .into());
    }
    Ok(())
}

fn train(mut args: Args, resume: bool) -> Result<()> {
    let start = Instant::now();
    let out = args.path("--out")?;
    let name = args.value::<String>("--dataset", None)?;
    let path = args.take("--data").map(PathBuf::from);
    let epochs = args.value("--epochs", if resume { None } else { Some(10) })?;
    let stop = args.value("--stop-after", Some(epochs))?;
    let options = args.device_options()?;
    let restored = if resume {
        let t = Instant::now();
        let c = checkpoint::load(out.join("latest.vkt"))?;
        Some((c, t.elapsed().as_secs_f64()))
    } else {
        None
    };
    let settings = if let Some((c, _)) = &restored {
        Settings::from_checkpoint(c, epochs, stop)
    } else {
        let model = match args.text("--model")?.as_deref().unwrap_or("mlp") {
            "mlp" => TrainingModel::Mlp,
            "fixed-rbf" => TrainingModel::FixedRbf,
            "trainable-rbf" => TrainingModel::TrainableRbf,
            _ => return Err(invalid("unsupported --model").into()),
        };
        let (optimizer, default_rate) =
            match args.text("--optimizer")?.as_deref().unwrap_or("adamw") {
                "sgd" => (Optimizer::Sgd, 0.01),
                "adamw" => (Optimizer::AdamW(AdamW::default()), 0.001),
                _ => return Err(invalid("unsupported --optimizer").into()),
            };
        Settings {
            model,
            optimizer,
            batch: args.value("--batch", Some(32))?,
            hidden: args.value("--hidden", Some(128))?,
            seed: args.value("--seed", Some(0))?,
            rate: args.value("--lr", Some(default_rate))?,
            epochs,
            stop,
        }
    };
    args.finish()?;
    reference_inputs(epochs, settings.hidden, settings.batch, stop)?;
    if !settings.rate.is_finite() || settings.rate <= 0. {
        return Err(invalid("--lr must be finite and positive").into());
    }
    let data = Data::load(&name, path.as_deref())?;
    let split = data.split(settings.seed)?;
    let device = Device::new(options)?;
    if !resume {
        fs::create_dir_all(&out)?;
        metadata(
            fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(out.join("metadata.txt"))?,
            &device,
        )?;
        split_metadata(
            fs::OpenOptions::new()
                .append(true)
                .open(out.join("metadata.txt"))?,
            &data,
            &split,
            settings,
        )?;
    }
    let run = Run {
        device: &device,
        data: &data,
        split: &split,
        settings,
        out: &out,
        prepare: start.elapsed().as_secs_f64(),
    };
    if let Some(summary) = run.execute(restored, None)? {
        let header = Summary::columns();
        let mut runs = report(out.join("runs.csv"), &header)?;
        writeln!(runs, "{}", summary.row)?;
        runs.flush()?;
        println!("{header}\n{}", summary.row);
    }
    Ok(())
}

fn predict(mut args: Args) -> Result<()> {
    let c = checkpoint::load_for_inference(args.path("--checkpoint")?)?;
    let input = args.path("--input")?;
    let output = args.take("--output").map(PathBuf::from);
    let options = args.device_options()?;
    args.finish()?;
    let text = fs::read_to_string(input)?;
    let mut normal = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let values = parse_features(line, c.inputs)
            .map_err(|e| invalid(format!("prediction input line {}: {e}", i + 1)))?;
        for (j, v) in values.into_iter().enumerate() {
            let value = ((f64::from(v) - c.input_means[j]) / c.input_scales[j]) as f32;
            if !value.is_finite() {
                return Err(invalid(format!(
                    "prediction input line {}: normalization overflow",
                    i + 1
                ))
                .into());
            }
            normal.push(value);
        }
    }
    if normal.is_empty() {
        return Err(invalid("empty prediction input").into());
    }
    let device = Device::new(options)?;
    // The default MSE/SGD plan predicts the same raw outputs with no optimizer storage.
    let plan = TrainingPlan::new(
        &device,
        c.model,
        c.batch_size,
        c.inputs,
        c.hidden,
        c.outputs,
        &c.parameters,
    )?;
    let n = normal.len() / c.inputs;
    let x = device.upload([n, c.inputs], &normal)?;
    let mut y = device.empty([c.batch_size, c.outputs])?;
    let mut out: Box<dyn Write> = match output {
        Some(path) => Box::new(BufWriter::new(fs::File::create(path)?)),
        None => Box::new(std::io::stdout().lock()),
    };
    match &c.target {
        checkpoint::Target::Regression { .. } => {
            let cols = (0..c.outputs)
                .map(|j| format!("prediction_{j}"))
                .collect::<Vec<_>>();
            writeln!(out, "row,{}", cols.join(","))?;
        }
        checkpoint::Target::Classification { classes } => {
            let cols = classes
                .iter()
                .map(|name| csv_quote(&format!("{name}_score")))
                .collect::<Vec<_>>();
            writeln!(out, "row,prediction,{}", cols.join(","))?;
        }
    }
    for start in (0..n).step_by(c.batch_size) {
        let valid = c.batch_size.min(n - start);
        plan.predict(&x, start, valid, &mut y)?;
        let output = y.download()?;
        for (offset, row) in output[..valid * c.outputs]
            .chunks_exact(c.outputs)
            .enumerate()
        {
            write!(out, "{}", start + offset)?;
            match &c.target {
                checkpoint::Target::Regression { means, scales } => {
                    for (j, &v) in row.iter().enumerate() {
                        let prediction = f64::from(v) * scales[j] + means[j];
                        if !prediction.is_finite() {
                            return Err(invalid("non-finite prediction").into());
                        }
                        write!(out, ",{prediction}")?;
                    }
                }
                checkpoint::Target::Classification { classes } => {
                    let (best, _, scores) = metrics::scores(row)?;
                    write!(out, ",{}", csv_quote(&classes[best]))?;
                    for score in scores {
                        write!(out, ",{score}")?;
                    }
                }
            }
            writeln!(out)?;
        }
    }
    if device.validation_errors() != 0 {
        return Err(invalid("Vulkan validation reported errors").into());
    }
    out.flush()?;
    Ok(())
}

fn stats(mut numbers: Vec<f64>) -> (f64, f64, f64) {
    if numbers.is_empty() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let n = numbers.len();
    let mean = numbers.iter().sum::<f64>() / n as f64;
    let sigma = if n == 1 {
        f64::NAN
    } else {
        (numbers.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt()
    };
    numbers.sort_by(f64::total_cmp);
    (mean, sigma, (numbers[(n - 1) / 2] + numbers[n / 2]) * 0.5)
}

fn benchmark(mut args: Args) -> Result<()> {
    let iris = args.path("--iris")?;
    let concrete = args.path("--concrete")?;
    let out = args.path("--out")?;
    let epochs = args.value("--epochs", Some(1000))?;
    let seeds = args.value("--seeds", Some(5_u64))?;
    let hidden = args.value("--hidden", Some(128))?;
    let options = args.device_options()?;
    args.finish()?;
    reference_inputs(epochs, hidden, 32, epochs)?;
    if seeds == 0 {
        return Err(invalid("benchmark needs at least one seed").into());
    }
    let reference = epochs == 1000
        && seeds == 5
        && hidden == 128
        && !options.validation
        && !cfg!(debug_assertions);
    let mut datasets = vec![];
    for (name, path) in [("iris", iris), ("concrete", concrete)] {
        let start = Instant::now();
        let data = Data::load(name, Some(&path))?;
        datasets.push((data, start.elapsed().as_secs_f64()));
    }
    let device = Device::new(options)?;
    fs::create_dir_all(&out)?;
    let mut meta = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out.join("metadata.txt"))?;
    metadata(&mut meta, &device)?;
    writeln!(
        meta,
        "reference_settings={reference}\nepochs={epochs}\nseeds={seeds}\nhidden={hidden}\nbatch=32"
    )?;
    let header = Summary::columns();
    let mut runs = report(out.join("runs.csv"), &header)?;
    let mut trials = report(
        out.join("trials.csv"),
        &format!("{KEY_COLUMNS},split_id,rate,epochs,validation_score,failed_step,error"),
    )?;
    let mut failures = report(
        out.join("failures.csv"),
        &format!("{KEY_COLUMNS},split_id,error"),
    )?;
    let mut aggregate = report(
        out.join("aggregate.csv"),
        "dataset,model,optimizer,attempted,completed,reached,metric,n,mean,sample_stddev,median",
    )?;
    let mut gates = report(
        out.join("gates.csv"),
        "dataset,model,optimizer,completed,expected,median_test,median_baseline,gate",
    )?;
    let (mut failed, mut missed_gates) = (0, 0);
    for (data, load_seconds) in datasets {
        let mut splits = vec![];
        for seed in 0..seeds {
            let t = Instant::now();
            let split = data.split(seed)?;
            splits.push((split, t.elapsed().as_secs_f64() + load_seconds));
        }
        for model in [
            TrainingModel::Mlp,
            TrainingModel::FixedRbf,
            TrainingModel::TrainableRbf,
        ] {
            for optimizer in [Optimizer::Sgd, Optimizer::AdamW(AdamW::default())] {
                let mut results = Vec::new();
                for (seed, (split, prepare)) in splits.iter().enumerate() {
                    let settings = Settings {
                        model,
                        optimizer,
                        batch: 32,
                        hidden,
                        seed: seed as u64,
                        rate: 0.,
                        epochs,
                        stop: epochs,
                    };
                    let run_out = out.join(format!(
                        "{}-{}-{}-seed{seed}",
                        data.raw.name,
                        model_name(model),
                        optimizer_name(optimizer)
                    ));
                    fs::create_dir(&run_out)?;
                    split_metadata(
                        fs::File::create(run_out.join("split.txt"))?,
                        &data,
                        split,
                        settings,
                    )?;
                    let run = Run {
                        device: &device,
                        data: &data,
                        split,
                        settings,
                        out: &run_out,
                        prepare: *prepare,
                    };
                    match run.execute(None, Some(&mut trials)) {
                        Ok(Some(summary)) => {
                            writeln!(runs, "{}", summary.row)?;
                            runs.flush()?;
                            println!(
                                "{}/{} seed {seed}: finished",
                                data.raw.name,
                                format_args!("{}/{}", model_name(model), optimizer_name(optimizer))
                            );
                            results.push(summary);
                        }
                        Ok(None) => unreachable!("benchmark runs the whole budget"),
                        Err(error) => {
                            failed += 1;
                            writeln!(
                                failures,
                                "{},{:016x},{}",
                                key(&data, settings),
                                split.prepared.split_id,
                                csv_quote(&error.to_string())
                            )?;
                            failures.flush()?;
                            eprintln!("{}: {error}", key(&data, settings));
                        }
                    }
                }
                let crossed = results.iter().filter(|r| r.crossing.is_some()).count();
                let group = format!(
                    "{},{},{},{seeds},{},{crossed}",
                    data.raw.name,
                    model_name(model),
                    optimizer_name(optimizer),
                    results.len()
                );
                let mut summarize = |name, values: Vec<_>| -> Result<()> {
                    let n = values.len();
                    let (mean, deviation, median) = stats(values);
                    writeln!(aggregate, "{group},{name},{n},{mean},{deviation},{median}")?;
                    Ok(())
                };
                let test_quality = results.iter().map(|r| r.quality).collect::<Vec<_>>();
                let baselines = results.iter().map(|r| r.baseline).collect::<Vec<_>>();
                let (_, _, test) = stats(test_quality.clone());
                let (_, _, baseline) = stats(baselines.clone());
                let classification = !data.classes.is_empty();
                let gate = if !reference || (classification && matches!(optimizer, Optimizer::Sgd))
                {
                    "unverified"
                } else if results.len() == seeds as usize
                    && if classification {
                        test >= 0.9 && test > baseline
                    } else {
                        test < baseline
                    }
                {
                    "passed"
                } else {
                    missed_gates += 1;
                    "failed"
                };
                writeln!(
                    gates,
                    "{},{},{},{},{seeds},{test},{baseline},{gate}",
                    data.raw.name,
                    model_name(model),
                    optimizer_name(optimizer),
                    results.len()
                )?;
                summarize("test_quality", test_quality)?;
                summarize("baseline", baselines)?;
                summarize(
                    "fixed_validation_quality",
                    results.iter().map(|r| r.fixed_quality).collect(),
                )?;
                summarize(
                    "resident_seconds",
                    results.iter().map(|r| r.resident).collect(),
                )?;
                summarize(
                    "end_to_end_seconds",
                    results.iter().map(|r| r.end_to_end).collect(),
                )?;
                summarize(
                    "target_epoch",
                    results
                        .iter()
                        .filter_map(|r| r.crossing.as_ref().map(|c| c.epoch()))
                        .collect(),
                )?;
                summarize(
                    "target_updates",
                    results
                        .iter()
                        .filter_map(|r| r.crossing.as_ref().map(|c| c.updates()))
                        .collect(),
                )?;
                summarize(
                    "target_resident_seconds",
                    results
                        .iter()
                        .filter_map(|r| r.crossing.as_ref().map(|c| c.seconds()))
                        .collect(),
                )?;
                let rows = results
                    .iter()
                    .map(|r| r.row.split(',').collect::<Vec<_>>())
                    .collect::<Vec<_>>();
                for (i, metric) in header.split(',').enumerate().filter(|(_, s)| {
                    s.starts_with("test_") && *s != "test_rows"
                        || s.ends_with("_bytes")
                        || s.starts_with("checkpoint_")
                }) {
                    summarize(
                        metric,
                        rows.iter().filter_map(|row| row[i].parse().ok()).collect(),
                    )?;
                }
                aggregate.flush()?;
                gates.flush()?;
            }
        }
    }
    for writer in [
        &mut trials,
        &mut runs,
        &mut failures,
        &mut aggregate,
        &mut gates,
    ] {
        writer.flush()?;
    }
    let mut checksums = fs::File::create(out.join("checksums.txt"))?;
    for name in [
        "metadata.txt",
        "runs.csv",
        "trials.csv",
        "failures.csv",
        "aggregate.csv",
        "gates.csv",
    ] {
        writeln!(
            checksums,
            "{:016x}  {name}",
            checksum(fs::read(out.join(name))?)
        )?;
    }
    if failed != 0 || missed_gates != 0 {
        return Err(invalid(format!(
            "{failed} runs failed and {missed_gates} reference learning gates missed; see reports"
        ))
        .into());
    }
    Ok(())
}

fn main() -> Result<()> {
    let Some((mode, args)) = parse_args()? else {
        println!("{HELP}");
        return Ok(());
    };
    match mode.as_str() {
        "train" => train(args, false),
        "resume" => train(args, true),
        "predict" => predict(args),
        "benchmark" => benchmark(args),
        _ => Err(invalid(format!("unknown mode {mode}\n{HELP}")).into()),
    }
}
