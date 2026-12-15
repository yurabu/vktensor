#[path = "m2/data.rs"]
mod data;

use data::{Dataset, Prepared, Rng, encode_rows, invalid};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};
use vktensor::{Batch, Device, DeviceOptions, Tensor, TrainingModel, TrainingPlan, WIDTH_FLOOR};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const MODELS: [(TrainingModel, &str); 3] = [
    (TrainingModel::Mlp, "mlp"),
    (TrainingModel::FixedRbf, "fixed-rbf"),
    (TrainingModel::TrainableRbf, "trainable-rbf"),
];
const RATES: [f32; 3] = [0.0025, 0.01, 0.025];

const HELP: &str = "\
cargo run --release --example m2_benchmark -- --out DIR [datasets] [options]
Datasets: --synthetic --concrete FILE --wine-red FILE --wine-white FILE --photo FILE
Options:  --epochs N --seeds N --hidden N --target-fraction F --time-budget-seconds S
          --resume continues a compatible interrupted output directory
Default:  synthetic if no dataset is selected, 1000 epochs, 5 seeds, hidden 128
          (Concrete also uses 32 and 512), target fraction 0.8, time budget 1 s.";

struct Settings {
    out: PathBuf,
    datasets: Vec<(&'static str, Option<PathBuf>)>,
    epochs: usize,
    seeds: u64,
    hidden: Option<usize>,
    target: f64,
    seconds: f64,
    resume: bool,
}

impl Settings {
    fn parse() -> Result<Option<Self>> {
        let mut args = env::args_os().skip(1);
        let mut out = None;
        let mut datasets = Vec::new();
        let (mut epochs, mut seeds, mut hidden) = (1000, 5, None);
        let (mut target, mut seconds) = (0.8, 1.);
        let mut resume = false;
        while let Some(flag) = args.next() {
            let flag = flag.to_str().ok_or_else(|| invalid("non-Unicode flag"))?;
            if flag == "--help" || flag == "-h" {
                println!("{HELP}");
                return Ok(None);
            }
            if flag == "--synthetic" {
                datasets.extend([("sine", None), ("surface", None)]);
                continue;
            }
            if flag == "--resume" {
                resume = true;
                continue;
            }
            let value = args
                .next()
                .ok_or_else(|| invalid(format!("missing value for {flag}")))?;
            let number = || {
                value
                    .to_str()
                    .ok_or_else(|| invalid(format!("invalid value for {flag}")))
            };
            match flag {
                "--out" => out = Some(PathBuf::from(value)),
                "--concrete" => datasets.push(("concrete", Some(value.into()))),
                "--wine-red" => datasets.push(("wine-red", Some(value.into()))),
                "--wine-white" => datasets.push(("wine-white", Some(value.into()))),
                "--photo" => datasets.push(("photo", Some(value.into()))),
                "--epochs" => epochs = number()?.parse()?,
                "--seeds" => seeds = number()?.parse()?,
                "--hidden" => hidden = Some(number()?.parse()?),
                "--target-fraction" => target = number()?.parse::<f64>()?,
                "--time-budget-seconds" => seconds = number()?.parse::<f64>()?,
                _ => return Err(invalid(format!("unknown option {flag}\n{HELP}")).into()),
            }
        }
        if epochs == 0
            || seeds == 0
            || hidden == Some(0)
            || !target.is_finite()
            || !(0. ..=1.).contains(&target)
            || target == 0.
            || !seconds.is_finite()
            || seconds <= 0.
        {
            return Err(invalid("epochs, seeds, hidden size, target fraction and time budget must be positive; target fraction <= 1").into());
        }
        if datasets.is_empty() {
            datasets.extend([("sine", None), ("surface", None)]);
        }
        for (i, (name, _)) in datasets.iter().enumerate() {
            if datasets[..i].iter().any(|(earlier, _)| earlier == name) {
                return Err(invalid(format!("duplicate dataset selection {name}")).into());
            }
        }
        let out = out.ok_or_else(|| invalid(format!("specify --out DIR\n{HELP}")))?;
        Ok(Some(Self {
            out,
            datasets,
            epochs,
            seeds,
            hidden,
            target,
            seconds,
            resume,
        }))
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn batches(rows: usize, batch: usize, seed: u64, epoch: usize) -> impl Iterator<Item = Batch> {
    let mut rng = Rng(seed.wrapping_add((epoch as u64).wrapping_mul(0xda942042e4dd58b5)));
    let start = rng.index(rows);
    // Bound the stride so the GPU's local batch index fits in a u32.
    let max_stride = (rows - 1)
        .min((u32::MAX as usize - (rows - 1)) / batch)
        .max(1);
    let stride = loop {
        let stride = 1 + rng.index(max_stride);
        if gcd(stride, rows) == 1 {
            break stride;
        }
    };
    (0..rows).step_by(batch).map(move |offset| Batch {
        start: ((start as u64 + offset as u64 * stride as u64) % rows as u64) as usize,
        stride,
        valid: batch.min(rows - offset),
    })
}

fn initial(
    model: TrainingModel,
    data: &Dataset,
    train: &data::Partition,
    h: usize,
    seed: u64,
) -> Vec<f32> {
    let mut rng = Rng(seed ^ 0x32bc3342);
    let mut p = Vec::new();
    if model == TrainingModel::Mlp {
        p.extend((0..data.d * h).map(|_| rng.normal() * (2. / data.d as f32).sqrt()));
        p.resize((data.d + 1) * h, 0.);
    } else {
        for _ in 0..h {
            let row = rng.index(train.ids.len());
            p.extend_from_slice(&train.x[row * data.d..(row + 1) * data.d]);
        }
        let mut widths: Vec<_> = p
            .chunks_exact(data.d)
            .map(|a| {
                let closest = p
                    .chunks_exact(data.d)
                    .map(|b| {
                        a.iter()
                            .zip(b)
                            .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
                            .sum::<f64>()
                    })
                    .filter(|&d| d > 0.)
                    .fold(f64::INFINITY, f64::min);
                if closest.is_finite() {
                    (2. * closest.sqrt()).max(0.1) as f32
                } else {
                    1.
                }
            })
            .collect();
        if model == TrainingModel::TrainableRbf {
            for value in &mut widths {
                let effective = f64::from(*value - WIDTH_FLOOR);
                *value = (effective + (-(-effective).exp_m1()).ln()) as f32;
            }
        }
        p.extend(widths);
    }
    let mut head = Rng(seed ^ 0x86d143aa);
    p.extend((0..h * data.o).map(|_| head.normal() * (1. / h as f32).sqrt()));
    p.resize(p.len() + data.o, 0.);
    p
}

#[derive(Clone, Copy, Default)]
struct Metrics {
    mse: f64,
    mae: f64,
    r2: Option<f64>,
}

impl Metrics {
    fn rmse(self) -> f64 {
        self.mse.sqrt()
    }
}

fn errors(predictions: impl Iterator<Item = f64>, truth: &[f64]) -> Result<Metrics> {
    let mean = truth.iter().sum::<f64>() / truth.len() as f64;
    let mut squared = 0.;
    let mut absolute = 0.;
    for (predict, &actual) in predictions.zip(truth) {
        if !predict.is_finite() {
            return Err(invalid("non-finite prediction during evaluation").into());
        }
        let delta = predict - actual;
        squared += delta * delta;
        absolute += delta.abs();
    }
    let total = truth
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>();
    let n = truth.len() as f64;
    Ok(Metrics {
        mse: squared / n,
        mae: absolute / n,
        r2: (total > 0.).then(|| 1. - squared / total),
    })
}

struct GpuData {
    x: [Tensor; 3],
    t: Tensor,
    output: Tensor,
    loss: Tensor,
    truth: [Vec<f64>; 3],
    batch: usize,
}

impl GpuData {
    fn new(device: &Device, data: &Dataset, split: &Prepared, batch: usize) -> Result<Self> {
        let [train, valid, test] = &split.parts;
        let upload = |part: &data::Partition| device.upload([part.ids.len(), data.d], &part.x);
        Ok(Self {
            x: [upload(train)?, upload(valid)?, upload(test)?],
            t: device.upload([train.ids.len(), data.o], &train.y)?,
            output: device.empty([batch, data.o])?,
            loss: device.empty([1])?,
            truth: split.parts.each_ref().map(|part| {
                part.ids
                    .iter()
                    .flat_map(|&r| {
                        data.y[r * data.o..(r + 1) * data.o]
                            .iter()
                            .map(|&v| f64::from(v))
                    })
                    .collect()
            }),
            batch,
        })
    }

    fn fit(&mut self, plan: &mut TrainingPlan, seed: u64, epoch: usize, rate: f32) -> Result<()> {
        for batch in batches(self.x[0].shape().as_ref()[0], self.batch, seed, epoch) {
            plan.step(&self.x[0], &self.t, batch, rate, &mut self.loss)?
                .wait()?;
        }
        Ok(())
    }

    fn evaluate(&mut self, plan: &TrainingPlan, split: &Prepared, part: usize) -> Result<Metrics> {
        let prediction = predict_all(plan, &self.x[part], &mut self.output, self.batch)?;
        errors(
            prediction
                .into_iter()
                .enumerate()
                .map(|(i, v)| split.y_scale[i % split.y_scale.len()].decode(v)),
            &self.truth[part],
        )
    }
}

fn predict_all(
    plan: &TrainingPlan,
    x: &Tensor,
    output: &mut Tensor,
    batch: usize,
) -> Result<Vec<f32>> {
    let n = x.shape().as_ref()[0];
    let o = output.shape().as_ref()[1];
    let mut predicted = Vec::with_capacity(n * o);
    for start in (0..n).step_by(batch) {
        let valid = batch.min(n - start);
        plan.predict(x, start, valid, output)?;
        predicted.extend_from_slice(&output.download()?[..valid * o]);
    }
    Ok(predicted)
}

fn ppm(path: &Path, width: usize, height: usize, pixels: &[u8]) -> io::Result<()> {
    let mut file = BufWriter::new(fs::File::create(path)?);
    writeln!(file, "P6\n{width} {height}\n255")?;
    file.write_all(pixels)?;
    file.flush()
}

fn photo_split(out: &Path, data: &Dataset, split: &Prepared, seed: u64) -> Result<()> {
    if let Some((w, h, rgb)) = &data.image {
        let mut mask = vec![0; rgb.len()];
        for (id, part) in split.parts.iter().enumerate() {
            for &row in &part.ids {
                mask[row * 3 + id] = 255;
            }
        }
        ppm(&out.join("photo-original.ppm"), *w, *h, rgb)?;
        ppm(
            &out.join(format!("photo-seed{seed}-split.ppm")),
            *w,
            *h,
            &mask,
        )?;
    }
    Ok(())
}

struct Run<'a> {
    settings: &'a Settings,
    data: &'a Dataset,
    split: &'a Prepared,
    seed: u64,
    kind: TrainingModel,
    model: &'static str,
    h: usize,
    batch: usize,
    prepare_s: f64,
}

#[derive(Clone, Copy, Debug)]
struct Summary {
    rmse: f64,
    baseline: f64,
    resident_seconds: f64,
    target: Option<(usize, usize, f64)>,
}

impl Run<'_> {
    fn compile(&self, device: &Device, params: &[f32]) -> Result<TrainingPlan> {
        Ok(TrainingPlan::new(
            device,
            self.kind,
            self.batch,
            self.data.d,
            self.h,
            self.data.o,
            params,
        )?)
    }

    fn photo_checkpoint(
        &self,
        plan: &TrainingPlan,
        x: &Tensor,
        output: &mut Tensor,
        epoch: usize,
    ) -> Result<()> {
        let Some((w, h, rgb)) = &self.data.image else {
            return Ok(());
        };
        let prediction = predict_all(plan, x, output, self.batch)?;
        let pixel = |v: f32| (v.clamp(0., 1.) * 255.).round() as u8;
        let image: Vec<_> = prediction.iter().copied().map(pixel).collect();
        let error: Vec<_> = prediction
            .iter()
            .zip(rgb)
            .map(|(&v, &source)| pixel((v - f32::from(source) / 255.).abs()))
            .collect();
        let prefix = format!(
            "photo-{}-h{}-seed{}-epoch{epoch}",
            self.model, self.h, self.seed
        );
        ppm(
            &self.settings.out.join(format!("{prefix}.ppm")),
            *w,
            *h,
            &image,
        )?;
        ppm(
            &self.settings.out.join(format!("{prefix}-error.ppm")),
            *w,
            *h,
            &error,
        )?;
        Ok(())
    }

    fn measure(
        &self,
        device: &Device,
        epochs: &mut impl Write,
        runs: &mut impl Write,
        trials: &mut impl Write,
    ) -> Result<Summary> {
        let begin = Instant::now();
        let counters = device.counters();
        device.peak_allocated_bytes(true);
        let initial = initial(
            self.kind,
            self.data,
            &self.split.parts[0],
            self.h,
            self.seed,
        );
        let init_s = begin.elapsed().as_secs_f64();
        let setup_begin = Instant::now();
        let mut gpu = GpuData::new(device, self.data, self.split, self.batch)?;
        let photo_x = if self.data.image.is_some() {
            let x = encode_rows(&self.data.x, &self.split.x_scale, 0..self.data.len());
            Some(device.upload([self.data.len(), self.data.d], &x)?)
        } else {
            None
        };
        let upload_s = setup_begin.elapsed().as_secs_f64();
        let tune_start = Instant::now();
        let mut warm = self.compile(device, &initial)?;
        let warmup = batches(gpu.x[0].shape().as_ref()[0], self.batch, self.seed, 1)
            .next()
            .ok_or_else(|| invalid("empty warm-up batch"))?;
        warm.step(&gpu.x[0], &gpu.t, warmup, 0.01, &mut gpu.loss)?
            .wait()?;
        warm.check_finite()?;
        drop(warm);
        let mut best_trial: Option<(f64, f32)> = None;
        for rate in RATES.map(|rate| rate * (128. / self.h as f32).min(1.)) {
            let mut trial = self.compile(device, &initial)?;
            let mut score = f64::INFINITY;
            let mut failed_step = None;
            for epoch in 1..=self.settings.epochs.min(10) {
                gpu.fit(&mut trial, self.seed, epoch, rate)?;
                match trial.check_finite() {
                    Ok(()) => score = score.min(gpu.evaluate(&trial, self.split, 1)?.rmse()),
                    Err(error @ vktensor::Error::NonFiniteTraining { step }) => {
                        eprintln!(
                            "{}/{}/h{}/seed{} tuning rate {rate}: {error}",
                            self.data.name, self.model, self.h, self.seed
                        );
                        score = f64::INFINITY;
                        failed_step = Some(step);
                        break;
                    }
                    Err(error) => return Err(error.into()),
                }
            }
            writeln!(
                trials,
                "{},{},{},{},{rate},{},{}",
                self.data.name,
                self.model,
                self.h,
                self.seed,
                if score.is_finite() {
                    format!("{score:.9}")
                } else {
                    String::new()
                },
                failed_step.map(|step| step.to_string()).unwrap_or_default(),
            )?;
            if score.is_finite() && best_trial.is_none_or(|(best, _)| score < best) {
                best_trial = Some((score, rate));
            }
        }
        let (_, rate) = best_trial.ok_or_else(|| invalid("all learning-rate trials failed"))?;
        let tuning_s = tune_start.elapsed().as_secs_f64();
        let compile_start = Instant::now();
        let mut plan = self.compile(device, &initial)?;
        let compile_s = compile_start.elapsed().as_secs_f64();
        let o = self.data.o;
        let base_valid = errors(self.split.baseline.iter().copied().cycle(), &gpu.truth[1])?.rmse();
        let base_test = errors(self.split.baseline.iter().copied().cycle(), &gpu.truth[2])?.rmse();
        let target_rmse = base_valid * self.settings.target;
        let batches = self.split.parts[0].ids.len().div_ceil(self.batch);
        let mut resident = 0.;
        let mut target = None;
        let mut at_budget = (0, f64::INFINITY);
        let mut best: Option<(usize, f64, Vec<f32>)> = None;
        for epoch in 0..=self.settings.epochs {
            if epoch > 0 {
                let start = Instant::now();
                gpu.fit(&mut plan, self.seed, epoch, rate)?;
                resident += start.elapsed().as_secs_f64();
                plan.check_finite()?;
            }
            let train = gpu.evaluate(&plan, self.split, 0)?;
            let validation = gpu.evaluate(&plan, self.split, 1)?;
            let rmse = validation.rmse();
            if target.is_none() && rmse <= target_rmse {
                target = Some((epoch, epoch * batches, resident));
            }
            if resident <= self.settings.seconds {
                at_budget = (epoch, rmse);
            }
            if best.as_ref().is_none_or(|(_, prev, _)| rmse < *prev) {
                best = Some((
                    epoch,
                    rmse,
                    if epoch == 0 {
                        initial.clone()
                    } else {
                        plan.parameters()?
                    },
                ));
            }
            writeln!(
                epochs,
                "{},{},{},{},{:016x},{},{},{:.9},{:.9},{:.9},{:.9},{:.9}",
                self.data.name,
                self.model,
                self.h,
                self.seed,
                self.split.split_id,
                epoch,
                epoch * batches,
                resident,
                train.mse,
                train.rmse(),
                validation.mse,
                rmse
            )?;
            if let Some(x) = &photo_x
                && matches!(epoch, 1 | 10 | 100 | 1000)
            {
                self.photo_checkpoint(&plan, x, &mut gpu.output, epoch)?;
            }
        }
        let (best_epoch, best_valid, checkpoint) = best.expect("epoch zero was evaluated");
        let chosen = self.compile(device, &checkpoint)?;
        let test = gpu.evaluate(&chosen, self.split, 2)?;
        let end_to_end = begin.elapsed().as_secs_f64() + self.prepare_s;
        let counters_end = device.counters();
        let (target_epoch, target_steps, target_secs) = match target {
            Some((epoch, steps, seconds)) => (
                epoch.to_string(),
                steps.to_string(),
                format!("{seconds:.9}"),
            ),
            None => ("not reached".into(), String::new(), String::new()),
        };
        let updates = self.settings.epochs * batches;
        let psnr = if o == 3 {
            format!("{:.9}", -10. * test.mse.log10())
        } else {
            String::new()
        };
        let r2 = if o == 1 {
            test.r2.map(|x| format!("{x:.9}")).unwrap_or_default()
        } else {
            String::new()
        };
        let fields = [
            self.data.name.into(),
            self.model.into(),
            self.h.to_string(),
            self.seed.to_string(),
            format!("{:016x}", self.split.split_id),
            self.batch.to_string(),
            batches.to_string(),
            rate.to_string(),
            plan.parameter_count().to_string(),
            plan.trainable_count().to_string(),
            (plan.parameter_count() * 4).to_string(),
            plan.gradient_bytes().to_string(),
            plan.scratch_bytes().to_string(),
            device.peak_allocated_bytes(false).to_string(),
            (counters_end.uploaded_tensor_bytes - counters.uploaded_tensor_bytes).to_string(),
            (counters_end.downloaded_tensor_bytes - counters.downloaded_tensor_bytes).to_string(),
            format!("{init_s:.9}"),
            format!("{upload_s:.9}"),
            format!("{compile_s:.9}"),
            format!("{tuning_s:.9}"),
            format!("{end_to_end:.9}"),
            updates.to_string(),
            format!("{resident:.9}"),
            format!("{:.9}", resident / self.settings.epochs as f64),
            format!(
                "{:.3}",
                self.split.parts[0].ids.len() as f64 * self.settings.epochs as f64 / resident
            ),
            format!("{target_rmse:.9}"),
            target_epoch,
            target_steps,
            target_secs,
            at_budget.0.to_string(),
            format!("{:.9}", at_budget.1),
            best_epoch.to_string(),
            format!("{best_valid:.9}"),
            format!("{base_test:.9}"),
            format!("{:.9}", test.rmse()),
            format!("{:.9}", test.mae),
            r2,
            psnr,
        ];
        writeln!(runs, "{}", fields.join(","))?;
        Ok(Summary {
            rmse: test.rmse(),
            baseline: base_test,
            resident_seconds: resident,
            target,
        })
    }
}

type RunKey = (String, String, usize, u64);

fn completed_runs(path: &Path, epochs: usize) -> Result<BTreeMap<RunKey, Summary>> {
    let file = BufReader::new(fs::File::open(path)?);
    let mut completed = BTreeMap::new();
    for (line_number, line) in file.lines().enumerate() {
        let line = line?;
        if line_number == 0 {
            continue;
        }
        let fields: Vec<_> = line.split(',').collect();
        if fields.len() != 38 {
            continue;
        }
        let batches: usize = fields[6].parse()?;
        let updates: usize = fields[21].parse()?;
        if updates != epochs * batches {
            continue;
        }
        let target = if fields[26] == "not reached" {
            None
        } else {
            Some((
                fields[26].parse()?,
                fields[27].parse()?,
                fields[28].parse()?,
            ))
        };
        let key = (
            fields[0].to_owned(),
            fields[1].to_owned(),
            fields[2].parse()?,
            fields[3].parse()?,
        );
        let summary = Summary {
            resident_seconds: fields[22].parse()?,
            baseline: fields[33].parse()?,
            rmse: fields[34].parse()?,
            target,
        };
        if completed.insert(key, summary).is_some() {
            return Err(invalid("runs.csv contains a duplicate completed run").into());
        }
    }
    Ok(completed)
}

fn rewrite_completed_csv(
    path: &Path,
    header: &str,
    completed: &BTreeMap<RunKey, Summary>,
) -> Result<()> {
    let lines = if path.exists() {
        BufReader::new(fs::File::open(path)?)
            .lines()
            .skip(1)
            .filter_map(|line| line.ok())
            .filter(|line| {
                let fields: Vec<_> = line.splitn(5, ',').collect();
                fields.len() == 5
                    && fields[2]
                        .parse()
                        .ok()
                        .zip(fields[3].parse().ok())
                        .is_some_and(|(hidden, seed)| {
                            completed.contains_key(&(
                                fields[0].to_owned(),
                                fields[1].to_owned(),
                                hidden,
                                seed,
                            ))
                        })
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let mut output = BufWriter::new(fs::File::create(path)?);
    writeln!(output, "{header}")?;
    for line in lines {
        writeln!(output, "{line}")?;
    }
    output.flush()?;
    Ok(())
}

fn stats(values: impl IntoIterator<Item = f64>) -> (f64, f64, f64) {
    let mut values: Vec<_> = values.into_iter().collect();
    if values.is_empty() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    let mean = values.iter().sum::<f64>() / n as f64;
    let sd = if n > 1 {
        (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt()
    } else {
        f64::NAN
    };
    (mean, sd, (values[(n - 1) / 2] + values[n / 2]) / 2.)
}

fn main() -> Result<()> {
    let Some(settings) = Settings::parse()? else {
        return Ok(());
    };
    if settings.resume {
        if !settings.out.is_dir() {
            return Err(invalid("--resume requires an existing output directory").into());
        }
    } else {
        fs::create_dir(&settings.out)?;
    }
    let runs_path = settings.out.join("runs.csv");
    let completed = if settings.resume {
        completed_runs(&runs_path, settings.epochs)?
    } else {
        BTreeMap::new()
    };
    let epochs_header = "dataset,model,hidden,seed,split,epoch,updates,resident_seconds,train_mse,train_rmse,validation_mse,validation_rmse";
    let trials_header = "dataset,model,hidden,seed,learning_rate,best_validation_rmse,failed_step";
    if settings.resume {
        rewrite_completed_csv(&settings.out.join("epochs.csv"), epochs_header, &completed)?;
        rewrite_completed_csv(&settings.out.join("trials.csv"), trials_header, &completed)?;
        rewrite_completed_csv(
            &runs_path,
            "dataset,model,hidden,seed,split,batch,batches_per_epoch,learning_rate,parameters,trainable,parameter_bytes,gradient_bytes,scratch_bytes,peak_allocated_bytes,uploaded_bytes,downloaded_bytes,initialization_s,upload_s,compile_s,warmup_and_tuning_s,end_to_end_s,updates,resident_s,seconds_per_epoch,samples_per_s,target_rmse,target_epoch,target_updates,target_s,budget_epoch,budget_validation_rmse,selected_epoch,selected_validation_rmse,baseline_test_rmse,test_rmse,test_mae,test_r2,test_psnr",
            &completed,
        )?;
    }
    let append_file = |name| -> io::Result<_> {
        Ok(BufWriter::new(
            fs::OpenOptions::new()
                .append(true)
                .create(!settings.resume)
                .open(settings.out.join(name))?,
        ))
    };
    let replace_file =
        |name| -> io::Result<_> { Ok(BufWriter::new(fs::File::create(settings.out.join(name))?)) };
    let mut epochs = append_file("epochs.csv")?;
    let mut runs = append_file("runs.csv")?;
    let mut aggregates = replace_file("aggregate.csv")?;
    let mut failures = replace_file("failures.csv")?;
    let mut trials = append_file("trials.csv")?;
    let mut metadata = replace_file("metadata.txt")?;
    if !settings.resume {
        writeln!(epochs, "{epochs_header}")?;
        writeln!(
            runs,
            "dataset,model,hidden,seed,split,batch,batches_per_epoch,learning_rate,parameters,trainable,parameter_bytes,gradient_bytes,scratch_bytes,peak_allocated_bytes,uploaded_bytes,downloaded_bytes,initialization_s,upload_s,compile_s,warmup_and_tuning_s,end_to_end_s,updates,resident_s,seconds_per_epoch,samples_per_s,target_rmse,target_epoch,target_updates,target_s,budget_epoch,budget_validation_rmse,selected_epoch,selected_validation_rmse,baseline_test_rmse,test_rmse,test_mae,test_r2,test_psnr"
        )?;
        writeln!(trials, "{trials_header}")?;
    }
    writeln!(
        aggregates,
        "dataset,model,hidden,completed,attempted,test_rmse_mean,test_rmse_sd,test_rmse_median,baseline_test_rmse_median,resident_seconds_mean,resident_seconds_sd,reached_target,target_seconds_mean,target_seconds_sd,target_updates_mean,target_updates_sd"
    )?;
    writeln!(failures, "dataset,model,hidden,seed,error")?;

    let validation = env::var_os("VKTENSOR_VALIDATION").is_some();
    let device = Device::new(DeviceOptions {
        validation,
        ..DeviceOptions::default()
    })?;
    let revision = std::process::Command::new("git")
        .args(["describe", "--always", "--dirty"])
        .output();
    let revision = revision
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .unwrap_or_else(|| "unavailable".into());
    writeln!(
        metadata,
        "revision={}\ndebug_assertions={}\ndevice={:?}\nvalidation={validation}",
        revision.trim(),
        cfg!(debug_assertions),
        device.info()
    )?;
    writeln!(
        metadata,
        "epochs={}\nseeds=0..{}\ntarget_fraction={}\ntime_budget_seconds={}\nwarmup_steps=1\ntuning_rates={RATES:?} times min(1,128/H)\ntuning_epochs={}",
        settings.epochs,
        settings.seeds,
        settings.target,
        settings.seconds,
        settings.epochs.min(10)
    )?;
    let mut failed = false;
    for (name, path) in &settings.datasets {
        let start = Instant::now();
        let data = match (*name, path) {
            ("photo", Some(path)) => Dataset::photograph(path),
            (_, Some(path)) => Dataset::tabular(name, path),
            (_, None) => Ok(Dataset::generated(name)),
        };
        let data = match data {
            Ok(data) => data,
            Err(error) => {
                failed = true;
                failure(
                    &mut failures,
                    name,
                    "",
                    0,
                    0,
                    &format!("dataset unverified: {error}"),
                )?;
                continue;
            }
        };
        let load = start.elapsed().as_secs_f64();
        writeln!(
            metadata,
            "\ndataset={name} source={} file={:?} fnv1a64={:016x} rows={} D={} O={}",
            data.source,
            path,
            data.checksum,
            data.len(),
            data.d,
            data.o
        )?;
        let batch = if matches!(*name, "sine" | "surface" | "photo") {
            256
        } else {
            32
        };
        let sizes = match settings.hidden {
            Some(h) => vec![h],
            None if *name == "concrete" => vec![128, 32, 512],
            None => vec![128],
        };
        let mut seeds = Vec::new();
        for seed in 0..settings.seeds {
            let start = Instant::now();
            let split = Prepared::new(&data, seed)?;
            let preparation = load + start.elapsed().as_secs_f64();
            writeln!(
                metadata,
                "seed={seed} split={:016x} rows={:?} x_mean_sd_constant={:?} y_mean_sd_constant={:?}",
                split.split_id,
                split.parts.each_ref().map(|p| p.ids.len()),
                split
                    .x_scale
                    .iter()
                    .map(|s| (s.mean, s.sd, s.constant))
                    .collect::<Vec<_>>(),
                split
                    .y_scale
                    .iter()
                    .map(|s| (s.mean, s.sd, s.constant))
                    .collect::<Vec<_>>()
            )?;
            photo_split(&settings.out, &data, &split, seed)?;
            seeds.push((seed, split, preparation));
        }
        for h in sizes {
            for (kind, model) in MODELS {
                let mut complete = Vec::new();
                for (seed, split, prepare_s) in &seeds {
                    let key = ((*name).to_owned(), model.to_owned(), h, *seed);
                    if let Some(summary) = completed.get(&key).copied() {
                        println!("{name}/{model}/h{h}/seed{seed}: already complete");
                        complete.push(summary);
                        continue;
                    }
                    let run = Run {
                        settings: &settings,
                        data: &data,
                        split,
                        seed: *seed,
                        kind,
                        model,
                        h,
                        batch,
                        prepare_s: *prepare_s,
                    };
                    match run.measure(&device, &mut epochs, &mut runs, &mut trials) {
                        Ok(summary) => {
                            println!(
                                "{name}/{model}/h{h}/seed{seed}: test RMSE {:.4}, {:.3} s resident, target {:?}",
                                summary.rmse, summary.resident_seconds, summary.target
                            );
                            complete.push(summary);
                        }
                        Err(error) => {
                            failed = true;
                            failure(&mut failures, name, model, h, *seed, &error.to_string())?;
                        }
                    }
                    epochs.flush()?;
                    runs.flush()?;
                    failures.flush()?;
                    trials.flush()?;
                }
                let (rmse, sd, median) = stats(complete.iter().map(|s| s.rmse));
                let (_, _, baseline) = stats(complete.iter().map(|s| s.baseline));
                let (seconds, seconds_sd, _) = stats(complete.iter().map(|s| s.resident_seconds));
                let hits = complete.iter().filter(|s| s.target.is_some()).count();
                let (target_seconds, target_seconds_sd, _) =
                    stats(complete.iter().filter_map(|s| s.target.map(|t| t.2)));
                let (target_updates, target_updates_sd, _) =
                    stats(complete.iter().filter_map(|s| s.target.map(|t| t.1 as f64)));
                writeln!(
                    aggregates,
                    "{name},{model},{h},{},{},{rmse:.9},{sd:.9},{median:.9},{baseline:.9},{seconds:.9},{seconds_sd:.9},{hits},{target_seconds:.9},{target_seconds_sd:.9},{target_updates:.9},{target_updates_sd:.9}",
                    complete.len(),
                    settings.seeds
                )?;
                if (*name == "concrete" || *name == "sine") && h == 128 && median >= baseline {
                    failed = true;
                    failure(
                        &mut failures,
                        name,
                        model,
                        h,
                        0,
                        "median test RMSE did not beat the training mean",
                    )?;
                }
            }
        }
    }
    let validation_errors = device.validation_errors();
    writeln!(metadata, "\nvalidation_errors={validation_errors}")?;
    for writer in [
        &mut epochs,
        &mut runs,
        &mut aggregates,
        &mut failures,
        &mut trials,
        &mut metadata,
    ] {
        writer.flush()?;
    }
    if failed || validation_errors != 0 {
        Err(invalid("one or more M2 runs or learning checks failed; inspect the reports").into())
    } else {
        Ok(())
    }
}

fn failure(
    file: &mut impl Write,
    dataset: &str,
    model: &str,
    h: usize,
    seed: u64,
    message: &str,
) -> io::Result<()> {
    eprintln!("{dataset}/{model}/h{h}/seed{seed}: {message}");
    writeln!(
        file,
        "{dataset},{model},{h},{seed},\"{}\"",
        message.replace('"', "\"\"")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_cover_each_row_once_including_tail() {
        for rows in [1, 23, 24, 1030] {
            for epoch in [1, 7] {
                let mut visited = vec![0; rows];
                for batch in batches(rows, 8, 4, epoch) {
                    for i in 0..batch.valid {
                        visited[(batch.start + i * batch.stride) % rows] += 1;
                    }
                }
                assert!(visited.into_iter().all(|count| count == 1));
            }
        }
    }

    #[test]
    fn resume_keeps_only_complete_run_rows() {
        let root = env::temp_dir().join(format!(
            "vktensor-m2-resume-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let run_header = "dataset,model,hidden,seed,split,batch,batches_per_epoch,learning_rate,parameters,trainable,parameter_bytes,gradient_bytes,scratch_bytes,peak_allocated_bytes,uploaded_bytes,downloaded_bytes,initialization_s,upload_s,compile_s,warmup_and_tuning_s,end_to_end_s,updates,resident_s,seconds_per_epoch,samples_per_s,target_rmse,target_epoch,target_updates,target_s,budget_epoch,budget_validation_rmse,selected_epoch,selected_validation_rmse,baseline_test_rmse,test_rmse,test_mae,test_r2,test_psnr";
        let complete = "sine,mlp,128,0,abc,256,2,0.01,1,1,4,4,4,4,0,0,0,0,0,0,1,20,2,0.1,1,0.5,1,2,0.1,1,0.4,1,0.3,1,0.2,0.1,0.9,";
        let incomplete = "sine,fixed-rbf,128,0,abc,256,2,0.01,1,1,4,4,4,4,0,0,0,0,0,0,1,18,2,0.1,1,0.5,1,2,0.1,1,0.4,1,0.3,1,0.2,0.1,0.9,";
        fs::write(
            root.join("runs.csv"),
            format!("{run_header}\n{complete}\n{incomplete}\n"),
        )
        .unwrap();
        fs::write(
            root.join("epochs.csv"),
            "header\nsine,mlp,128,0,rest\nsine,fixed-rbf,128,0,rest\nsine,\n",
        )
        .unwrap();
        let completed = completed_runs(&root.join("runs.csv"), 10).unwrap();
        assert_eq!(completed.len(), 1);
        rewrite_completed_csv(&root.join("epochs.csv"), "header", &completed).unwrap();
        assert_eq!(
            fs::read_to_string(root.join("epochs.csv")).unwrap(),
            "header\nsine,mlp,128,0,rest\n"
        );
        fs::remove_dir_all(root).unwrap();
    }
}
