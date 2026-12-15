use crate::{
    Result,
    data::{Data, Split},
    m2_data::invalid,
    metrics::{Classification, Metrics},
    training::{batches, initial, initial_with_width_floor},
};
use std::{
    fs::{self, File, OpenOptions},
    io::{BufWriter, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::Instant,
};
use vktensor::{
    ClassTargets, Device, Loss, Optimizer, Tensor, TrainingModel, TrainingPlan,
    checkpoint::{self, Best, Checkpoint, SHUFFLE_VERSION, Target},
};

pub const SGD_RATES: [f32; 3] = [0.0025, 0.01, 0.025];
pub const ADAMW_RATES: [f32; 3] = [0.0003, 0.001, 0.003];

#[derive(Clone, Copy)]
pub struct Settings {
    pub model: TrainingModel,
    pub optimizer: Optimizer,
    pub batch: usize,
    pub hidden: usize,
    pub seed: u64,
    pub rate: f32,
    pub epochs: u64,
    pub stop: u64,
}

impl Settings {
    pub fn from_checkpoint(c: &Checkpoint, epochs: u64, stop: u64) -> Self {
        Self {
            model: c.state.model,
            optimizer: c.state.optimizer,
            batch: c.state.batch_size,
            hidden: c.state.hidden,
            seed: c.seed,
            rate: c.learning_rate,
            epochs,
            stop,
        }
    }

    fn compile(self, device: &Device, data: &Data, params: &[f32]) -> Result<TrainingPlan> {
        Ok(TrainingPlan::with_options(
            device,
            self.model,
            self.batch,
            data.raw.d,
            self.hidden,
            data.raw.o,
            params,
            data.loss(),
            self.optimizer,
        )?)
    }
}

enum Targets {
    Dense(Tensor),
    Classes(ClassTargets),
}

struct Gpu {
    x: [Tensor; 3],
    target: Targets,
    output: Tensor,
    loss: Tensor,
}

impl Gpu {
    fn upload(device: &Device, data: &Data, split: &Split, batch: usize) -> Result<Self> {
        let [train, valid, test] = &split.prepared.parts;
        let upload =
            |part: &crate::m2_data::Partition| device.upload([part.ids.len(), data.raw.d], &part.x);
        let target = if data.classes.is_empty() {
            Targets::Dense(device.upload([train.ids.len(), data.raw.o], &train.y)?)
        } else {
            let labels: Vec<_> = train.ids.iter().map(|&r| data.labels[r]).collect();
            Targets::Classes(device.upload_class_targets(data.raw.o, &labels)?)
        };
        Ok(Self {
            x: [upload(train)?, upload(valid)?, upload(test)?],
            target,
            output: device.empty([batch, data.raw.o])?,
            loss: device.empty([1])?,
        })
    }

    fn fit(
        &mut self,
        plan: &mut TrainingPlan,
        settings: Settings,
        epoch: u64,
        limit: usize,
    ) -> Result<()> {
        let rows = self.x[0].shape().as_ref()[0];
        for batch in batches(rows, settings.batch, settings.seed, epoch).take(limit) {
            match &self.target {
                Targets::Dense(target) => {
                    plan.step(&self.x[0], target, batch, settings.rate, &mut self.loss)?
                }
                Targets::Classes(target) => {
                    plan.step_classes(&self.x[0], target, batch, settings.rate, &mut self.loss)?
                }
            }
            .wait()?;
        }
        Ok(())
    }

    fn evaluate(
        &mut self,
        plan: &TrainingPlan,
        data: &Data,
        split: &Split,
        part: usize,
    ) -> Result<Metrics> {
        let ids = &split.prepared.parts[part].ids;
        let (batch, outputs) = (self.output.shape().as_ref()[0], data.raw.o);
        let mut logits = vec![];
        let mut classes = if data.classes.is_empty() {
            None
        } else {
            Some(Classification::new(outputs)?)
        };
        for start in (0..ids.len()).step_by(batch) {
            let valid = batch.min(ids.len() - start);
            plan.predict(&self.x[part], start, valid, &mut self.output)?;
            let prediction = self.output.download()?;
            if let Some(metrics) = &mut classes {
                let truth: Vec<_> = ids[start..start + valid]
                    .iter()
                    .map(|&r| data.labels[r])
                    .collect();
                metrics.add(&prediction[..valid * outputs], &truth)?;
            } else {
                logits.extend_from_slice(&prediction[..valid * outputs]);
            }
        }
        if let Some(metrics) = classes {
            Ok(Metrics::Classification(metrics))
        } else {
            let truth: Vec<_> = ids.iter().map(|&r| f64::from(data.raw.y[r])).collect();
            Metrics::regression(
                logits
                    .into_iter()
                    .map(|v| split.prepared.y_scale[0].decode(v)),
                &truth,
            )
        }
    }
}

fn baseline(data: &Data, split: &Split, part: usize) -> Result<f64> {
    let rows = &split.prepared.parts[part].ids;
    if data.classes.is_empty() {
        let truth: Vec<_> = rows.iter().map(|&r| f64::from(data.raw.y[r])).collect();
        return Ok(
            Metrics::regression(std::iter::repeat(split.prepared.baseline[0]), &truth)?.quality(),
        );
    }
    let majority = (0..data.classes.len())
        .rev()
        .max_by_key(|&c| split.class_counts[0][c])
        .unwrap();
    Ok(split.class_counts[part][majority] as f64 / rows.len() as f64)
}

pub fn model_name(model: TrainingModel) -> &'static str {
    match model {
        TrainingModel::Mlp => "mlp",
        TrainingModel::FixedRbf => "fixed-rbf",
        TrainingModel::TrainableRbf => "trainable-rbf",
    }
}

pub fn optimizer_name(optimizer: Optimizer) -> &'static str {
    match optimizer {
        Optimizer::Sgd => "sgd",
        Optimizer::AdamW(_) => "adamw",
    }
}

pub fn loss_name(loss: Loss) -> &'static str {
    match loss {
        Loss::Mse => "mse",
        Loss::CrossEntropy => "cross-entropy",
    }
}

pub fn key(data: &Data, settings: Settings) -> String {
    format!(
        "{},{},{},{},{},{},{:016x}",
        data.raw.name,
        model_name(settings.model),
        loss_name(data.loss()),
        optimizer_name(settings.optimizer),
        settings.hidden,
        settings.seed,
        data.raw.checksum
    )
}

pub const KEY_COLUMNS: &str = "dataset,model,loss,optimizer,hidden,seed,data_checksum";

fn features(data: &Data) -> Vec<String> {
    data.features.iter().map(|&s| s.to_owned()).collect()
}

fn scales(split: &Split) -> (Vec<f64>, Vec<f64>) {
    split
        .prepared
        .x_scale
        .iter()
        .map(|s| (s.mean, s.sd))
        .unzip()
}

fn target_equal(a: &Target, b: &Target) -> bool {
    match (a, b) {
        (
            Target::Regression {
                means: am,
                scales: asc,
            },
            Target::Regression {
                means: bm,
                scales: bsc,
            },
        ) => am == bm && asc == bsc,
        (Target::Classification { classes: a }, Target::Classification { classes: b }) => a == b,
        _ => false,
    }
}

fn validate_resume(checkpoint: &Checkpoint, data: &Data, split: &Split, epoch: u64) -> Result<()> {
    let per_epoch = split.prepared.parts[0]
        .ids
        .len()
        .div_ceil(checkpoint.state.batch_size) as u64;
    let (means, sd) = scales(split);
    if checkpoint.dataset_checksum != data.raw.checksum
        || checkpoint.split_id != split.prepared.split_id
        || checkpoint.shuffle_version != SHUFFLE_VERSION
        || checkpoint.features != features(data)
        || checkpoint.input_means != means
        || checkpoint.input_scales != sd
        || !target_equal(&checkpoint.target, &split.target)
        || checkpoint.state.loss != data.loss()
        || epoch.checked_mul(per_epoch) != Some(u64::from(checkpoint.state.updates))
    {
        return Err(invalid(
            "checkpoint does not match the dataset, split, preprocessing or update cursor",
        )
        .into());
    }
    Ok(())
}

pub fn best_path(out: &Path, epoch: u64) -> PathBuf {
    out.join(format!("best-{epoch}.vkt"))
}

pub struct Crossing {
    epoch: u64,
    updates: u64,
    seconds: f64,
}

pub struct Summary {
    pub quality: f64,
    pub baseline: f64,
    pub fixed_quality: f64,
    pub resident: f64,
    pub end_to_end: f64,
    pub crossing: Option<Crossing>,
    pub row: String,
}

impl Crossing {
    pub fn seconds(&self) -> f64 {
        self.seconds
    }
    pub fn updates(&self) -> f64 {
        self.updates as f64
    }
    pub fn epoch(&self) -> f64 {
        self.epoch as f64
    }
}

impl Summary {
    pub fn columns() -> String {
        format!(
            "{KEY_COLUMNS},split_id,batch,epochs,rate,train_rows,valid_rows,test_rows,updates,resident_seconds,\
            end_to_end_seconds,prepare_seconds,initial_seconds,upload_seconds,tune_seconds,compile_seconds,\
            mean_epoch_seconds,train_samples_per_second,one_second_epoch,one_second_validation_quality,\
            target,target_epoch,target_updates,target_resident_seconds,best_epoch,best_validation_score,\
            baseline_validation,baseline_test,fixed_validation_quality,latest_bytes,best_bytes,checkpoint_save_seconds,\
            checkpoint_load_seconds,parameter_bytes,gradient_bytes,scratch_bytes,optimizer_bytes,peak_device_bytes,\
            uploaded_bytes,downloaded_bytes,test_{}",
            Metrics::COLUMNS.replace(',', ",test_")
        )
    }
}

pub struct Run<'a> {
    pub device: &'a Device,
    pub data: &'a Data,
    pub split: &'a Split,
    pub settings: Settings,
    pub out: &'a Path,
    pub prepare: f64,
}

impl Run<'_> {
    fn tune(&self, mut trials: impl Write, initial: &[f32], gpu: &mut Gpu) -> Result<f32> {
        let settings = self.settings;
        let rates = match settings.optimizer {
            Optimizer::Sgd => SGD_RATES,
            Optimizer::AdamW(_) => ADAMW_RATES,
        };
        let mut warm = settings.compile(self.device, self.data, initial)?;
        gpu.fit(
            &mut warm,
            Settings {
                rate: rates[0],
                ..settings
            },
            1,
            1,
        )?;
        warm.check_finite()?;
        drop(warm);
        let mut best: Option<(f64, f32)> = None;
        for rate in rates.map(|rate| rate * (128. / settings.hidden as f32).min(1.)) {
            let trial = Settings { rate, ..settings };
            let result: Result<(f64, u64)> = (|| {
                let mut plan = trial.compile(self.device, self.data, initial)?;
                let mut score = gpu.evaluate(&plan, self.data, self.split, 1)?.score();
                let epochs = settings.epochs.min(10);
                for epoch in 1..=epochs {
                    gpu.fit(&mut plan, trial, epoch, usize::MAX)?;
                    plan.check_finite()?;
                    score = score.min(gpu.evaluate(&plan, self.data, self.split, 1)?.score());
                }
                Ok((score, epochs))
            })();
            let key = key(self.data, settings);
            match result {
                Ok((score, epochs)) => {
                    writeln!(
                        trials,
                        "{key},{:016x},{rate},{epochs},{score},,",
                        self.split.prepared.split_id
                    )?;
                    if best.is_none_or(|(prev, _)| score < prev) {
                        best = Some((score, rate));
                    }
                }
                Err(error) => {
                    let step = match error.downcast_ref::<vktensor::Error>() {
                        Some(vktensor::Error::NonFiniteTraining { step }) => step.to_string(),
                        _ => String::new(),
                    };
                    writeln!(
                        trials,
                        "{key},{:016x},{rate},,,{step},{}",
                        self.split.prepared.split_id,
                        crate::csv_quote(&error.to_string())
                    )?;
                }
            }
            trials.flush()?;
        }
        best.map(|(_, rate)| rate)
            .ok_or_else(|| invalid("all learning-rate trials failed").into())
    }

    pub fn execute(
        &self,
        resume: Option<(Checkpoint, f64)>,
        trials: Option<&mut dyn Write>,
    ) -> Result<Option<Summary>> {
        let begin = Instant::now();
        let Self {
            device,
            data,
            split,
            mut settings,
            out,
            prepare,
        } = *self;
        let counters = device.counters();
        device.peak_allocated_bytes(true);
        let error_count = device.validation_errors();
        let latest = out.join("latest.vkt");
        let [n_train, n_valid, n_test] = split.prepared.parts.each_ref().map(|p| p.ids.len());
        let steps = n_train.div_ceil(settings.batch) as u64;
        if settings
            .epochs
            .checked_mul(steps)
            .is_none_or(|n| n > u64::from(u32::MAX))
        {
            return Err(invalid("epoch budget overflows the accepted-update counter").into());
        }
        let init_start = Instant::now();
        let initial_parameters = if resume.is_none() {
            if latest.exists() {
                return Err(invalid(
                    "latest.vkt already exists; use resume or another output directory",
                )
                .into());
            }
            let train = &split.prepared.parts[0];
            if data.raw.name == "iris" {
                // Near-duplicate flowers otherwise produce isolated, very narrow bases.
                initial_with_width_floor(
                    settings.model,
                    &data.raw,
                    train,
                    settings.hidden,
                    settings.seed,
                    1.0,
                )
            } else {
                initial(
                    settings.model,
                    &data.raw,
                    train,
                    settings.hidden,
                    settings.seed,
                )
            }
        } else {
            vec![]
        };
        let init_seconds = init_start.elapsed().as_secs_f64();
        let upload_start = Instant::now();
        let mut gpu = Gpu::upload(device, data, split, settings.batch)?;
        let upload_seconds = upload_start.elapsed().as_secs_f64();
        let tune_start = Instant::now();
        if let Some(trials) = trials {
            settings.rate = self.tune(trials, &initial_parameters, &mut gpu)?;
        }
        let tune_seconds = tune_start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut load_seconds = 0.;
        let (mut plan, next_epoch, mut best) = if let Some((c, seconds)) = resume {
            validate_resume(&c, data, split, c.next_epoch - 1)?;
            let previous = checkpoint::load(best_path(out, c.best.epoch))?;
            validate_resume(&previous, data, split, c.best.epoch)?;
            if previous.next_epoch != c.best.epoch + 1
                || previous.best.epoch != c.best.epoch
                || previous.best.score != c.best.score
                || previous.state.model != c.state.model
                || previous.state.hidden != c.state.hidden
                || previous.state.batch_size != c.state.batch_size
                || previous.state.optimizer != c.state.optimizer
                || previous.seed != c.seed
                || previous.learning_rate != c.learning_rate
            {
                return Err(invalid("best checkpoint does not match latest checkpoint").into());
            }
            load_seconds = seconds + start.elapsed().as_secs_f64();
            (
                TrainingPlan::from_state(device, &c.state)?,
                c.next_epoch,
                Some(c.best),
            )
        } else {
            (
                settings.compile(device, data, &initial_parameters)?,
                0,
                None,
            )
        };
        let compile_seconds = start.elapsed().as_secs_f64();
        let (parameters, gradients, scratch, optimizer) = (
            plan.parameter_count() as u64 * 4,
            plan.gradient_bytes(),
            plan.scratch_bytes(),
            plan.optimizer_bytes(),
        );
        if settings.stop < next_epoch {
            return Err(invalid("requested epoch must be after the saved epoch").into());
        }
        let (means, sd) = scales(split);
        let base_valid = baseline(data, split, 1)?;
        let classifies = data.loss() == Loss::CrossEntropy;
        let target = if classifies { 0.9 } else { 0.8 * base_valid };
        let mut save_seconds = 0.;
        let epoch_header = format!(
            "epoch,updates,resident_seconds,train_{},validation_{}",
            Metrics::COLUMNS.replace(',', ",train_"),
            Metrics::COLUMNS.replace(',', ",validation_")
        );
        let epoch_path = out.join("epochs.csv");
        let mut history = History::new(target, classifies);
        if next_epoch != 0 && epoch_path.exists() {
            for line in fs::read_to_string(&epoch_path)?.lines().skip(1) {
                let columns = line.split(',').collect::<Vec<_>>();
                let Ok(epoch) = columns[0].parse::<u64>() else {
                    break;
                };
                if epoch >= next_epoch {
                    break;
                }
                let Some(seconds) = columns.get(2).and_then(|v| v.parse().ok()) else {
                    break;
                };
                let quality_column = if classifies { 11 } else { 14 };
                let Some(quality) = columns.get(quality_column).and_then(|v| v.parse().ok()) else {
                    break;
                };
                history.record(epoch, epoch * steps, seconds, quality);
            }
        }
        let prior_seconds = history.resident;
        let mut resident = prior_seconds;
        let mut epochs = journal(epoch_path, &epoch_header, next_epoch)?;
        let mut classes = if classifies {
            Some(journal(
                out.join("classes.csv"),
                "epoch,partition,true,predicted,count,precision,recall,f1",
                next_epoch,
            )?)
        } else {
            None
        };
        for epoch in next_epoch..=settings.stop {
            if epoch > 0 {
                let start = Instant::now();
                gpu.fit(&mut plan, settings, epoch, usize::MAX)?;
                resident += start.elapsed().as_secs_f64();
                plan.check_finite()?;
            }
            let train = gpu.evaluate(&plan, data, split, 0)?;
            let valid = gpu.evaluate(&plan, data, split, 1)?;
            history.record(epoch, epoch * steps, resident, valid.quality());
            writeln!(
                epochs,
                "{epoch},{},{resident},{},{}",
                epoch * steps,
                train.csv(),
                valid.csv()
            )?;
            epochs.flush()?;
            if let (Some(classes), Metrics::Classification(train), Metrics::Classification(valid)) =
                (&mut classes, train, &valid)
            {
                train.write_details(&mut *classes, epoch, "train", data.classes)?;
                valid.write_details(&mut *classes, epoch, "validation", data.classes)?;
                classes.flush()?;
            }
            let t = Instant::now();
            let score = valid.score();
            let improved = best.as_ref().is_none_or(|b| score < b.score);
            let previous_epoch = best.as_ref().map(|b| b.epoch);
            if improved {
                best = Some(Best { score, epoch });
            }
            let b = best.as_ref().unwrap();
            let c = Checkpoint {
                state: plan.state()?,
                features: features(data),
                input_means: means.clone(),
                input_scales: sd.clone(),
                target: split.target.clone(),
                seed: settings.seed,
                next_epoch: epoch + 1,
                dataset_checksum: data.raw.checksum,
                split_id: split.prepared.split_id,
                shuffle_version: SHUFFLE_VERSION,
                learning_rate: settings.rate,
                best: Best {
                    score: b.score,
                    epoch: b.epoch,
                },
            };
            if u64::from(c.state.updates) != epoch * steps {
                return Err(invalid("device update count does not match epoch cursor").into());
            }
            if improved {
                checkpoint::save(best_path(out, epoch), &c)?;
            }
            checkpoint::save(&latest, &c)?;
            if improved && let Some(previous) = previous_epoch {
                // The old best remains readable until latest points at the replacement.
                let _ = fs::remove_file(best_path(out, previous));
            }
            save_seconds += t.elapsed().as_secs_f64();
        }
        if device.validation_errors() != error_count {
            return Err(invalid("Vulkan validation reported errors").into());
        }
        let best = best.unwrap();
        if settings.stop < settings.epochs {
            println!(
                "status,epoch,best_epoch\npaused,{},{}",
                settings.stop, best.epoch
            );
            return Ok(None);
        }
        drop(plan);
        let t = Instant::now();
        let best_file = best_path(out, best.epoch);
        let chosen = checkpoint::load_for_inference(&best_file)?;
        load_seconds += t.elapsed().as_secs_f64();
        let inference = TrainingPlan::new(
            device,
            chosen.model,
            chosen.batch_size,
            chosen.inputs,
            chosen.hidden,
            chosen.outputs,
            &chosen.parameters,
        )?;
        let test = gpu.evaluate(&inference, data, split, 2)?;
        if let (Some(classes), Metrics::Classification(test)) = (&mut classes, &test) {
            test.write_details(&mut *classes, best.epoch, "test", data.classes)?;
            classes.flush()?;
        }
        if device.validation_errors() != error_count {
            return Err(invalid("Vulkan validation reported errors").into());
        }
        let end_to_end = begin.elapsed().as_secs_f64() + prepare;
        let base_test = baseline(data, split, 2)?;
        let final_counters = device.counters();
        let uploaded = final_counters.uploaded_tensor_bytes - counters.uploaded_tensor_bytes;
        let downloaded = final_counters.downloaded_tensor_bytes - counters.downloaded_tensor_bytes;
        let peak = device.peak_allocated_bytes(false);
        let (latest_size, best_size) =
            (fs::metadata(latest)?.len(), fs::metadata(best_file)?.len());
        let target_record = history.crossing.as_ref().map_or_else(
            || "not reached,,".to_owned(),
            |r| format!("{},{},{}", r.epoch, r.updates, r.seconds),
        );
        let key = key(data, settings);
        let epochs_run = settings.epochs - next_epoch.max(1) + 1;
        let segment_seconds = resident - prior_seconds;
        let samples = epochs_run as f64 * n_train as f64 / segment_seconds;
        let mean_epoch = segment_seconds / epochs_run as f64;
        let fixed_quality = history.quality;
        let row = format!(
            "{key},{:016x},{},{},{},{n_train},{n_valid},{n_test},{},{resident},{end_to_end},\
            {prepare},{init_seconds},{upload_seconds},{tune_seconds},{compile_seconds},{mean_epoch},{samples},{},{},\
            {target},{target_record},{},{},{base_valid},{base_test},{fixed_quality},{latest_size},{best_size},\
            {save_seconds},{load_seconds},{parameters},{gradients},{scratch},{optimizer},{peak},{uploaded},{downloaded},{}",
            split.prepared.split_id,
            settings.batch,
            settings.epochs,
            settings.rate,
            settings.epochs * steps,
            history.at_budget.0,
            history.at_budget.1,
            best.epoch,
            best.score,
            test.csv()
        );
        Ok(Some(Summary {
            quality: test.quality(),
            baseline: base_test,
            fixed_quality,
            resident,
            end_to_end,
            crossing: history.crossing,
            row,
        }))
    }
}

fn journal(path: PathBuf, header: &str, next_epoch: u64) -> Result<BufWriter<File>> {
    if next_epoch == 0 || !path.exists() {
        let mut file = BufWriter::new(File::create(path)?);
        writeln!(file, "{header}")?;
        return Ok(file);
    }
    // A report row may have reached disk before its corresponding atomic checkpoint.
    let existing = fs::read_to_string(&path)?;
    let mut length = 0;
    for (i, line) in existing.split_inclusive('\n').enumerate() {
        if i != 0
            && (line
                .split(',')
                .next()
                .unwrap_or("")
                .parse::<u64>()
                .map_or(true, |epoch| epoch >= next_epoch)
                || line.contains(",test,"))
        {
            break;
        }
        length += line.len();
    }
    // Windows append-only handles cannot truncate a journal.
    let mut file = OpenOptions::new().write(true).open(path)?;
    file.set_len(length as u64)?;
    file.seek(SeekFrom::Start(length as u64))?;
    Ok(BufWriter::new(file))
}

struct History {
    classifies: bool,
    target: f64,
    resident: f64,
    quality: f64,
    at_budget: (u64, f64),
    crossing: Option<Crossing>,
}

impl History {
    fn new(target: f64, classifies: bool) -> Self {
        Self {
            classifies,
            target,
            resident: 0.,
            quality: f64::NAN,
            at_budget: (0, f64::NAN),
            crossing: None,
        }
    }

    fn record(&mut self, epoch: u64, updates: u64, seconds: f64, quality: f64) {
        self.resident = seconds;
        self.quality = quality;
        if self.crossing.is_none()
            && if self.classifies {
                quality >= self.target
            } else {
                quality <= self.target
            }
        {
            self.crossing = Some(Crossing {
                epoch,
                updates,
                seconds,
            });
        }
        if seconds <= 1. {
            self.at_budget = (epoch, quality);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn journal_rolls_back_uncommitted_epochs_and_appends() -> Result<()> {
        let path = PathBuf::from("target").join(format!(
            "m3-journal-{}-{}.csv",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos(),
        ));
        let result = (|| {
            fs::write(&path, "epoch,partition\n0,train\n1,validation\n2,aborted\n")?;
            let mut writer = journal(path.clone(), "epoch,partition", 2)?;
            writeln!(writer, "2,validation")?;
            writer.flush()?;
            assert_eq!(
                fs::read_to_string(&path)?,
                "epoch,partition\n0,train\n1,validation\n2,validation\n"
            );
            Ok(())
        })();
        fs::remove_file(path)?;
        result
    }
}
