use crate::{Config, Dataset, Device, Error, Result};
use std::{
    env, fs,
    io::{self, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};
use vktensor::workflow::{Epoch, Metrics, Report};

pub struct Reports<'a> {
    pub device: &'a Device,
    pub root: &'a Path,
    dir: PathBuf,
}

pub struct Run {
    pub report: Report,
    pub history: Vec<Validation>,
}

pub struct Validation {
    pub epoch: u64,
    pub updates: u32,
    pub seconds: f64,
    pub loss: f64,
    pub accuracy: Option<f64>,
}

pub fn quote(text: &str) -> String {
    format!(
        "\"{}\"",
        text.replace('"', "\"\"").replace(['\r', '\n'], " ")
    )
}

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn accuracy(m: &Metrics) -> String {
    m.accuracy.map(|a| a.to_string()).unwrap_or_default()
}

impl<'a> Reports<'a> {
    pub fn new(device: &'a Device, root: &'a Path, resume: bool) -> Result<Self> {
        let revision = git(&["rev-parse", "HEAD"]);
        let dirty = git(&["status", "--porcelain"]).map(|s| !s.is_empty());
        if resume {
            if !root.join("run").join("latest.vkt").is_file() {
                return Err("resume requires DIR/run/latest.vkt".into());
            }
        } else {
            fs::create_dir_all(root)?;
            if fs::read_dir(root)?.next().is_some() {
                return Err("use a new or empty --out directory".into());
            }
        }
        let mut n = 0;
        let dir = loop {
            let dir = root.join(format!("reports-{n}"));
            match fs::create_dir(&dir) {
                Ok(()) => break dir,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => n += 1,
                Err(e) => return Err(e.into()),
            }
        };
        let this = Self { device, root, dir };
        this.append("metadata.txt", format_args!(
            "args={:?}\nrevision={revision:?}\ndirty={dirty:?}\ndebug_assertions={}\nRUSTFLAGS={:?}\ndevice={:#?}\n\
             fit_gpu_timestamps=disabled\nprocess_peak_bytes=unavailable\ndriver_peak_bytes=unavailable",
            env::args_os().collect::<Vec<_>>(), cfg!(debug_assertions), env::var_os("RUSTFLAGS"), device.info()
        ))?;
        this.append("failures.csv", "run,error")?;
        this.append("epochs.csv", "run,epoch,updates,validation_rows,loss,accuracy,train_s,compute_s,upload_bytes,upload_s,submission_s,cumulative_train_s")?;
        this.append("runs.csv", "run,best_epoch,last_epoch,test_rows,test_loss,test_accuracy,train_rows_s,train_s,wall_s,tracked_peak_bytes,host_dataset_bytes,device_dataset_bytes")?;
        this.append(
            "confusion.csv",
            "run,partition,epoch,truth_index,predicted_index,count",
        )?;
        Ok(this)
    }

    pub fn append(&self, file: &str, line: impl std::fmt::Display) -> io::Result<()> {
        let mut f = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join(file))?;
        writeln!(f, "{line}")
    }

    pub fn failure(&self, id: &str, err: &dyn std::error::Error) -> io::Result<()> {
        eprintln!("{id}: {err}");
        self.append(
            "failures.csv",
            format_args!("{},{}", quote(id), quote(&err.to_string())),
        )
    }

    pub fn dataset(&self, data: &Dataset) -> io::Result<()> {
        self.append("metadata.txt", format_args!(
            "fingerprint={:016x}\nsplit_id={:016x}\nrows={:?}\nclass_counts={:?}\nfeatures={:?}\nclasses={:?}\nmeans={:?}\nscales={:?}",
            data.fingerprint, data.split_id, data.counts, data.class_counts, data.features, data.classes, data.means, data.scales
        ))
    }

    pub fn plan(&self, id: &str, cfg: &Config, data: &Dataset) -> Result<()> {
        self.append(
            "metadata.txt",
            format_args!("run={id} split={:016x} config={cfg:?}", data.split_id),
        )?;
        let m = cfg.estimate(self.device, data)?;
        let estimate = format!(
            "{id}: bytes host={} device={} parameters={} gradients={} optimizer={} scratch={} staging={} preprocessing={}",
            m.host,
            m.device,
            m.parameters,
            m.gradients,
            m.optimizer,
            m.scratch,
            m.staging,
            m.preprocessing
        );
        eprintln!("{estimate}");
        self.append("metadata.txt", estimate)?;
        Ok(())
    }

    fn confusion(
        &self,
        id: &str,
        part: &str,
        epoch: u64,
        m: &Metrics,
        classes: usize,
    ) -> io::Result<()> {
        if !m.confusion.is_empty() {
            let mut f = fs::OpenOptions::new()
                .append(true)
                .open(self.dir.join("confusion.csv"))?;
            for (idx, count) in m.confusion.iter().enumerate() {
                writeln!(
                    f,
                    "{id},{part},{epoch},{},{},{count}",
                    idx / classes,
                    idx % classes
                )?;
            }
        }
        Ok(())
    }

    pub fn fit(
        &self,
        id: &str,
        cfg: &Config,
        data: &Dataset,
        resume: bool,
        score: bool,
        start: Instant,
    ) -> Result<Run> {
        self.plan(id, cfg, data)?;
        self.device.peak_allocated_bytes(true);
        let mut history = vec![];
        let mut seconds = 0.;
        let mut rows = 0usize;
        let report = cfg.fit(
            self.device,
            data,
            &self.root.join(id),
            resume,
            score,
            |e: &Epoch| {
                let m = &e.validation;
                if m.rows != data.counts[1]
                    || e.updates as u64 != e.epoch * data.counts[0].div_ceil(cfg.batch) as u64
                {
                    return Err(Error::Data(
                        "incomplete validation or incorrect update count".into(),
                    ));
                }
                seconds += e.train_seconds;
                if e.epoch > 0 {
                    rows += data.counts[0];
                }
                self.append(
                    "epochs.csv",
                    format_args!(
                        "{id},{},{},{},{},{},{},{},{},{},{},{}",
                        e.epoch,
                        e.updates,
                        m.rows,
                        m.loss,
                        accuracy(m),
                        e.train_seconds,
                        e.compute_seconds,
                        e.upload_bytes,
                        e.upload_seconds,
                        e.submission_seconds,
                        seconds
                    ),
                )
                .and_then(|()| self.confusion(id, "validation", e.epoch, m, data.classes.len()))
                .map_err(|e| Error::Data(e.to_string()))?;
                eprintln!(
                    "{id} epoch={} updates={} validation_loss={}",
                    e.epoch, e.updates, m.loss
                );
                history.push(Validation {
                    epoch: e.epoch,
                    updates: e.updates,
                    seconds,
                    loss: m.loss,
                    accuracy: m.accuracy,
                });
                Ok(())
            },
        )?;
        let elapsed = start.elapsed().as_secs_f64();
        let test = if let Some(m) = &report.test {
            if !score || m.rows != data.counts[2] {
                return Err("unexpected test evaluation or incomplete test coverage".into());
            }
            self.confusion(id, "test", report.best_epoch, m, data.classes.len())?;
            format!("{},{},{}", m.rows, m.loss, accuracy(m))
        } else if score {
            return Err("missing test evaluation".into());
        } else {
            ",,".into()
        };
        let rate = if seconds > 0. {
            rows as f64 / seconds
        } else {
            0.
        };
        self.append(
            "runs.csv",
            format_args!(
                "{id},{},{},{test},{rate},{seconds},{elapsed},{},{},{}",
                report.best_epoch,
                report.last_epoch,
                self.device.peak_allocated_bytes(false),
                report.memory.host,
                report.memory.device
            ),
        )?;
        eprintln!(
            "{id} best_epoch={} last_epoch={} test={test}",
            report.best_epoch, report.last_epoch
        );
        Ok(Run { report, history })
    }

    pub fn checksums(&self) -> Result<()> {
        let mut paths = fs::read_dir(&self.dir)?
            .map(|e| e.map(|e| e.path()))
            .collect::<io::Result<Vec<_>>>()?;
        paths.sort();
        let mut buf = [0; 8192];
        for path in paths {
            let mut file = BufReader::new(fs::File::open(&path)?);
            let mut hash = 0xcbf29ce484222325u64;
            loop {
                let n = file.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                for &b in &buf[..n] {
                    hash = (hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
                }
            }
            self.append(
                "checksums.txt",
                format_args!(
                    "{hash:016x}  {}",
                    path.file_name().unwrap().to_string_lossy()
                ),
            )?;
        }
        Ok(())
    }
}
