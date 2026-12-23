//! Public workflow example. See `m4/README.md` for input and report formats.
#[path = "m4/benchmark.rs"]
mod benchmark;
#[path = "m4/report.rs"]
mod report;

use report::Reports;
use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::PathBuf,
    str::FromStr,
    time::Instant,
};
use vktensor::{
    AdamW, Device, DeviceOptions, Error, Optimizer, TrainingModel,
    dataset::{Column, Dataset, Partition, Schema, Task},
    workflow::{Config, Mode, Predictor},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const HELP: &str = "\
cargo run --example m4 -- COMMAND [options]
train | resume --out DIR --dataset smoke|smoke-regression|csv
  CSV: --data FILE [--header] --features A,B --target C --task classification|regression
       [--classes A,B,C] [--counts TRAIN,VALID,TEST]
  [--model mlp|fixed-rbf|trainable-rbf] [--optimizer adamw|sgd] [--lr RATE]
  [--batch N] [--hidden N] [--epochs TOTAL] [--seed N] [--patience N] [--no-test]
  [--rbf-width-scale SCALE] [--rbf-kmeans]
  [--resident | --chunk N [--shuffle]] [--host-limit BYTES] [--device-limit BYTES]
predict --checkpoint FILE --input FEATURES.csv [--output CSV]
mnist-pilot | mnist-rbf-pilot | mnist-rbf-cluster-pilot | mnist-score --data IDX_DIR --out DIR
higgs | higgs-resume | perf --data HIGGS.csv --out DIR
All commands: [--device N] [--allow-software] [--validation]
See examples/m4/README.md for restart arguments and the pre-test freeze requirement.";

#[derive(Default)]
struct Args(BTreeMap<String, String>);

impl Args {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self> {
        let mut options = Self::default();
        while let Some(key) = args.next() {
            if !key.starts_with("--") {
                return Err(format!("unexpected argument {key}").into());
            }
            let value = match key.as_str() {
                "--allow-software" | "--validation" | "--header" | "--shuffle" | "--resident"
                | "--no-test" => String::new(),
                _ => args
                    .next()
                    .filter(|v| !v.starts_with("--"))
                    .ok_or_else(|| format!("missing value for {key}"))?,
            };
            if options.0.insert(key.clone(), value).is_some() {
                return Err(format!("duplicate option {key}").into());
            }
        }
        Ok(options)
    }

    fn take(&mut self, key: &str) -> Option<String> {
        self.0.remove(key)
    }

    fn required(&mut self, key: &str) -> Result<String> {
        self.take(key)
            .ok_or_else(|| format!("specify {key}").into())
    }

    fn value<T: FromStr>(&mut self, key: &str) -> Result<Option<T>> {
        self.take(key)
            .map(|s| s.parse().map_err(|_| format!("invalid {key}: {s}").into()))
            .transpose()
    }

    fn finish(&self) -> Result<()> {
        if let Some((key, _)) = self.0.first_key_value() {
            return Err(format!("unsupported option {key}").into());
        }
        Ok(())
    }

    fn config(&mut self) -> Result<Config> {
        let model = match self.take("--model").as_deref().unwrap_or("mlp") {
            "mlp" => TrainingModel::Mlp,
            "fixed-rbf" => TrainingModel::FixedRbf,
            "trainable-rbf" => TrainingModel::TrainableRbf,
            _ => return Err("unknown model".into()),
        };
        let optimizer = match self.take("--optimizer").as_deref().unwrap_or("adamw") {
            "sgd" => Optimizer::Sgd,
            "adamw" => Optimizer::AdamW(AdamW::default()),
            _ => return Err("unknown optimizer".into()),
        };
        let mode = if self.take("--resident").is_some() {
            Mode::Resident
        } else {
            Mode::Streaming {
                chunk: self.value("--chunk")?.unwrap_or(16),
                shuffle: self.take("--shuffle").is_some(),
            }
        };
        Ok(Config {
            model,
            optimizer,
            mode,
            resident_replay: false,
            lr: self
                .value("--lr")?
                .unwrap_or(if optimizer == Optimizer::Sgd {
                    0.01
                } else {
                    0.001
                }),
            hidden: self.value("--hidden")?.unwrap_or(8),
            rbf_width_scale: self.value("--rbf-width-scale")?.unwrap_or(1.),
            rbf_kmeans: self.take("--rbf-kmeans").is_some(),
            batch: self.value("--batch")?.unwrap_or(8),
            seed: self.value("--seed")?.unwrap_or(0),
            epochs: self.value("--epochs")?.unwrap_or(3),
            patience: self.value("--patience")?,
            host_limit: self.value("--host-limit")?.unwrap_or(128 << 20),
            device_limit: self.value("--device-limit")?.unwrap_or(128 << 20),
        })
    }

    fn dataset(&mut self, seed: u64) -> Result<Dataset> {
        let name = self.required("--dataset")?;
        let split = Partition::Seeded(seed);
        match name.as_str() {
            "smoke" | "smoke-regression" => {
                let regression = name == "smoke-regression";
                let rows = (0..60)
                    .map(|i| {
                        let x = i % 3;
                        let y = i / 3;
                        let target = if regression { x * 2 + y } else { x };
                        vec![x.to_string(), y.to_string(), target.to_string()]
                    })
                    .collect();
                let schema = Schema {
                    header: false,
                    features: vec![Column::Index(0), Column::Index(1)],
                    target: Column::Index(2),
                    task: if regression {
                        Task::Regression
                    } else {
                        Task::Classification(vec![])
                    },
                };
                Ok(Dataset::rows(rows, schema, split)?)
            }
            "csv" => {
                let header = self.take("--header").is_some();
                let column = |s: &str| -> Result<Column> {
                    Ok(if header {
                        Column::Name(s.into())
                    } else {
                        Column::Index(s.parse()?)
                    })
                };
                let schema = Schema {
                    header,
                    features: self
                        .required("--features")?
                        .split(',')
                        .map(column)
                        .collect::<Result<_>>()?,
                    target: column(&self.required("--target")?)?,
                    task: match self.required("--task")?.as_str() {
                        "regression" => Task::Regression,
                        "classification" => Task::Classification(
                            self.take("--classes")
                                .map(|s| s.split(',').map(str::to_owned).collect())
                                .unwrap_or_default(),
                        ),
                        _ => return Err("unknown task".into()),
                    },
                };
                let split = match self.take("--counts") {
                    None => split,
                    Some(s) => Partition::Counts(
                        s.split(',')
                            .map(str::parse)
                            .collect::<std::result::Result<Vec<_>, _>>()?
                            .try_into()
                            .map_err(|_| "expected three partition counts")?,
                    ),
                };
                Ok(Dataset::csv(self.required("--data")?, schema, split)?)
            }
            _ => Err("unknown dataset".into()),
        }
    }
}

fn predict(device: &Device, mut args: Args) -> Result<()> {
    let mut predictor = Predictor::load(device, &PathBuf::from(args.required("--checkpoint")?))?;
    let input = BufReader::new(fs::File::open(args.required("--input")?)?);
    let path = args.take("--output");
    args.finish()?;
    let mut output: Box<dyn Write> = match path {
        Some(path) => Box::new(BufWriter::new(fs::File::create_new(path)?)),
        None => Box::new(io::stdout().lock()),
    };
    let names = &predictor.classes;
    write!(output, "row,prediction")?;
    for name in names {
        write!(output, ",{}", report::quote(&format!("probability_{name}")))?;
    }
    writeln!(output)?;
    let names = names.clone();
    let width = predictor.features.len();
    let mut raw = Vec::new();
    let mut row = 0usize;
    let mut emit = |values: &[f32]| {
        let mut write = || -> io::Result<()> {
            if names.is_empty() {
                writeln!(output, "{row},{}", values[0])?;
            } else {
                let best =
                    (1..values.len()).fold(0, |i, j| if values[j] > values[i] { j } else { i });
                write!(output, "{row},{}", report::quote(&names[best]))?;
                for p in values {
                    write!(output, ",{p}")?;
                }
                writeln!(output)?;
            }
            row += 1;
            Ok(())
        };
        write().map_err(|e| Error::Data(e.to_string()))
    };
    for (i, line) in input.lines().enumerate() {
        let start = raw.len();
        for (j, field) in line?.split(',').enumerate() {
            raw.push(
                field
                    .trim()
                    .parse::<f32>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| format!("invalid feature at row {}, column {}", i + 1, j + 1))?,
            );
        }
        if raw.len() - start != width {
            return Err(format!("expected {width} features at row {}", i + 1).into());
        }
        if raw.len() / width == 256 {
            predictor.predict(&raw, &mut emit)?;
            raw.clear();
        }
    }
    if !raw.is_empty() {
        predictor.predict(&raw, emit)?;
    }
    if row == 0 {
        return Err("empty prediction input".into());
    }
    output.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let mut argv = env::args().skip(1);
    let command = argv.next().unwrap_or_default();
    if matches!(command.as_str(), "" | "-h" | "--help") {
        println!("{HELP}");
        return Ok(());
    }
    let mut args = Args::parse(argv)?;
    let options = DeviceOptions {
        validation: args.take("--validation").is_some()
            || env::var("VKTENSOR_VALIDATION").as_deref() == Ok("1"),
        allow_software: args.take("--allow-software").is_some(),
        device_index: args.value("--device")?,
    };
    if command == "perf" && (cfg!(debug_assertions) || options.validation) {
        return Err("perf requires --release without validation".into());
    }
    let device = Device::new(options)?;
    if command == "predict" {
        predict(&device, args)?;
    } else {
        let out = PathBuf::from(args.required("--out")?);
        let resume = matches!(command.as_str(), "resume" | "higgs-resume");
        let reports = Reports::new(&device, &out, resume)?;
        let result = (|| -> Result<()> {
            let start = Instant::now();
            match command.as_str() {
                "train" | "resume" => {
                    let cfg = args.config()?;
                    let score = args.take("--no-test").is_none();
                    let data = args.dataset(cfg.seed)?;
                    args.finish()?;
                    reports.dataset(&data)?;
                    reports.fit("run", &cfg, &data, resume, score, start)?;
                    Ok(())
                }

                _ => {
                    let path = PathBuf::from(args.required("--data")?);
                    args.finish()?;
                    benchmark::run(&command, &reports, &path)
                }
            }
        })();
        if let Err(e) = &result {
            reports.failure(&command, e.as_ref())?;
        }
        reports.checksums()?;
        result?;
    }
    if device.validation_errors() != 0 {
        return Err("Vulkan validation errors".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_conflicting_execution_options() -> Result<()> {
        for flags in [
            vec!["--resident", "--shuffle"],
            vec!["--resident", "--chunk", "4"],
        ] {
            let mut args = Args::parse(flags.into_iter().map(String::from))?;
            args.config()?;
            assert!(args.finish().is_err());
        }
        Ok(())
    }

    #[test]
    fn smoke_modes_have_matching_splits_and_distinct_tasks() -> Result<()> {
        let data =
            |name| Args::parse(["--dataset", name].into_iter().map(String::from))?.dataset(0);
        let classification = data("smoke")?;
        let regression = data("smoke-regression")?;
        assert_eq!(classification.counts, regression.counts);
        assert_eq!(classification.classes, ["0", "1", "2"]);
        assert!(regression.classes.is_empty());
        Ok(())
    }
}
