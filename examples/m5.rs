//! Paired M4/M5 benchmark for the MLP/MSE/SGD vertical slice.
use std::{env, time::Instant};
use vktensor::{
    Batch, Counters, Device, DeviceOptions, Loss, Optimizer, ResidentTraining, Tensor,
    TrainingModel, TrainingPlan, TrainingState,
    dataset::{Dataset, Order, Split},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const UPDATES: u32 = 1_000;
const LR: f32 = 0.001;

struct Fixture {
    x: Tensor,
    y: Tensor,
    initial: TrainingState,
    rows: usize,
}

impl Fixture {
    fn load(device: &Device, data: Option<&str>, rows: Option<usize>) -> Result<Self> {
        let inputs = 28;
        let hidden = 128;
        let batch_size = 32;
        let (x, y) = if let Some(path) = data {
            let data = Dataset::higgs_prefix(path, rows.unwrap_or(262_144))?;
            eprintln!("dataset_fingerprint={:016x}", data.fingerprint);
            let mut x = Vec::new();
            let mut y = Vec::new();
            data.visit(Split::Train, 1, Order::Sequential, |_, row, target| {
                x.extend_from_slice(row);
                y.push(target);
                Ok(())
            })?;
            (x, y)
        } else {
            let rows = rows.unwrap_or(31_987);
            if !(1..=262_144).contains(&rows) {
                return Err("generated fixture requires 1..=262144 rows".into());
            }
            (
                (0..rows * inputs)
                    .map(|i| ((i % 13) as f32 - 6.) * 0.05)
                    .collect(),
                (0..rows).map(|i| ((i % 7) as f32 - 3.) * 0.02).collect(),
            )
        };
        Ok(Self {
            x: device.upload([y.len(), inputs], &x)?,
            y: device.upload([y.len(), 1], &y)?,
            rows: y.len(),
            initial: TrainingState {
                model: TrainingModel::Mlp,
                batch_size,
                inputs,
                hidden,
                outputs: 1,
                loss: Loss::Mse,
                optimizer: Optimizer::Sgd,
                parameters: (0..inputs * hidden + 2 * hidden + 1)
                    .map(|i| ((i % 11) as f32 - 5.) * 0.001)
                    .collect(),
                first_moments: vec![],
                second_moments: vec![],
                updates: 0,
            },
        })
    }

    fn measure(&self, device: &Device, steps: u32, resident: bool) -> Result<(f64, TrainingState)> {
        let (seconds, before, after, state) = if resident {
            let mut run =
                ResidentTraining::bind(device, &self.initial, &self.x, &self.y, 0..self.rows, LR)?;
            run.prepare_steps(steps)?;
            let before = device.counters();
            let start = Instant::now();
            run.submit_steps(steps)?.wait()?;
            let seconds = start.elapsed().as_secs_f64();
            let after = device.counters();
            let state = run.training_state()?;
            (seconds, before, after, state)
        } else {
            let mut plan = TrainingPlan::from_state(device, &self.initial)?;
            let mut loss = device.empty([1])?;
            let batch = self.initial.batch_size;
            let batches = self.rows.div_ceil(batch);
            let before = device.counters();
            let now = Instant::now();
            for step in 0..steps as usize {
                let start = (step % batches) * batch;
                let valid = batch.min(self.rows - start);
                plan.step(
                    &self.x,
                    &self.y,
                    Batch {
                        start,
                        stride: 1,
                        valid,
                    },
                    LR,
                    &mut loss,
                )?
                .wait()?;
            }
            let seconds = now.elapsed().as_secs_f64();
            let after = device.counters();
            let state = plan.state()?;
            (seconds, before, after, state)
        };
        if state.updates != steps {
            return Err("incorrect accepted update count".into());
        }
        let waits = after.host_waits - before.host_waits;
        let submissions = after.compute_submissions - before.compute_submissions;
        let no_payload = after.uploaded_tensor_bytes == before.uploaded_tensor_bytes
            && after.downloaded_tensor_bytes == before.downloaded_tensor_bytes
            && after.transfer_submissions == before.transfer_submissions;
        if !no_payload
            || if resident {
                let expected = steps.div_ceil(ResidentTraining::BLOCK_SIZE);
                waits != 1
                    || submissions != u64::from(expected)
                    || !replay_unchanged(&before, &after)
            } else {
                waits != u64::from(steps) || submissions != u64::from(steps)
            }
        {
            return Err(format!("counter gates failed: before={before:?}, after={after:?}").into());
        }
        if steps == UPDATES {
            let wait_s = (after.host_wait_ns - before.host_wait_ns) as f64 * 1e-9;
            let mode = if resident { "m5" } else { "m4" };
            println!(
                "{mode},{steps},{seconds:.6},{:.1},{submissions},{waits},{wait_s:.6}",
                f64::from(steps) / seconds
            );
        }
        Ok((seconds, state))
    }
}

fn replay_unchanged(a: &Counters, b: &Counters) -> bool {
    a.command_recordings == b.command_recordings
        && a.descriptor_writes == b.descriptor_writes
        && a.push_constant_bytes == b.push_constant_bytes
        && a.device_memory_allocations == b.device_memory_allocations
        && a.pipeline_creations == b.pipeline_creations
        && a.completion_polls == b.completion_polls
        && a.device_idle_calls == b.device_idle_calls
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let mut data = None;
    let mut rows = None;
    let mut options = DeviceOptions {
        validation: env::var_os("VKTENSOR_VALIDATION").is_some(),
        ..DeviceOptions::default()
    };
    while let Some(key) = args.next() {
        match key.as_str() {
            "--data" => data = Some(args.next().ok_or("missing --data path")?),
            "--rows" => rows = Some(args.next().ok_or("missing --rows value")?.parse()?),
            "--device" => {
                options.device_index = Some(args.next().ok_or("missing --device index")?.parse()?)
            }
            "--validation" => options.validation = true,
            _ => return Err(format!("unknown argument {key}").into()),
        }
    }
    let device = Device::new(options)?;
    let f = Fixture::load(&device, data.as_deref(), rows)?;
    eprintln!(
        "{:?}; rows={}; block={}; batch={}; hidden={}; lr={LR}; MLP/MSE/SGD",
        device.info(),
        f.rows,
        ResidentTraining::BLOCK_SIZE,
        f.initial.batch_size,
        f.initial.hidden
    );
    for resident in [false, true] {
        f.measure(&device, 10, resident)?;
    }
    println!("mode,updates,wall_s,updates_per_s,compute_batches,host_waits,host_wait_s");
    for trial in 0..5 {
        let first = trial % 2 != 0;
        let (_, a) = f.measure(&device, UPDATES, first)?;
        let (_, b) = f.measure(&device, UPDATES, !first)?;
        if a.parameters
            .iter()
            .zip(&b.parameters)
            .any(|(a, b)| (a - b).abs() > 1e-6 + 1e-5 * b.abs())
        {
            return Err(format!("parameter mismatch in trial {trial}").into());
        }
    }
    if device.validation_errors() != 0 {
        return Err("Vulkan validation reported errors".into());
    }
    Ok(())
}
