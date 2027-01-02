use super::store::{Lineage, Point, Store, rate_after};
use super::{
    Controller, Decision, ErrorLimit, ErrorStats, MIN_LIMIT_ROWS, Screening, StopReason,
    data as data_error, gain_cutoff,
};
use crate::{
    Device, Error, Optimizer, Result, TrainingPlan, TrainingState,
    checkpoint::{ADAPTIVE_ORDER, Best, Checkpoint},
    dataset::{Dataset, Split},
    transfer::plan_bytes,
    workflow::{Config, Epoch, Memory, Metrics, OVERFLOW, Session, prediction::row_score},
};
use std::path::Path;

/// Start, resume, or extend a durable adaptive run.
pub enum Run<'a> {
    /// The run directory must not exist.
    Start(&'a Path),
    /// Open an existing run. The epoch cap may be increased.
    Resume(&'a Path),
    /// Fork the parent's best snapshot into a new run using a dataset built
    /// with [`Dataset::with_training_shards`]. Set the child's `Config::lr`
    /// to the parent's [`BestModel::next_rate`].
    Extend {
        dir: &'a Path,
        parent: &'a Path,
        parent_config: &'a Config,
    },
}

/// A completed epoch and its next-epoch decision. Epoch zero is the baseline.
#[derive(Clone, Debug)]
pub struct AdaptiveEpoch {
    pub training: Epoch,
    pub error_stats: ErrorStats,
    pub error_limit: ErrorLimit,
    pub paired_gain: Option<(ErrorStats, f64)>,
    /// Anchor used in this evaluation, absent at epoch zero.
    pub compared_epoch: Option<u64>,
    pub anchor_epoch: u64,
    pub best_epoch: u64,
    pub stale_epochs: u32,
    pub cuts: u32,
    pub used_rate: Option<f32>,
    pub decision: Decision,
    /// Parent-limit screening, only reported at the child's epoch zero.
    pub screening: Option<Screening>,
}

/// The lowest-loss snapshot, its calibrated limit and the final controller decision.
#[derive(Debug)]
pub struct AdaptiveReport {
    pub best: BestModel,
    pub best_state: TrainingState,
    pub last_epoch: u64,
    /// Next-epoch decision, even when the configured cap was reached.
    pub final_decision: Decision,
    /// `None` means the configured epoch cap was reached.
    pub stop: Option<StopReason>,
    pub test: Option<Metrics>,
    pub lineage: Option<Lineage>,
}

/// Validation calibration attached to the selected prediction snapshot.
#[derive(Debug)]
pub struct BestModel {
    pub epoch: u64,
    pub validation_loss: f64,
    pub error_stats: ErrorStats,
    pub error_limit: ErrorLimit,
    pub next_rate: f32,
}

struct Validation {
    metrics: Metrics,
    errors: ErrorStats,
    gains: Option<ErrorStats>,
}

fn validate(
    session: &mut Session<'_>,
    current: &TrainingPlan,
    anchor: Option<&TrainingPlan>,
    current_losses: &mut [f64],
) -> Result<Validation> {
    let outputs = session.data.classes.len().max(1);
    let expected = session.data.counts[1];
    let mut metrics = crate::workflow::Accumulator::new(outputs)?;
    let mut errors = ErrorStats::new();
    let mut gains = anchor.map(|_| ErrorStats::new());
    session.batches(
        Split::Validation,
        0,
        &mut Epoch::default(),
        |buf, _, out, start, truth, _| {
            current
                .predict(&buf.x, start, truth.len(), &mut buf.prediction)?
                .wait()?;
            buf.read(out)?;
            for (i, (row, &target)) in out.chunks_exact(outputs).zip(truth).enumerate() {
                let score = metrics.add(row, target)?;
                errors.push(score.error)?;
                current_losses[i] = score.loss;
            }
            if let Some((anchor, gains)) = anchor.zip(gains.as_mut()) {
                anchor
                    .predict(&buf.x, start, truth.len(), &mut buf.prediction)?
                    .wait()?;
                buf.read(out)?;
                for (i, (row, &target)) in out.chunks_exact(outputs).zip(truth).enumerate() {
                    gains.push(row_score(row, target)?.loss - current_losses[i])?;
                }
            }
            Ok(())
        },
    )?;
    let metrics = metrics.finish()?;
    if metrics.rows != expected
        || errors.rows() != expected
        || gains.is_some_and(|g| g.rows() != expected)
    {
        return Err(data_error("inconsistent adaptive validation row count"));
    }
    Ok(Validation {
        metrics,
        errors,
        gains,
    })
}

fn snapshot(
    device: &Device,
    config: &Config,
    data: &Dataset,
    parameters: &[f32],
) -> Result<TrainingPlan> {
    TrainingPlan::new(
        device,
        config.model,
        config.batch,
        data.features.len(),
        config.hidden,
        data.classes.len().max(1),
        parameters,
    )
}

fn check_budget(config: &Config, device: &Device, data: &Dataset, memory: Memory) -> Result<()> {
    let outputs = data.classes.len().max(1);
    let (p, g, m, scratch) = plan_bytes(
        device,
        config.model,
        config.batch,
        data.features.len(),
        config.hidden,
        outputs,
        Optimizer::Sgd,
    )?;
    let device_bytes = [memory.device, p, g, m, scratch]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .ok_or(OVERFLOW)?;
    let batch_bytes = config.batch.checked_mul(size_of::<f64>()).ok_or(OVERFLOW)?;
    let matrices = if outputs == 1 {
        0
    } else {
        outputs
            .checked_mul(outputs)
            .and_then(|n| n.checked_mul(size_of::<u64>() * 2))
            .ok_or(OVERFLOW)?
    };
    let states = memory
        .parameters
        .checked_add(memory.optimizer)
        .and_then(|n| n.checked_mul(2))
        .ok_or(OVERFLOW)?;
    let host_bytes = [memory.host, batch_bytes, matrices, states]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .ok_or(OVERFLOW)?;
    if host_bytes > config.host_limit || device_bytes > config.device_limit {
        return Err(Error::ResourceLimit(
            "adaptive validation and snapshots exceed workflow budget",
        ));
    }
    Ok(())
}

fn verify_update_budget(config: &Config, data: &Dataset, inherited: u32) -> Result<()> {
    if config.epochs
        > u64::from(u32::MAX - inherited) / data.counts[0].div_ceil(config.batch) as u64
    {
        return Err(Error::ResourceLimit(
            "adaptive epoch budget exceeds lifetime update counter",
        ));
    }
    Ok(())
}

fn read_best(
    store: &Store<'_>,
    config: &Config,
    data: &Dataset,
    point: Point,
) -> Result<Checkpoint> {
    let best = store.read_snapshot(config, data, point, point.best.epoch)?;
    if best.best.epoch != point.best.epoch || best.best.score != point.best.score {
        return Err(data_error("adaptive best snapshot does not match manifest"));
    }
    Ok(best)
}

fn read_latest(
    store: &Store<'_>,
    config: &Config,
    data: &Dataset,
    point: Point,
) -> Result<Checkpoint> {
    let latest = store.read_snapshot(config, data, point, point.epoch)?;
    if latest.best.epoch != point.best.epoch || latest.best.score != point.best.score {
        return Err(data_error(
            "adaptive latest snapshot does not match manifest best",
        ));
    }
    Ok(latest)
}

fn screen_shards(
    session: &mut Session<'_>,
    plan: &TrainingPlan,
    skip: usize,
    limit: ErrorLimit,
) -> Result<Screening> {
    let outputs = session.data.classes.len().max(1);
    let mut rows = 0;
    let mut flagged = 0;
    session.batches_from(
        Split::Train,
        0,
        skip,
        &mut Epoch::default(),
        |buf, _, out, start, truth, _| {
            plan.predict(&buf.x, start, truth.len(), &mut buf.prediction)?
                .wait()?;
            buf.read(out)?;
            for (row, &target) in out.chunks_exact(outputs).zip(truth) {
                flagged += usize::from(limit.flag(row_score(row, target)?.error)?);
                rows += 1;
            }
            Ok(())
        },
    )?;
    if rows == 0 || rows != session.data.counts[0] - skip {
        return Err(data_error(
            "inconsistent training shard screening row count",
        ));
    }
    Ok(Screening {
        rows,
        flagged,
        fraction: flagged as f64 / rows as f64,
    })
}

/// Start, resume, or extend an adaptive run using synchronous updates. Best selection
/// uses validation RMSE or mean CE; rate control uses paired validation gains.
///
/// `progress` runs only after publishing a restart point, including epoch zero.
/// A callback error interrupts the run without rolling back the published epoch.
pub fn fit(
    config: &Config,
    device: &Device,
    data: &Dataset,
    run: Run<'_>,
    score_test: bool,
    mut progress: impl FnMut(&AdaptiveEpoch) -> Result<()>,
) -> Result<AdaptiveReport> {
    if config.patience.is_some() || config.resident_replay {
        return Err(Error::InvalidTraining(
            "adaptive fit does not support legacy patience or resident replay",
        ));
    }
    if data.counts[1] < MIN_LIMIT_ROWS {
        return Err(data_error(format!(
            "adaptive fit requires at least {MIN_LIMIT_ROWS} validation rows"
        )));
    }
    let initial_controller = Controller::new(config.lr)?;
    let memory = config.estimate(device, data)?;
    check_budget(config, device, data, memory)?;
    let (dir, resume, extension) = match run {
        Run::Start(dir) if data.parent().is_none() => (dir, false, None),
        Run::Start(_) => return Err(data_error("training shards require explicit extension")),
        Run::Resume(dir) => (dir, true, None),
        Run::Extend {
            dir,
            parent,
            parent_config,
        } => (dir, false, Some((parent, parent_config))),
    };
    let inherited = if let Some((parent, parent_config)) = extension {
        let original = data
            .parent()
            .ok_or_else(|| data_error("extension requires training shards"))?;
        parent_config.layout(original)?;
        let parent = Store::open(parent, true)?;
        let point = parent.load(parent_config, original)?;
        verify_update_budget(parent_config, original, point.inherited_updates())?;
        drop(read_latest(&parent, parent_config, original, point)?);
        let best = read_best(&parent, parent_config, original, point)?;
        if config.lr != rate_after(parent_config.lr, point.best_cuts)
            || config.model != best.state.model
            || config.optimizer != best.state.optimizer
            || config.hidden != best.state.hidden
            || config.batch != best.state.batch_size
        {
            return Err(Error::InvalidTraining(
                "extension requires the parent best model, batch, optimizer and next rate",
            ));
        }
        verify_update_budget(config, data, best.state.updates)?;
        let parent_crc = parent.snapshot_crc(point.best.epoch)?;
        Some((best.state, original, point, parent_crc))
    } else {
        None
    };
    let store;
    let mut session = Session::new(config, device, data, memory)?;
    let mut losses = vec![0.; config.batch];
    let (mut plan, mut best_state, mut anchor, mut point) = if resume {
        store = Store::open(dir, true)?;
        let point = store.load(config, data)?;
        ErrorLimit::new(&point.errors)?;
        verify_update_budget(config, data, point.inherited_updates())?;
        let latest = read_latest(&store, config, data, point)?;
        let plan = TrainingPlan::from_state(device, &latest.state)?;
        drop(latest);
        let best = read_best(&store, config, data, point)?;
        let anchor = store.read_snapshot(config, data, point, point.controller.anchor_epoch())?;
        let anchor = snapshot(device, config, data, &anchor.state.parameters)?;
        (plan, best.state, anchor, point)
    } else {
        let (plan, lineage) = if let Some((state, original, point, parent_crc)) = inherited {
            let plan = TrainingPlan::from_state(device, &state)?;
            let screening = screen_shards(
                &mut session,
                &plan,
                original.counts[0],
                ErrorLimit::new(&point.errors)?,
            )?;
            (
                plan,
                Some(Lineage {
                    parent_data: original.fingerprint,
                    parent_epoch: point.best.epoch,
                    parent_snapshot_crc: parent_crc,
                    inherited_updates: state.updates,
                    screening,
                }),
            )
        } else {
            (config.initialize(device, data)?, None)
        };
        let baseline = validate(&mut session, &plan, None, &mut losses)?;
        let point = Point {
            epoch: 0,
            best: Best {
                epoch: 0,
                score: baseline.metrics.loss,
            },
            errors: baseline.errors,
            controller: initial_controller,
            best_cuts: 0,
            lineage,
        };
        let error_limit = ErrorLimit::new(&point.errors)?;
        let saved = config.snapshot(data, plan.state()?, 0, point.best, ADAPTIVE_ORDER);
        let anchor = snapshot(device, config, data, &saved.state.parameters)?;
        store = Store::open(dir, false)?;
        store.publish(point, &saved, config.epochs, None)?;
        progress(&AdaptiveEpoch {
            training: Epoch {
                updates: point.inherited_updates(),
                validation: baseline.metrics,
                ..Epoch::default()
            },
            error_stats: point.errors,
            error_limit,
            paired_gain: None,
            compared_epoch: None,
            anchor_epoch: 0,
            best_epoch: 0,
            stale_epochs: 0,
            cuts: 0,
            used_rate: None,
            decision: initial_controller.decision(),
            screening: lineage.map(|value| value.screening),
        })?;
        (plan, saved.state, anchor, point)
    };
    while point.epoch < config.epochs {
        let Decision::Continue { rate } = point.controller.decision() else {
            break;
        };
        let epoch = point.epoch + 1;
        let compared_epoch = point.controller.anchor_epoch();
        let mut training = session.train(&mut plan, epoch, rate, None)?;
        training.updates = training
            .updates
            .checked_add(point.inherited_updates())
            .ok_or(OVERFLOW)?;
        let validation = validate(&mut session, &plan, Some(&anchor), &mut losses)?;
        training.validation = validation.metrics;
        let gains = validation
            .gains
            .ok_or(Error::InvalidTraining("missing adaptive anchor"))?;
        let mut controller = point.controller;
        let decision = controller.decide(epoch, &gains)?;
        let improved = training.validation.loss < point.best.score;
        let next = Point {
            epoch,
            best: if improved {
                Best {
                    epoch,
                    score: training.validation.loss,
                }
            } else {
                point.best
            },
            errors: if improved {
                validation.errors
            } else {
                point.errors
            },
            controller,
            best_cuts: if improved {
                controller.cuts()
            } else {
                point.best_cuts
            },
            lineage: point.lineage,
        };
        let error_limit = ErrorLimit::new(&validation.errors)?;
        let saved = config.snapshot(data, plan.state()?, epoch, next.best, ADAPTIVE_ORDER);
        if saved.state.updates != training.updates {
            return Err(Error::InvalidTraining(
                "unexpected adaptive lifetime update count",
            ));
        }
        if compared_epoch != controller.anchor_epoch() {
            drop(anchor);
            anchor = snapshot(device, config, data, &saved.state.parameters)?;
        }
        store.publish(next, &saved, config.epochs, Some(point))?;
        point = next;
        if improved {
            best_state = saved.state;
        }
        let row = AdaptiveEpoch {
            training,
            error_stats: validation.errors,
            error_limit,
            paired_gain: Some((gains, gain_cutoff(&gains)?)),
            compared_epoch: Some(compared_epoch),
            anchor_epoch: controller.anchor_epoch(),
            best_epoch: point.best.epoch,
            stale_epochs: controller.stale_epochs(),
            cuts: controller.cuts(),
            used_rate: Some(rate),
            decision,
            screening: None,
        };
        progress(&row)?;
    }
    drop(anchor);
    drop(plan);
    let test = if score_test {
        let best_plan = snapshot(device, config, data, &best_state.parameters)?;
        Some(session.evaluate(&best_plan, Split::Test)?)
    } else {
        None
    };
    let final_decision = point.controller.decision();
    let stop = match final_decision {
        Decision::Stop(reason) if point.epoch < config.epochs => Some(reason),
        _ => None,
    };
    Ok(AdaptiveReport {
        best: BestModel {
            epoch: point.best.epoch,
            validation_loss: point.best.score,
            error_stats: point.errors,
            error_limit: ErrorLimit::new(&point.errors)?,
            next_rate: rate_after(config.lr, point.best_cuts),
        },
        best_state,
        last_epoch: point.epoch,
        final_decision,
        stop,
        test,
        lineage: point.lineage,
    })
}
