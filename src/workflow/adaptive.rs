//! Host-side statistics and decisions for the adaptive training plan (F9),
//! specified in [docs/specs/adaptive-training.md](../../../docs/specs/adaptive-training.md).
//!
//! This module implements durable adaptive runs:
//! [`ErrorStats`] accumulates FP64 `(rows, mean, M2)` moments over labeled
//! errors or paired validation gains, [`ErrorLimit`] freezes the empirical
//! upper fence of one selected model, and [`Controller`] turns paired
//! gains into the next epoch's rate or a stop. Nothing here changes the
//! fixed-rate M4 workflow or the loss that is differentiated. GPU replay is
//! deferred (FLOW-09).
//!
//! The fence `T = mean + 3 * stddev` is an empirical upper fence of labeled
//! validation errors, not a target RMSE, a coverage guarantee or a prediction
//! interval. Flagged examples are reported, never filtered, reweighted or
//! discarded.

use crate::{Error, Result};

mod runner;
mod store;
pub use runner::{AdaptiveEpoch, AdaptiveReport, BestModel, Run, fit};
pub use store::Lineage;

/// Minimum validation rows before a limit may be learned (STAT-09 policy
/// floor; a floor on sample size, not a normality guarantee).
pub const MIN_LIMIT_ROWS: usize = 32;
/// Fence multiplier: `T = mean + FENCE_SIGMAS * stddev` (STAT-09).
pub const FENCE_SIGMAS: f64 = 3.0;
/// Standard-error multiplier for the paired-gain cutoff: advance the anchor
/// only when `mean(g) > PROGRESS_SIGMAS * s(g) / sqrt(n)` (CTRL-09).
pub const PROGRESS_SIGMAS: f64 = 3.0;
/// Consecutive plateau epochs after which the rate is halved for the next
/// epoch (CTRL-09).
pub const STALE_BEFORE_CUT: u32 = 3;
/// Rate cuts after which further stale epochs stop training instead of
/// cutting again (CTRL-09).
pub const MAX_CUTS: u32 = 2;

fn data(message: impl std::fmt::Display) -> Error {
    Error::Data(message.to_string())
}

/// Running `(rows, mean, M2)` moments of a quantity in FP64, accumulated one
/// observation at a time with Welford's method (STAT-09). Used for labeled
/// errors and paired validation gains; per-row values are pushed directly,
/// so batch averages are never averaged.
#[derive(Clone, Copy, Debug)]
pub struct ErrorStats {
    rows: usize,
    mean: f64,
    m2: f64,
}

impl Default for ErrorStats {
    fn default() -> Self {
        Self::new()
    }
}

impl ErrorStats {
    /// Empty accumulator.
    pub fn new() -> Self {
        Self {
            rows: 0,
            mean: 0.,
            m2: 0.,
        }
    }

    /// Restore exact moments, e.g. from persisted statistics. Requires at
    /// least one row and finite `mean` and non-negative finite `m2`.
    pub fn from_moments(rows: usize, mean: f64, m2: f64) -> Result<Self> {
        if rows == 0 || !mean.is_finite() || !m2.is_finite() || m2 < 0. || (rows == 1 && m2 != 0.) {
            return Err(data("inconsistent error statistics"));
        }
        Ok(Self { rows, mean, m2 })
    }

    /// Fold one observation. Rejects non-finite inputs and rejects overflow
    /// of the intermediate statistics; a rejected push leaves the accumulator
    /// unchanged.
    pub fn push(&mut self, x: f64) -> Result<()> {
        if !x.is_finite() {
            return Err(data("non-finite error value"));
        }
        let rows = self
            .rows
            .checked_add(1)
            .ok_or_else(|| data("error row count overflow"))?;
        let d = x - self.mean;
        let mean = self.mean + d / rows as f64;
        let m2 = self.m2 + d * (x - mean);
        if !mean.is_finite() || !m2.is_finite() || m2 < 0. {
            return Err(data("error statistics overflow"));
        }
        self.rows = rows;
        self.mean = mean;
        self.m2 = m2;
        Ok(())
    }

    /// Number of observations folded so far.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Sample mean. Requires at least one row.
    pub fn mean(&self) -> Result<f64> {
        if self.rows == 0 {
            return Err(data("empty error statistics"));
        }
        Ok(self.mean)
    }

    /// Second central moment `M2`, for persistence and exact reconstruction.
    pub fn m2(&self) -> f64 {
        self.m2
    }

    /// Sample standard deviation `s = sqrt(M2 / (rows - 1))`. Requires at
    /// least two rows; a non-finite result (including an inconsistent
    /// negative `M2` from extreme rounding) is rejected.
    pub fn stddev(&self) -> Result<f64> {
        if self.rows < 2 {
            return Err(data("sample standard deviation needs at least two rows"));
        }
        let s = (self.m2 / (self.rows - 1) as f64).sqrt();
        if !s.is_finite() {
            return Err(data("non-finite error statistic"));
        }
        Ok(s)
    }

    /// Empirical upper fence `T = mean + 3 * stddev` (STAT-09). Requires the
    /// floor needed by [`ErrorLimit::new`] to be meaningful: at least two
    /// rows. Constant errors give `T = mean`.
    pub fn fence(&self) -> Result<f64> {
        let mean = self.mean()?;
        let stddev = self.stddev()?;
        let fence = mean + FENCE_SIGMAS * stddev;
        if !fence.is_finite() {
            return Err(data("non-finite error limit"));
        }
        Ok(fence)
    }
}

/// Absolute error of one regression prediction against its target, in
/// original target units (STAT-09). Predictions reaching the host are
/// de-normalized, so no target scale is involved. Rejects non-finite inputs.
pub fn regression_error(prediction: f32, target: f32) -> Result<f64> {
    if !prediction.is_finite() || !target.is_finite() {
        return Err(data("non-finite regression prediction or target"));
    }
    Ok((f64::from(prediction) - f64::from(target)).abs())
}

/// Cross-entropy error of one classification row in nats,
/// `logsumexp(logits) - logits[class]`, computed with max subtraction
/// (STAT-09). Requires the true class label, not only the confidence. The
/// result is nonnegative by construction. Rejects empty rows, out-of-range
/// classes and non-finite logits.
pub fn classification_error(logits: &[f32], class: usize) -> Result<f64> {
    if class >= logits.len() {
        return Err(data("invalid evaluation class"));
    }
    let (best, sum) = super::prediction::scores(logits)?;
    Ok(super::prediction::cross_entropy(logits, class, best, sum))
}

/// How many new labeled errors a frozen limit flags.
#[derive(Clone, Copy, Debug)]
pub struct Screening {
    /// Rows screened.
    pub rows: usize,
    /// Rows with error strictly above the fence.
    pub flagged: usize,
    /// `flagged / rows`.
    pub fraction: f64,
}

/// The frozen empirical upper fence `T = mean + 3 * stddev` of one selected
/// model's labeled validation errors, stored together with its statistics
/// (STAT-09). An observation is flagged only when its error is strictly
/// above `T`; equality is not flagged. New labeled rows are screened against
/// the **parent's** limit before any update, and the limit is never refit to
/// those rows.
#[derive(Clone, Copy, Debug)]
pub struct ErrorLimit {
    rows: usize,
    mean: f64,
    stddev: f64,
    limit: f64,
}

impl ErrorLimit {
    /// Freeze the limit from validation error statistics. Requires at least
    /// [`MIN_LIMIT_ROWS`] rows (a policy floor, not a normality guarantee)
    /// and finite statistics.
    pub fn new(stats: &ErrorStats) -> Result<Self> {
        if stats.rows() < MIN_LIMIT_ROWS {
            return Err(data(format!(
                "adaptive error limits need at least {MIN_LIMIT_ROWS} validation rows, got {}",
                stats.rows()
            )));
        }
        let mean = stats.mean()?;
        if mean < 0. {
            return Err(data("negative mean labeled error"));
        }
        let stddev = stats.stddev()?;
        let limit = stats.fence()?;
        Ok(Self {
            rows: stats.rows(),
            mean,
            stddev,
            limit,
        })
    }

    /// Validation rows the limit was frozen from.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Mean error the limit was frozen from.
    pub fn mean(&self) -> f64 {
        self.mean
    }

    /// Sample standard deviation the limit was frozen from.
    pub fn stddev(&self) -> f64 {
        self.stddev
    }

    /// The frozen fence `T = mean + 3 * stddev`.
    pub fn limit(&self) -> f64 {
        self.limit
    }

    /// True only when `e` is strictly above the fence. Rejects negative or
    /// non-finite errors.
    pub fn flag(&self, e: f64) -> Result<bool> {
        if !e.is_finite() || e < 0. {
            return Err(data("invalid labeled error value"));
        }
        Ok(e > self.limit)
    }

    /// Report how many new labeled errors exceed this (parent) limit.
    /// Screening never fits the limit to these rows and never discards them;
    /// rejected rows are reported, not silently dropped. Requires at least
    /// one row.
    pub fn screen(&self, errors: impl Iterator<Item = Result<f64>>) -> Result<Screening> {
        let mut rows = 0usize;
        let mut flagged = 0;
        for e in errors {
            rows = rows
                .checked_add(1)
                .ok_or_else(|| data("screening row count overflow"))?;
            if self.flag(e?)? {
                flagged += 1;
            }
        }
        if rows == 0 {
            return Err(data("empty screening batch"));
        }
        Ok(Screening {
            rows,
            flagged,
            fraction: flagged as f64 / rows as f64,
        })
    }
}

/// Why an adaptive run stopped (CTRL-09).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// Three stale epochs followed the second rate cut: paired validation
    /// gains stayed within noise. A plateau stop stays stopped on resume.
    Plateau,
}

/// The next-epoch decision of the adaptive controller (CTRL-09).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decision {
    /// Train the next epoch at `rate`.
    Continue { rate: f32 },
    /// Stop. The runner persists this decision even at the epoch cap, so a
    /// later cap extension can resume from it.
    Stop(StopReason),
}

/// Plateau-driven rate controller (CTRL-09). Tracks the progress anchor
/// epoch, the stale-epoch count and the rate cuts. Latest/best snapshot
/// bookkeeping and the M4 best-epoch selection stay with the runner and are
/// independent of these decisions; the controller only ever sees validation
/// statistics, never test data.
#[derive(Clone, Copy, Debug)]
pub struct Controller {
    rate: f32,
    anchor_epoch: u64,
    stale: u32,
    cuts: u32,
}

impl Controller {
    fn decision(&self) -> Decision {
        if self.stale == STALE_BEFORE_CUT && self.cuts == MAX_CUTS {
            Decision::Stop(StopReason::Plateau)
        } else {
            Decision::Continue { rate: self.rate }
        }
    }

    /// Start with the anchor at epoch 0, no stale epochs and no cuts.
    /// Rejects a rate whose two permitted halvings are not finite, positive
    /// and strictly decreasing (rate underflow).
    pub fn new(rate: f32) -> Result<Self> {
        validate_rate(rate)?;
        Ok(Self {
            rate,
            anchor_epoch: 0,
            stale: 0,
            cuts: 0,
        })
    }

    /// Current rate for the next epoch.
    pub fn rate(&self) -> f32 {
        self.rate
    }

    /// Epoch the current gains are paired against.
    pub fn anchor_epoch(&self) -> u64 {
        self.anchor_epoch
    }

    /// Consecutive plateau epochs since the anchor advanced or the last cut.
    pub fn stale_epochs(&self) -> u32 {
        self.stale
    }

    /// Rate cuts applied so far.
    pub fn cuts(&self) -> u32 {
        self.cuts
    }

    /// Apply one completed epoch's paired validation gains. `gains` holds
    /// `loss_row(anchor) - loss_row(current)` per bounded validation row and
    /// needs at least two rows. When the mean gain exceeds three standard
    /// errors (`mean(g) > 3 * s(g) / sqrt(n)`), the anchor advances to
    /// `epoch` and the stale count clears; equality is a plateau. Otherwise
    /// the stale count increments; after [`STALE_BEFORE_CUT`] stale epochs
    /// the rate halves for the next epoch, keeping anchor, weights, moments
    /// and global step, and after [`MAX_CUTS`] cuts the next three stale
    /// epochs stop training. This function is agnostic to the runner's epoch
    /// cap so a cap extension can resume from the persisted decision.
    /// Once stopped, subsequent calls leave the controller stopped.
    pub fn decide(&mut self, epoch: u64, gains: &ErrorStats) -> Result<Decision> {
        if let decision @ Decision::Stop(_) = self.decision() {
            return Ok(decision);
        }
        let threshold = gain_cutoff(gains)?;
        if gains.mean()? > threshold {
            self.anchor_epoch = epoch;
            self.stale = 0;
            return Ok(Decision::Continue { rate: self.rate });
        }
        self.stale += 1;
        if self.stale >= STALE_BEFORE_CUT {
            if self.cuts >= MAX_CUTS {
                return Ok(Decision::Stop(StopReason::Plateau));
            }
            self.cuts += 1;
            self.rate /= 2.;
            self.stale = 0;
        }
        Ok(Decision::Continue { rate: self.rate })
    }
}

fn gain_cutoff(gains: &ErrorStats) -> Result<f64> {
    Ok(PROGRESS_SIGMAS * gains.stddev()? / (gains.rows() as f64).sqrt())
}

/// Reject a starting rate whose successive halvings (up to the two permitted
/// cuts) are not finite, positive and strictly decreasing.
fn validate_rate(rate: f32) -> Result<()> {
    if !rate.is_finite() || rate <= 0. {
        return Err(Error::InvalidTraining(
            "learning rate must be finite and positive",
        ));
    }
    let mut previous = rate;
    for _ in 0..MAX_CUTS {
        let next = previous / 2.;
        if !next.is_finite() || next <= 0. || next >= previous {
            return Err(Error::InvalidTraining(
                "learning rate underflows before the adaptive rate cuts are done",
            ));
        }
        previous = next;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
