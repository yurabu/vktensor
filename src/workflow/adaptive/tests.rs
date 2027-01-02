use super::*;
use crate::random::Rng;

fn stats(values: impl IntoIterator<Item = f64>) -> ErrorStats {
    let mut stats = ErrorStats::new();
    for x in values {
        stats.push(x).unwrap();
    }
    stats
}

/// Independent FP64 two-pass oracle for mean and sample standard deviation.
fn two_pass(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let m2 = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
    (mean, (m2 / (n - 1.)).sqrt())
}

#[test]
fn accumulator_matches_two_pass_oracle() {
    let mut rng = Rng(7);
    let values: Vec<f64> = (0..512).map(|_| rng.unit() * 4.).collect();
    let (mean, stddev) = two_pass(&values);
    let mut acc = ErrorStats::new();
    for &x in &values {
        acc.push(x).unwrap();
    }
    assert_eq!(acc.rows(), values.len());
    assert!((acc.mean().unwrap() - mean).abs() <= 1e-12 * mean.abs().max(1.));
    assert!((acc.stddev().unwrap() - stddev).abs() <= 1e-12 * stddev.max(1.));
}

#[test]
fn small_sample_fence_is_exact() {
    // [1, 2, 3]: sample SD 1 and fence 5, exactly (STAT-09 unit evidence).
    let acc = stats([1., 2., 3.]);
    assert_eq!(acc.mean().unwrap(), 2.);
    assert_eq!(acc.stddev().unwrap(), 1.);
    assert_eq!(acc.fence().unwrap(), 5.);
}

#[test]
fn uneven_chunks_and_padding_excluded() {
    // Ten validation rows visited in batches of four: chunk sizes 4, 4, 2.
    let predictions = [1., 0., 3., 0., 5., 0., 7., 0., 9., 0.];
    let targets = [0., 2., 0., 4., 0., 6., 0., 8., 0., 10.];
    const BATCH: usize = 4;
    let mut chunked = ErrorStats::new();
    let mut start = 0;
    while start < predictions.len() {
        let valid = (predictions.len() - start).min(BATCH);
        // The plan writes a batch-sized output slot; rows past `valid` are
        // zero padding, and the evaluation pass scores only valid rows.
        let mut out = [0.; BATCH];
        out[..valid].copy_from_slice(&predictions[start..start + valid]);
        for (&pred, &target) in out[..valid].iter().zip(&targets[start..start + valid]) {
            chunked
                .push(regression_error(pred, target).unwrap())
                .unwrap();
        }
        start += BATCH;
    }
    let mut direct = ErrorStats::new();
    for (&pred, &target) in predictions.iter().zip(&targets) {
        direct
            .push(regression_error(pred, target).unwrap())
            .unwrap();
    }
    assert_eq!(chunked.rows(), 10);
    assert_eq!(chunked.mean().unwrap(), direct.mean().unwrap());
    assert_eq!(chunked.stddev().unwrap(), direct.stddev().unwrap());
    // Errors are 1..10: overall mean 5.5, not the 6.1667 of chunk means, so
    // batch averages are never averaged.
    assert_eq!(chunked.mean().unwrap(), 5.5);
    let mean_of_means = (2.5 + 6.5 + 9.5) / 3.;
    assert!((chunked.mean().unwrap() - mean_of_means).abs() > 1e-9);
    // Sensitivity: counting the two padding zeros would change the mean, so
    // the exclusion above is real.
    let mut padded = ErrorStats::new();
    for x in [1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 0., 0.] {
        padded.push(x).unwrap();
    }
    assert_ne!(chunked.mean().unwrap(), padded.mean().unwrap());
}

#[test]
fn classification_padding_excluded() {
    let logits = [[3., 1.], [0., 2.], [5., 5.], [1., 0.], [2., 4.]];
    let classes = [0usize, 1, 1, 0, 1];
    const BATCH: usize = 4;
    let mut chunked = ErrorStats::new();
    let mut start = 0;
    while start < logits.len() {
        let valid = (logits.len() - start).min(BATCH);
        let mut out = [[0.; 2]; BATCH];
        out[..valid].copy_from_slice(&logits[start..start + valid]);
        for (&row, &class) in out[..valid].iter().zip(&classes[start..start + valid]) {
            chunked
                .push(classification_error(&row, class).unwrap())
                .unwrap();
        }
        start += BATCH;
    }
    let mut direct = ErrorStats::new();
    for (&row, &class) in logits.iter().zip(&classes) {
        direct
            .push(classification_error(&row, class).unwrap())
            .unwrap();
    }
    assert_eq!(chunked.rows(), 5);
    assert_eq!(chunked.mean().unwrap(), direct.mean().unwrap());
}

#[test]
fn classification_error_matches_workflow_cross_entropy() {
    // Cross-check against the M4 evaluation formula, recomputed here with a
    // different association order.
    let mut rng = Rng(11);
    for _ in 0..64 {
        let row: Vec<f32> = (0..4).map(|_| (rng.unit() * 20. - 10.) as f32).collect();
        let class = rng.index(row.len());
        let best = (1..row.len()).fold(0, |i, j| if row[j] > row[i] { j } else { i });
        let max = f64::from(row[best]);
        let sum: f64 = row.iter().map(|&v| (f64::from(v) - max).exp()).sum();
        let expected = sum.ln() - (f64::from(row[class]) - max);
        let got = classification_error(&row, class).unwrap();
        assert!(got >= 0.);
        assert!((got - expected).abs() <= 1e-9 * expected.abs().max(1.));
    }
}

#[test]
fn extreme_logits_stay_finite() {
    // Dominant wrong logit: the error is the gap, finite thanks to the max
    // subtraction.
    let e = classification_error(&[0., 10_000.], 0).unwrap();
    assert!(e.is_finite() && e >= 9_999.);
    // Dominant right logit: the error is ~0.
    let e = classification_error(&[10_000., 0.], 0).unwrap();
    assert!(e.is_finite() && e < 1e-3);
    // Ties must preserve the probability term at any finite common offset.
    for &v in &[f32::MAX, f32::MIN, 1e30, -1e30] {
        assert_eq!(classification_error(&[v, v], 0).unwrap(), 2_f64.ln());
    }
}

#[test]
fn constant_errors_give_fence_equal_to_mean() {
    let acc = stats(std::iter::repeat_n(2., MIN_LIMIT_ROWS));
    let limit = ErrorLimit::new(&acc).unwrap();
    assert_eq!(limit.rows(), MIN_LIMIT_ROWS);
    assert_eq!(limit.mean(), 2.);
    assert_eq!(limit.stddev(), 0.);
    assert_eq!(limit.limit(), 2.);
    // Equality is not flagged; only strict exceedance is.
    assert!(!limit.flag(2.).unwrap());
    assert!(limit.flag(2. + 1e-9).unwrap());
    assert!(!limit.flag(1.9).unwrap());
}

#[test]
fn limit_floor_31_vs_32_rows() {
    let short = stats(std::iter::repeat_n(1., MIN_LIMIT_ROWS - 1));
    assert!(matches!(ErrorLimit::new(&short), Err(Error::Data(_))));
    let full = stats(std::iter::repeat_n(1., MIN_LIMIT_ROWS));
    assert!(ErrorLimit::new(&full).is_ok());
}

#[test]
fn screening_reports_parent_limit_exceedance() {
    let acc = stats(std::iter::repeat_n(1., MIN_LIMIT_ROWS)); // T = 1
    let limit = ErrorLimit::new(&acc).unwrap();
    let report = limit
        .screen([0.5, 1., 1.5, 2.].into_iter().map(Ok))
        .unwrap();
    assert_eq!((report.rows, report.flagged), (4, 2));
    assert!((report.fraction - 0.5).abs() < f64::EPSILON);
    // Empty screens and scoring failures are rejected, not silently dropped.
    assert!(matches!(
        limit.screen(std::iter::empty()),
        Err(Error::Data(_))
    ));
    assert!(matches!(
        limit.screen([Ok(1.), Err(Error::Data("non-finite error value".into()))].into_iter()),
        Err(Error::Data(_))
    ));
}

#[test]
fn non_finite_inputs_and_statistics_rejected() {
    let mut acc = ErrorStats::new();
    assert!(matches!(acc.push(f64::NAN), Err(Error::Data(_))));
    assert!(matches!(acc.push(f64::INFINITY), Err(Error::Data(_))));
    assert_eq!(acc.rows(), 0); // a rejected push leaves no trace
    assert!(matches!(acc.mean(), Err(Error::Data(_))));
    assert!(matches!(acc.stddev(), Err(Error::Data(_))));
    acc.push(1.).unwrap();
    assert!(matches!(acc.stddev(), Err(Error::Data(_)))); // n = 1
    assert!(matches!(acc.fence(), Err(Error::Data(_))));
    // Intermediate overflow is rejected without committing state.
    let mut over = ErrorStats::new();
    over.push(f64::MAX).unwrap();
    assert!(matches!(over.push(-f64::MAX), Err(Error::Data(_))));
    assert_eq!(over.rows(), 1);
    let mut full = ErrorStats::from_moments(usize::MAX, 1., 0.).unwrap();
    assert!(matches!(full.push(1.), Err(Error::Data(_))));
    assert_eq!(full.rows(), usize::MAX);
    // Scoring rejects non-finite inputs and bad classes.
    assert!(matches!(
        regression_error(f32::NAN, 0.),
        Err(Error::Data(_))
    ));
    assert!(matches!(
        regression_error(0., f32::INFINITY),
        Err(Error::Data(_))
    ));
    assert!(matches!(
        classification_error(&[0., f32::NAN], 0),
        Err(Error::Data(_))
    ));
    assert!(matches!(classification_error(&[], 0), Err(Error::Data(_))));
    assert!(matches!(
        classification_error(&[0., 1.], 2),
        Err(Error::Data(_))
    ));
    let limit = ErrorLimit::new(&stats(std::iter::repeat_n(1., MIN_LIMIT_ROWS))).unwrap();
    assert!(matches!(limit.flag(f64::NAN), Err(Error::Data(_))));
}

#[test]
fn moments_restore_and_validate() {
    let acc = stats([1., 2., 3.]);
    let restored = ErrorStats::from_moments(acc.rows(), acc.mean().unwrap(), acc.m2()).unwrap();
    assert_eq!(restored.mean().unwrap(), 2.);
    assert_eq!(restored.stddev().unwrap(), 1.);
    assert!(matches!(
        ErrorStats::from_moments(0, 0., 0.),
        Err(Error::Data(_))
    ));
    assert!(matches!(
        ErrorStats::from_moments(2, f64::NAN, 0.),
        Err(Error::Data(_))
    ));
    assert!(matches!(
        ErrorStats::from_moments(2, 0., -1.),
        Err(Error::Data(_))
    ));
    assert!(matches!(
        ErrorStats::from_moments(2, 0., f64::INFINITY),
        Err(Error::Data(_))
    ));
}

#[test]
fn constant_gain_advances_anchor() {
    // Constant positive gains have zero spread: mean > 0 = threshold, so the
    // anchor advances every epoch and nothing goes stale.
    let mut controller = Controller::new(1e-3).unwrap();
    let gains = stats(std::iter::repeat_n(0.5, 9));
    for epoch in 1..=4 {
        assert_eq!(
            controller.decide(epoch, &gains).unwrap(),
            Decision::Continue { rate: 1e-3 }
        );
        assert_eq!(controller.anchor_epoch(), epoch);
        assert_eq!(controller.stale_epochs(), 0);
        assert_eq!(controller.cuts(), 0);
    }
}

#[test]
fn zero_gain_cuts_then_stops() {
    // CTRL-09 trace: zero gains cut after epochs 3 and 6 and stop at 9.
    let rate0 = 1e-3f32;
    let rate1 = rate0 / 2.;
    let rate2 = rate1 / 2.;
    let mut controller = Controller::new(rate0).unwrap();
    let gains = stats(std::iter::repeat_n(0., 9));
    // Epochs 1-2: plateau, rate unchanged.
    for epoch in 1..=2 {
        assert_eq!(
            controller.decide(epoch, &gains).unwrap(),
            Decision::Continue { rate: rate0 }
        );
        assert_eq!(controller.stale_epochs(), epoch as u32);
    }
    // Epoch 3: first cut, effective for the next epoch.
    assert_eq!(
        controller.decide(3, &gains).unwrap(),
        Decision::Continue { rate: rate1 }
    );
    assert_eq!(controller.cuts(), 1);
    assert_eq!(controller.stale_epochs(), 0);
    assert_eq!(controller.anchor_epoch(), 0);
    // Epochs 4-5: plateau again; epoch 6: second cut.
    assert_eq!(
        controller.decide(4, &gains).unwrap(),
        Decision::Continue { rate: rate1 }
    );
    assert_eq!(
        controller.decide(5, &gains).unwrap(),
        Decision::Continue { rate: rate1 }
    );
    assert_eq!(
        controller.decide(6, &gains).unwrap(),
        Decision::Continue { rate: rate2 }
    );
    assert_eq!(controller.cuts(), 2);
    // Epochs 7-8: plateau; epoch 9: stop.
    assert_eq!(
        controller.decide(7, &gains).unwrap(),
        Decision::Continue { rate: rate2 }
    );
    assert_eq!(
        controller.decide(8, &gains).unwrap(),
        Decision::Continue { rate: rate2 }
    );
    assert_eq!(
        controller.decide(9, &gains).unwrap(),
        Decision::Stop(StopReason::Plateau)
    );
    // A plateau stop stays stopped: further decisions never resume.
    assert_eq!(
        controller.decide(10, &stats([1., 1.])).unwrap(),
        Decision::Stop(StopReason::Plateau)
    );
}

#[test]
fn equality_is_a_plateau() {
    // [4, 4, 4, 0] in this order keeps every Welford intermediate exact:
    // mean 3, M2 12, s 2, threshold 3*2/sqrt(4) = 3. Equality is a plateau,
    // not an advance.
    let gains = stats([4., 4., 4., 0.]);
    assert_eq!(gains.mean().unwrap(), 3.);
    assert_eq!(gains.stddev().unwrap(), 2.);
    let mut controller = Controller::new(1e-3).unwrap();
    assert_eq!(
        controller.decide(1, &gains).unwrap(),
        Decision::Continue { rate: 1e-3 }
    );
    assert_eq!(controller.anchor_epoch(), 0);
    assert_eq!(controller.stale_epochs(), 1);
    assert_eq!(controller.cuts(), 0);
}

#[test]
fn small_gains_below_threshold_are_plateau() {
    // Mean gain 0.1 against a ~0.3 standard-error threshold: small positive
    // gains within noise do not advance the anchor. Best-loss tracking stays
    // with the runner and is unaffected by these decisions.
    let gains = stats([0., 0., 0., 0.4]);
    let mut controller = Controller::new(1e-3).unwrap();
    assert_eq!(
        controller.decide(1, &gains).unwrap(),
        Decision::Continue { rate: 1e-3 }
    );
    assert_eq!(controller.anchor_epoch(), 0);
    assert_eq!(controller.stale_epochs(), 1);
}

#[test]
fn decisions_ignore_the_epoch_cap() {
    // The runner enforces the configured cap; the controller always reports
    // the next decision so a cap extension can resume from it.
    let mut controller = Controller::new(0.5).unwrap();
    let gains = stats(std::iter::repeat_n(1., 2));
    for epoch in [1, 5, 100] {
        assert_eq!(
            controller.decide(epoch, &gains).unwrap(),
            Decision::Continue { rate: 0.5 }
        );
        assert_eq!(controller.anchor_epoch(), epoch);
    }
}

#[test]
fn rate_underflow_rejected() {
    assert!(matches!(
        Controller::new(f32::NAN),
        Err(Error::InvalidTraining(_))
    ));
    assert!(matches!(
        Controller::new(f32::INFINITY),
        Err(Error::InvalidTraining(_))
    ));
    assert!(matches!(
        Controller::new(0.),
        Err(Error::InvalidTraining(_))
    ));
    assert!(matches!(
        Controller::new(-1e-3),
        Err(Error::InvalidTraining(_))
    ));
    // The first halving already underflows to zero.
    assert!(matches!(
        Controller::new(f32::from_bits(1)),
        Err(Error::InvalidTraining(_))
    ));
    // The second halving underflows to zero.
    assert!(matches!(
        Controller::new(f32::from_bits(2)),
        Err(Error::InvalidTraining(_))
    ));
    // Both halvings stay finite, positive and strictly decreasing.
    assert!(Controller::new(1e-3).is_ok());
    assert!(Controller::new(f32::from_bits(3)).is_ok());
}
