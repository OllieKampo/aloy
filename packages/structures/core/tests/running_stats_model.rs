//! `RunningStats` against a model that keeps every value and recomputes
//! each statistic from them in two passes. proptest generates the
//! operations from a fixed seed, so every run is the same, and shrinks any
//! failure to the shortest sequence that fails.

use std::num::NonZeroUsize;

use aloy_structures_core::running_stats::{Mode, QuantileError, RunningStats, TimeError};
use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed};

/// Values in eighths, so that many repeat, sometimes far from zero, where
/// cancellation would show.
fn value() -> impl Strategy<Value = f64> {
    (-40_i32..40, prop_oneof![4 => Just(0.0), 1 => Just(1e6)])
        .prop_map(|(eighths, offset)| offset + f64::from(eighths) / 8.0)
}

#[derive(Clone, Debug)]
enum Op {
    Push(f64),
    PushSlice(Vec<f64>),
    /// Merges in a summary of these values, pushed one at a time.
    Merge(Vec<f64>),
    /// Fails partway, so must change nothing.
    PushSliceWithNan(Vec<f64>),
    Clear,
    /// Carries on with a summary rebuilt from the state.
    Rebuild,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        30 => value().prop_map(Op::Push),
        10 => prop::collection::vec(value(), 0..40).prop_map(Op::PushSlice),
        6 => prop::collection::vec(value(), 0..10).prop_map(Op::Merge),
        3 => prop::collection::vec(value(), 0..5).prop_map(Op::PushSliceWithNan),
        1 => Just(Op::Clear),
        3 => Just(Op::Rebuild),
    ]
}

/// What a time window is asked to do. Each time is given as a step past
/// the one before, in eighths of a second, so that many values share a
/// time or fall exactly on the edge of the window.
#[derive(Clone, Debug)]
enum TimedOp {
    Push(f64, u8),
    PushSlice(Vec<(f64, u8)>),
    /// Looks at the window this long after its newest time.
    Expire(u8),
    /// Fails at a value or a time put after these, so must change nothing.
    Refused(Vec<(f64, u8)>, Fault),
    Clear,
    /// Carries on with a summary rebuilt from the state.
    Rebuild,
}

#[derive(Clone, Copy, Debug)]
enum Fault {
    Value,
    Time,
    /// A time before the newest; nothing is wrong while none is held.
    Backwards,
}

fn step() -> impl Strategy<Value = u8> {
    prop_oneof![3 => 0_u8..3, 2 => 3_u8..13]
}

fn timed_op() -> impl Strategy<Value = TimedOp> {
    let pairs = |most| prop::collection::vec((value(), step()), 0..most);
    let fault = prop_oneof![
        Just(Fault::Value),
        Just(Fault::Time),
        Just(Fault::Backwards)
    ];
    prop_oneof![
        30 => (value(), step()).prop_map(|(value, step)| TimedOp::Push(value, step)),
        10 => pairs(40).prop_map(TimedOp::PushSlice),
        6 => (0_u8..40).prop_map(TimedOp::Expire),
        3 => (pairs(5), fault).prop_map(|(pairs, fault)| TimedOp::Refused(pairs, fault)),
        1 => Just(TimedOp::Clear),
        3 => Just(TimedOp::Rebuild),
    ]
}

/// The reference: every value, and the textbook formulas over the last
/// `window` of them, those of the last `duration` seconds, or all of them.
#[derive(Default)]
struct Model {
    all: Vec<f64>,
    values: Vec<f64>,
    window: Option<usize>,
    halflife: Option<f64>,
    duration: Option<f64>,
    /// In a time window, the time of each of `values`.
    times: Vec<f64>,
}

impl Model {
    /// Whether the summary modelled keeps the values it summarises.
    fn keeps_values(&self) -> bool {
        self.window.is_some() || self.duration.is_some()
    }

    fn push_at(&mut self, value: f64, time: f64) {
        self.all.push(value);
        self.values.push(value);
        self.times.push(time);
        self.expire(time);
    }

    /// Lets go the values that are the duration old or more at a time.
    fn expire(&mut self, as_of: f64) {
        let duration = self
            .duration
            .expect("only a time window lets values go by time");
        while self
            .times
            .first()
            .is_some_and(|time| as_of - time >= duration)
        {
            self.times.remove(0);
            self.values.remove(0);
        }
    }

    fn extend(&mut self, values: impl IntoIterator<Item = f64>) {
        for value in values {
            self.all.push(value);
            self.values.push(value);
            if let Some(size) = self.window
                && self.values.len() > size
            {
                self.values.remove(0);
            }
        }
    }

    /// Each value's weight with a half-life: the newest weighs 1.
    fn weights(&self, halflife: f64) -> Vec<f64> {
        let n = self.values.len();
        (0..n)
            .map(|i| (-((n - 1 - i) as f64) / halflife).exp2())
            .collect()
    }

    /// pandas' `ewm(halflife=...)` mean and variance, from the weights.
    fn weighted(&self, halflife: f64) -> (f64, f64) {
        let weights = self.weights(halflife);
        let total: f64 = weights.iter().sum();
        let total_sq: f64 = weights.iter().map(|w| w * w).sum();
        let mean = weights
            .iter()
            .zip(&self.values)
            .map(|(w, v)| w * v)
            .sum::<f64>()
            / total;
        let spread = weights
            .iter()
            .zip(&self.values)
            .map(|(w, v)| w * (v - mean).powi(2))
            .sum::<f64>()
            / total;
        (mean, spread * total * total / (total * total - total_sq))
    }

    fn clear(&mut self) {
        self.all.clear();
        self.values.clear();
        self.times.clear();
    }

    /// The least-squares slope of the values against their positions, or
    /// in a time window against their times, counted from the first.
    fn slope(&self) -> f64 {
        let xs: Vec<f64> = if self.duration.is_some() {
            self.times.iter().map(|time| time - self.times[0]).collect()
        } else {
            (0..self.values.len()).map(|i| i as f64).collect()
        };
        let x_mean = xs.iter().sum::<f64>() / xs.len() as f64;
        let y_mean = self.mean();
        let (mut sxy, mut sxx) = (0.0, 0.0);
        for (x, y) in xs.iter().zip(&self.values) {
            sxy += (x - x_mean) * (y - y_mean);
            sxx += (x - x_mean).powi(2);
        }
        sxy / sxx
    }

    /// numpy.quantile's default: linear between the neighbours.
    fn quantile(&self, q: f64) -> f64 {
        let mut sorted = self.values.clone();
        sorted.sort_by(f64::total_cmp);
        let position = q * (sorted.len() - 1) as f64;
        let low = position.floor() as usize;
        let high = (low + 1).min(sorted.len() - 1);
        sorted[low] + (sorted[high] - sorted[low]) * (position - low as f64)
    }

    fn mean(&self) -> f64 {
        self.values.iter().sum::<f64>() / self.values.len() as f64
    }

    /// The sum of each deviation from the mean raised to `power`.
    fn central(&self, power: i32) -> f64 {
        let mean = self.mean();
        self.values.iter().map(|v| (v - mean).powi(power)).sum()
    }

    fn all_equal(&self) -> bool {
        self.values.windows(2).all(|pair| pair[0] == pair[1])
    }
}

/// Whether two readings agree to a relative tolerance on `scale`, both
/// being NaN counting as agreement.
fn agree(actual: f64, expected: f64, scale: f64, tolerance: f64) -> bool {
    if expected.is_nan() {
        return actual.is_nan();
    }
    if expected.is_infinite() {
        return actual == expected;
    }
    (actual - expected).abs() <= tolerance * scale.max(1.0)
}

fn check(stats: &mut RunningStats, model: &Model) -> Result<(), TestCaseError> {
    let n = model.values.len();
    prop_assert_eq!(stats.count(), n as u64);
    if model.keeps_values() {
        prop_assert_eq!(stats.values(), Some(model.values.clone()));
    }
    if model.duration.is_some() {
        prop_assert_eq!(stats.times(), Some(model.times.clone()));
        prop_assert_eq!(stats.newest_time(), model.times.last().copied());
    }
    let size = model.all.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    if let (Some(&first), Some(&last)) = (model.all.first(), model.all.last()) {
        let _ = (first, last);
        let all_min = model.all.iter().copied().fold(f64::INFINITY, f64::min);
        let all_max = model.all.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        prop_assert_eq!(
            (stats.all_time_min(), stats.all_time_max()),
            (all_min, all_max)
        );
    } else {
        prop_assert!(stats.all_time_min().is_nan());
    }
    if n == 0 {
        prop_assert!(stats.mean().is_nan() && stats.min().is_nan());
        prop_assert_eq!(stats.sum(), 0.0);
        return Ok(());
    }
    if let Some(halflife) = model.halflife {
        return check_halflife(stats, model, halflife, size);
    }
    let mean = model.mean();
    prop_assert!(
        agree(stats.mean(), mean, size, 1e-12),
        "mean {} against {}",
        stats.mean(),
        mean
    );
    prop_assert!(agree(
        stats.sum(),
        model.values.iter().sum(),
        size * n as f64,
        1e-12
    ));
    let min = model.values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = model
        .values
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    prop_assert_eq!((stats.min(), stats.max()), (min, max));
    if model.keeps_values() {
        for q in [0.0, 0.1, 0.5, 0.95, 1.0] {
            let expected = model.quantile(q);
            let actual = stats.quantile(q).unwrap();
            prop_assert!(
                agree(actual, expected, size, 1e-12),
                "quantile {} {} against {}",
                q,
                actual,
                expected
            );
            prop_assert!(min <= actual && actual <= max);
        }
        prop_assert_eq!(stats.quantile(1.5), Err(QuantileError::OutOfRange));
    } else {
        prop_assert_eq!(stats.quantile(0.5), Err(QuantileError::NoValues));
        prop_assert_eq!(stats.slope(), None);
    }
    if n < 2 {
        prop_assert!(stats.variance().is_nan());
        return Ok(());
    }
    let m2 = model.central(2);
    let variance = m2 / (n - 1) as f64;
    let spread = (max - min).powi(2);
    prop_assert!(
        agree(stats.variance(), variance, spread, 1e-9),
        "variance {} against {}",
        stats.variance(),
        variance
    );
    if model.keeps_values() {
        let slope = model.slope();
        prop_assert!(
            agree(
                stats.slope().unwrap(),
                slope,
                (max - min).max(slope.abs()),
                1e-9
            ),
            "slope {:?} against {}",
            stats.slope(),
            slope
        );
    }
    if model.all_equal() {
        prop_assert_eq!(stats.variance(), 0.0);
        prop_assert!(stats.skewness().unwrap().is_nan());
        prop_assert_eq!(stats.zscore(min), 0.0);
        prop_assert_eq!(stats.zscore(min + 1.0), f64::INFINITY);
        return Ok(());
    }
    let count = n as f64;
    let skewness = (model.central(3) / count) / (m2 / count).powf(1.5);
    let kurtosis = (model.central(4) / count) / (m2 / count).powi(2) - 3.0;
    prop_assert!(
        agree(stats.skewness().unwrap(), skewness, skewness.abs(), 1e-6),
        "skewness {:?} against {}",
        stats.skewness(),
        skewness
    );
    prop_assert!(
        agree(stats.kurtosis().unwrap(), kurtosis, kurtosis.abs(), 1e-6),
        "kurtosis {:?} against {}",
        stats.kurtosis(),
        kurtosis
    );
    let z = (max - mean) / variance.sqrt();
    prop_assert!(agree(stats.zscore(max), z, z.abs(), 1e-6));
    Ok(())
}

fn check_halflife(
    stats: &mut RunningStats,
    model: &Model,
    halflife: f64,
    size: f64,
) -> Result<(), TestCaseError> {
    let (mean, variance) = model.weighted(halflife);
    prop_assert!(
        agree(stats.mean(), mean, size, 1e-12),
        "mean {} against {}",
        stats.mean(),
        mean
    );
    let total: f64 = model.weights(halflife).iter().sum();
    prop_assert!(agree(stats.sum(), mean * total, size * total, 1e-12));
    let min = model.all.iter().copied().fold(f64::INFINITY, f64::min);
    let max = model.all.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    prop_assert_eq!((stats.min(), stats.max()), (min, max));
    prop_assert_eq!(stats.skewness(), None);
    prop_assert_eq!(stats.slope(), None);
    prop_assert_eq!(stats.quantile(0.5), Err(QuantileError::NoValues));
    if model.values.len() < 2 {
        prop_assert!(stats.variance().is_nan());
    } else if model.all_equal() {
        prop_assert_eq!(stats.variance(), 0.0);
    } else {
        let spread = (max - min).powi(2);
        prop_assert!(
            agree(stats.variance(), variance, spread, 1e-9),
            "variance {} against {}",
            stats.variance(),
            variance
        );
    }
    Ok(())
}

proptest! {
    #![proptest_config(Config {
        cases: 300,
        rng_seed: RngSeed::Fixed(0x5EED_57A7),
        failure_persistence: None,
        ..Config::default()
    })]

    #[test]
    fn a_whole_stream_matches_a_model_that_keeps_every_value(
        ops in prop::collection::vec(op(), 0..60),
    ) {
        run(Mode::Whole, None, ops)?;
    }

    #[test]
    fn a_window_matches_a_model_that_keeps_every_value(
        size in 1_usize..12,
        ops in prop::collection::vec(op(), 0..60),
    ) {
        run(Mode::Window(NonZeroUsize::new(size).unwrap()), Some(size), ops)?;
    }

    #[test]
    fn a_half_life_matches_a_model_that_keeps_every_value(
        halflife in prop_oneof![Just(0.5), Just(1.0), Just(3.0), Just(20.0)],
        ops in prop::collection::vec(op(), 0..60),
    ) {
        run(Mode::HalfLife(halflife), None, ops)?;
    }

    #[test]
    fn a_time_window_matches_a_model_that_keeps_every_value(
        duration in prop_oneof![Just(0.5), Just(1.0), Just(3.0), Just(20.0)],
        // Times near zero, and counted from 1970.
        start in prop_oneof![Just(0.0), Just(1.7e9)],
        ops in prop::collection::vec(timed_op(), 0..60),
    ) {
        run_timed(duration, start, ops)?;
    }
}

/// Values that are not binary fractions, most of them repeated, where
/// rounding can leave a mean just outside the values or a sum of squares
/// just below zero.
fn rough_value() -> impl Strategy<Value = f64> {
    prop_oneof![
        2 => prop_oneof![Just(0.1), Just(0.3), Just(1.7), Just(1e6 + 0.1)],
        1 => -1e6..1e6_f64,
    ]
}

fn any_mode() -> impl Strategy<Value = Mode> {
    prop_oneof![
        Just(Mode::Whole),
        (1_usize..12).prop_map(|size| Mode::Window(NonZeroUsize::new(size).unwrap())),
        prop_oneof![Just(0.01), Just(0.1), Just(0.5), Just(3.0)].prop_map(Mode::HalfLife),
        prop_oneof![Just(0.5), Just(2.0), Just(100.0)].prop_map(Mode::Duration),
    ]
}

proptest! {
    #![proptest_config(Config {
        cases: 300,
        rng_seed: RngSeed::Fixed(0x5EED_57A8),
        failure_persistence: None,
        ..Config::default()
    })]

    #[test]
    fn every_state_given_out_rebuilds_the_summary(
        mode in any_mode(),
        batches in prop::collection::vec(prop::collection::vec(rough_value(), 1..20), 1..20),
    ) {
        let mut stats = RunningStats::new(mode);
        // A time window's values come a quarter of a second apart.
        let mut now = 0.0;
        let mut tick = || {
            now += 0.25;
            now
        };
        for (index, batch) in batches.iter().enumerate() {
            match (mode, index % 3) {
                (Mode::Duration(_), 0) => {
                    for &value in batch {
                        stats.push_at(value, tick()).unwrap();
                    }
                }
                (Mode::Duration(_), turn) => {
                    let times: Vec<f64> = batch.iter().map(|_| tick()).collect();
                    stats.push_slice_at(batch, &times).unwrap();
                    if turn == 2 {
                        // Sometimes long enough to empty it.
                        stats.expire(times[0] + 2.0);
                    }
                }
                (_, 0) => batch.iter().for_each(|&value| stats.push(value).unwrap()),
                (Mode::Whole, 1) => {
                    let mut other = RunningStats::whole();
                    other.push_slice(batch).unwrap();
                    stats.merge(&other).unwrap();
                }
                _ => stats.push_slice(batch).unwrap(),
            }
            let rebuilt = RunningStats::from_state(stats.state());
            prop_assert!(rebuilt.is_ok(), "{:?} from {:?}", rebuilt, stats.state());
            prop_assert_eq!(rebuilt.unwrap(), stats.clone());
            if stats.count() > 0 {
                prop_assert!(stats.min() <= stats.mean() && stats.mean() <= stats.max());
            }
        }
    }
}

fn run(mode: Mode, window: Option<usize>, ops: Vec<Op>) -> Result<(), TestCaseError> {
    let mut stats = RunningStats::new(mode);
    let mut model = Model {
        window,
        halflife: match mode {
            Mode::HalfLife(halflife) => Some(halflife),
            _ => None,
        },
        ..Model::default()
    };
    for op in ops {
        match op {
            Op::Push(value) => {
                stats.push(value).unwrap();
                model.extend([value]);
            }
            Op::PushSlice(values) => {
                stats.push_slice(&values).unwrap();
                model.extend(values);
            }
            Op::Merge(values) => {
                let mut other = RunningStats::whole();
                for &value in &values {
                    other.push(value).unwrap();
                }
                if mode != Mode::Whole {
                    prop_assert_eq!(stats.merge(&other), Err(mode));
                } else {
                    stats.merge(&other).unwrap();
                    model.extend(values);
                }
            }
            Op::PushSliceWithNan(mut values) => {
                let before = stats.state();
                values.push(f64::NAN);
                prop_assert!(stats.push_slice(&values).is_err());
                prop_assert_eq!(stats.state(), before);
            }
            Op::Clear => {
                stats.clear();
                model.clear();
            }
            Op::Rebuild => {
                let rebuilt = RunningStats::from_state(stats.state()).unwrap();
                prop_assert_eq!(&rebuilt, &stats);
                stats = rebuilt;
            }
        }
        check(&mut stats, &model)?;
    }
    Ok(())
}

fn run_timed(duration: f64, start: f64, ops: Vec<TimedOp>) -> Result<(), TestCaseError> {
    let mut stats = RunningStats::new(Mode::Duration(duration));
    let mut model = Model {
        duration: Some(duration),
        ..Model::default()
    };
    // The time of the newest push, which the next steps on from.
    let mut now = start;
    let mut after = |step: u8| {
        now += f64::from(step) / 8.0;
        now
    };
    for op in ops {
        match op {
            TimedOp::Push(value, step) => {
                let time = after(step);
                stats.push_at(value, time).unwrap();
                model.push_at(value, time);
            }
            TimedOp::PushSlice(pairs) => {
                let (values, times): (Vec<f64>, Vec<f64>) = pairs
                    .into_iter()
                    .map(|(value, step)| (value, after(step)))
                    .unzip();
                stats.push_slice_at(&values, &times).unwrap();
                for (&value, &time) in values.iter().zip(&times) {
                    model.push_at(value, time);
                }
            }
            TimedOp::Expire(step) => {
                // The newest push stays where it was, so that a push can
                // follow at a time before this look.
                let as_of = after(0) + f64::from(step) / 8.0;
                stats.expire(as_of);
                model.expire(as_of);
            }
            TimedOp::Refused(pairs, fault) => {
                let newest = stats.newest_time();
                let (mut values, mut times): (Vec<f64>, Vec<f64>) = pairs
                    .iter()
                    .scan(after(0), |time, &(value, step)| {
                        *time += f64::from(step) / 8.0;
                        Some((value, *time))
                    })
                    .unzip();
                let last = times.last().copied().unwrap_or(after(0));
                let expected = match (fault, newest) {
                    (Fault::Value, _) => {
                        values.push(f64::NAN);
                        times.push(last);
                        None
                    }
                    (Fault::Time, _) => {
                        values.push(1.0);
                        times.push(f64::INFINITY);
                        Some(TimeError::NotFinite(times.len() - 1, f64::INFINITY))
                    }
                    (Fault::Backwards, Some(newest)) => {
                        values.insert(0, 1.0);
                        times.insert(0, newest - 0.125);
                        Some(TimeError::WentBack(0, newest - 0.125, newest))
                    }
                    (Fault::Backwards, None) => continue,
                };
                let before = stats.state();
                let refused = stats.push_slice_at(&values, &times);
                match expected {
                    Some(error) => prop_assert_eq!(refused, Err(error)),
                    None => prop_assert!(matches!(refused, Err(TimeError::Value(_)))),
                }
                prop_assert_eq!(stats.state(), before);
            }
            TimedOp::Clear => {
                stats.clear();
                model.clear();
            }
            TimedOp::Rebuild => {
                let rebuilt = RunningStats::from_state(stats.state()).unwrap();
                prop_assert_eq!(&rebuilt, &stats);
                stats = rebuilt;
            }
        }
        check(&mut stats, &model)?;
    }
    Ok(())
}
