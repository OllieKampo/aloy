//! A stream of numbers summarised as it arrives, without keeping more of
//! it than the summary needs.
//!
//! Every value must be finite: one NaN or infinity would poison every
//! later result, so a push refuses it and changes nothing. An empty
//! summary reads as NaN, as does a statistic that needs more values than
//! it has, such as a variance of one value.
//!
//! The whole stream is kept as its count, mean and the sums of the second,
//! third and fourth powers of the deviations from the mean, updated by the
//! method of Welford, Terriberry and Pébay. Those stay accurate where the
//! textbook sums of powers lose every digit to cancellation.

/// The error for a value that is NaN or infinite, which a summary refuses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NotFinite {
    /// Where the value was in the values given; 0 for a single push.
    pub index: usize,
    /// The value refused.
    pub value: f64,
}

impl std::fmt::Display for NotFinite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "value {} at index {} is not finite, and one such value would poison every later result",
            self.value, self.index
        )
    }
}

impl std::error::Error for NotFinite {}

/// The first value that is not finite, if any.
fn check_finite(values: &[f64]) -> Result<(), NotFinite> {
    match values.iter().position(|value| !value.is_finite()) {
        Some(index) => Err(NotFinite {
            index,
            value: values[index],
        }),
        None => Ok(()),
    }
}

/// Values given together are summarised in batches from this many.
///
/// A batch is summarised in two passes and merged in once. The passes have
/// no division and no chain from one value to the next, so they run several
/// times faster than per-value updates. They are also more accurate, which
/// matters even for a few values: pushed one at a time, the variance of
/// 11, 12, 13, 14 and 15 comes out as 2.5000000000000004, and in a batch as
/// the 2.5 that `statistics.variance` gives.
const BATCH_FROM: usize = 2;

/// The largest batch. Two passes over it stay within the fastest cache.
const BATCH_MAX: usize = 4096;

/// The count, mean and central moment sums of some values.
///
/// `m2`, `m3` and `m4` are the sums of the deviations from the mean raised
/// to the second, third and fourth powers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Moments {
    count: u64,
    mean: f64,
    m2: f64,
    m3: f64,
    m4: f64,
}

impl Moments {
    fn push(&mut self, value: f64) {
        let before = self.count as f64;
        self.count += 1;
        let count = self.count as f64;
        let delta = value - self.mean;
        let step = delta / count;
        let step_sq = step * step;
        let term = delta * step * before;
        self.mean += step;
        self.m4 += term * step_sq * (count * count - 3.0 * count + 3.0) + 6.0 * step_sq * self.m2
            - 4.0 * step * self.m3;
        self.m3 += term * step * (count - 2.0) - 3.0 * step * self.m2;
        self.m2 += term;
    }

    /// The moments of a batch, from two passes over it. Four running sums
    /// in each pass let the processor work on four values at once.
    fn of_batch(values: &[f64]) -> Self {
        let lanes = values.chunks_exact(4);
        let tail = lanes.remainder();
        let mut sums = [0.0_f64; 4];
        for lane in lanes.clone() {
            for (sum, value) in sums.iter_mut().zip(lane) {
                *sum += value;
            }
        }
        let total = (sums[0] + sums[1]) + (sums[2] + sums[3]) + tail.iter().sum::<f64>();
        let count = values.len() as f64;
        let mean = total / count;
        let (mut m2, mut m3, mut m4) = ([0.0_f64; 4], [0.0_f64; 4], [0.0_f64; 4]);
        for lane in lanes {
            for (i, value) in lane.iter().enumerate() {
                let d = value - mean;
                let d2 = d * d;
                m2[i] += d2;
                m3[i] += d2 * d;
                m4[i] += d2 * d2;
            }
        }
        let fold = |sums: [f64; 4]| (sums[0] + sums[1]) + (sums[2] + sums[3]);
        let mut moments = Self {
            count: values.len() as u64,
            mean,
            m2: fold(m2),
            m3: fold(m3),
            m4: fold(m4),
        };
        for value in tail {
            let d = value - mean;
            let d2 = d * d;
            moments.m2 += d2;
            moments.m3 += d2 * d;
            moments.m4 += d2 * d2;
        }
        moments
    }

    fn push_slice(&mut self, values: &[f64]) {
        if values.len() < BATCH_FROM {
            values.iter().for_each(|&value| self.push(value));
            return;
        }
        for batch in values.chunks(BATCH_MAX) {
            self.merge(&Self::of_batch(batch));
        }
    }

    /// Combines another summary's moments with these, by the pairwise
    /// formulas of Chan and of Pébay.
    fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = *other;
            return;
        }
        let (a, b) = (self.count as f64, other.count as f64);
        let count = a + b;
        let delta = other.mean - self.mean;
        let delta_sq = delta * delta;
        let ab = a * b;
        let mean = self.mean + delta * (b / count);
        let m2 = self.m2 + other.m2 + delta_sq * ab / count;
        let m3 = self.m3
            + other.m3
            + delta_sq * delta * ab * (a - b) / (count * count)
            + 3.0 * delta * (a * other.m2 - b * self.m2) / count;
        let m4 = self.m4
            + other.m4
            + delta_sq * delta_sq * ab * (a * a - ab + b * b) / (count * count * count)
            + 6.0 * delta_sq * (a * a * other.m2 + b * b * self.m2) / (count * count)
            + 4.0 * delta * (a * other.m3 - b * self.m3) / count;
        *self = Self {
            count: self.count + other.count,
            mean,
            m2,
            m3,
            m4,
        };
    }

    /// The variance with n - 1 below the line, as `statistics.variance`.
    fn variance(&self) -> f64 {
        if self.count < 2 {
            return f64::NAN;
        }
        self.m2.max(0.0) / (self.count - 1) as f64
    }

    /// SciPy's default skewness: the biased estimate, g1.
    fn skewness(&self) -> f64 {
        let count = self.count as f64;
        (self.m3 / count) / (self.m2 / count).powf(1.5)
    }

    /// SciPy's default kurtosis: Fisher's, biased, so a normal
    /// distribution gives 0.
    fn kurtosis(&self) -> f64 {
        let count = self.count as f64;
        let variance = self.m2 / count;
        (self.m4 / count) / (variance * variance) - 3.0
    }
}

/// The smallest and largest of some values, NaN while there are none.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Extremes {
    min: f64,
    max: f64,
}

impl Default for Extremes {
    fn default() -> Self {
        Self {
            min: f64::NAN,
            max: f64::NAN,
        }
    }
}

impl Extremes {
    fn push(&mut self, value: f64) {
        // f64::min and f64::max ignore a NaN, so the first value replaces it.
        self.min = self.min.min(value);
        self.max = self.max.max(value);
    }

    fn push_slice(&mut self, values: &[f64]) {
        let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
        for &value in values {
            min = min.min(value);
            max = max.max(value);
        }
        if !values.is_empty() {
            self.push(min);
            self.push(max);
        }
    }

    fn merge(&mut self, other: &Self) {
        if !other.min.is_nan() {
            self.push(other.min);
            self.push(other.max);
        }
    }

    /// Whether every value is the same, which makes a variance exactly 0
    /// whatever rounding the running sums carry.
    fn all_equal(&self) -> bool {
        self.min == self.max
    }
}

/// What a summary covers, chosen when it is made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    /// Every value pushed.
    Whole,
}

/// The summary's numbers, enough to rebuild it exactly. Two summaries with
/// the same state read the same and change the same way.
#[derive(Clone, Debug, PartialEq)]
pub enum State {
    /// A whole stream: its count, mean, central moment sums and extremes.
    /// When `count` is 0 the rest are 0 in a state given out, and ignored
    /// in one given back.
    Whole {
        /// The number of values.
        count: u64,
        /// Their mean.
        mean: f64,
        /// The sum of squared deviations from the mean.
        m2: f64,
        /// The sum of cubed deviations from the mean.
        m3: f64,
        /// The sum of deviations from the mean to the fourth power.
        m4: f64,
        /// The smallest value.
        min: f64,
        /// The largest value.
        max: f64,
    },
}

/// Why a state cannot be a summary's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BadState {
    /// A number that must be finite is not. Names the field.
    NotFinite(&'static str),
    /// A sum of squared or fourth-power deviations is negative. Names it.
    Negative(&'static str),
    /// The smallest value is above the largest.
    MinAboveMax,
    /// The mean is outside the smallest and largest values.
    MeanOutside,
}

impl std::fmt::Display for BadState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFinite(field) => write!(f, "{field} must be finite"),
            Self::Negative(field) => write!(f, "{field} cannot be negative"),
            Self::MinAboveMax => f.write_str("min cannot be above max"),
            Self::MeanOutside => f.write_str("mean must lie between min and max"),
        }
    }
}

impl std::error::Error for BadState {}

/// A summary of a stream of numbers.
///
/// ```
/// use aloy_structures_core::running_stats::RunningStats;
///
/// let mut stats = RunningStats::whole();
/// stats.push_slice(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]).unwrap();
/// assert_eq!(stats.mean(), 5.0);
/// assert_eq!(stats.variance(), 32.0 / 7.0);
/// assert!(stats.push(f64::NAN).is_err());
/// assert_eq!(stats.count(), 8);
/// ```
#[derive(Clone, Debug)]
pub struct RunningStats {
    moments: Moments,
    /// Everything ever pushed, whatever the mode.
    all_time: Extremes,
}

impl RunningStats {
    /// An empty summary of a whole stream.
    pub fn whole() -> Self {
        Self {
            moments: Moments::default(),
            all_time: Extremes::default(),
        }
    }

    /// An empty summary in the given mode.
    pub fn new(mode: Mode) -> Self {
        match mode {
            Mode::Whole => Self::whole(),
        }
    }

    /// The mode the summary was made in.
    pub fn mode(&self) -> Mode {
        Mode::Whole
    }

    /// Adds a value, or refuses one that is not finite and changes nothing.
    /// O(1).
    pub fn push(&mut self, value: f64) -> Result<(), NotFinite> {
        if !value.is_finite() {
            return Err(NotFinite { index: 0, value });
        }
        self.moments.push(value);
        self.all_time.push(value);
        Ok(())
    }

    /// Adds values in order, or refuses them all, changing nothing, if any
    /// is not finite. O(n) for n values.
    pub fn push_slice(&mut self, values: &[f64]) -> Result<(), NotFinite> {
        check_finite(values)?;
        self.moments.push_slice(values);
        self.all_time.push_slice(values);
        Ok(())
    }

    /// The number of values summarised.
    pub fn count(&self) -> u64 {
        self.moments.count
    }

    /// The sum of the values summarised, 0 when there are none.
    pub fn sum(&self) -> f64 {
        if self.moments.count == 0 {
            return 0.0;
        }
        self.moments.mean * self.moments.count as f64
    }

    /// The mean.
    pub fn mean(&self) -> f64 {
        if self.moments.count == 0 {
            f64::NAN
        } else {
            self.moments.mean
        }
    }

    /// The variance, with n - 1 below the line. NaN below two values.
    pub fn variance(&self) -> f64 {
        if self.moments.count >= 2 && self.all_time.all_equal() {
            return 0.0;
        }
        self.moments.variance()
    }

    /// The standard deviation: the square root of the variance.
    pub fn stdev(&self) -> f64 {
        self.variance().sqrt()
    }

    /// The smallest value summarised.
    pub fn min(&self) -> f64 {
        self.all_time.min
    }

    /// The largest value summarised.
    pub fn max(&self) -> f64 {
        self.all_time.max
    }

    /// The smallest value ever pushed, whatever the mode.
    pub fn all_time_min(&self) -> f64 {
        self.all_time.min
    }

    /// The largest value ever pushed, whatever the mode.
    pub fn all_time_max(&self) -> f64 {
        self.all_time.max
    }

    /// The standard deviation as a fraction of the mean's size.
    pub fn coefficient_of_variation(&self) -> f64 {
        self.stdev() / self.mean().abs()
    }

    /// How many standard deviations `value` lies from the mean.
    ///
    /// NaN below two values or for a NaN. When every value summarised is
    /// the same, 0 for that value and an infinity of the right sign for any
    /// other, so `abs(z) > 3` still catches a departure from a constant.
    pub fn zscore(&self, value: f64) -> f64 {
        if self.count() < 2 || value.is_nan() {
            return f64::NAN;
        }
        let mean = self.mean();
        if self.all_time.all_equal() {
            return if value == self.all_time.min {
                0.0
            } else {
                f64::INFINITY.copysign(value - self.all_time.min)
            };
        }
        (value - mean) / self.stdev()
    }

    /// The skewness, as SciPy computes it by default. NaN below two values
    /// and when every value is the same. `None` in a mode without it.
    pub fn skewness(&self) -> Option<f64> {
        Some(if self.count() < 2 || self.all_time.all_equal() {
            f64::NAN
        } else {
            self.moments.skewness()
        })
    }

    /// The kurtosis, as SciPy computes it by default: Fisher's, so a normal
    /// distribution gives 0. NaN below two values and when every value is
    /// the same. `None` in a mode without it.
    pub fn kurtosis(&self) -> Option<f64> {
        Some(if self.count() < 2 || self.all_time.all_equal() {
            f64::NAN
        } else {
            self.moments.kurtosis()
        })
    }

    /// Adds another whole-stream summary's values to this one's, as if
    /// they had been pushed here. Fails, changing nothing, unless both
    /// summarise whole streams.
    pub fn merge(&mut self, other: &Self) -> Result<(), Mode> {
        self.moments.merge(&other.moments);
        self.all_time.merge(&other.all_time);
        Ok(())
    }

    /// Empties the summary, keeping its mode.
    pub fn clear(&mut self) {
        *self = Self::new(self.mode());
    }

    /// The numbers that rebuild this summary exactly.
    pub fn state(&self) -> State {
        if self.moments.count == 0 {
            // Zeros, not the NaN extremes, so that empty states are equal.
            return State::Whole {
                count: 0,
                mean: 0.0,
                m2: 0.0,
                m3: 0.0,
                m4: 0.0,
                min: 0.0,
                max: 0.0,
            };
        }
        let Moments {
            count,
            mean,
            m2,
            m3,
            m4,
        } = self.moments;
        State::Whole {
            count,
            mean,
            m2,
            m3,
            m4,
            min: self.all_time.min,
            max: self.all_time.max,
        }
    }

    /// Rebuilds a summary from its state, or says why the state cannot be
    /// one. It checks each number, not that they came from one stream.
    pub fn from_state(state: State) -> Result<Self, BadState> {
        match state {
            State::Whole {
                count,
                mean,
                m2,
                m3,
                m4,
                min,
                max,
            } => {
                if count == 0 {
                    return Ok(Self::whole());
                }
                for (name, number) in [
                    ("mean", mean),
                    ("m2", m2),
                    ("m3", m3),
                    ("m4", m4),
                    ("min", min),
                    ("max", max),
                ] {
                    if !number.is_finite() {
                        return Err(BadState::NotFinite(name));
                    }
                }
                if m2 < 0.0 {
                    return Err(BadState::Negative("m2"));
                }
                if m4 < 0.0 {
                    return Err(BadState::Negative("m4"));
                }
                if min > max {
                    return Err(BadState::MinAboveMax);
                }
                if mean < min || mean > max {
                    return Err(BadState::MeanOutside);
                }
                Ok(Self {
                    moments: Moments {
                        count,
                        mean,
                        m2,
                        m3,
                        m4,
                    },
                    all_time: Extremes { min, max },
                })
            }
        }
    }
}

impl PartialEq for RunningStats {
    fn eq(&self, other: &Self) -> bool {
        self.state() == other.state()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn whole(values: &[f64]) -> RunningStats {
        let mut stats = RunningStats::whole();
        for &value in values {
            stats.push(value).unwrap();
        }
        stats
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
    }

    #[test]
    fn an_empty_summary_reads_as_nan() {
        let stats = RunningStats::whole();
        assert_eq!(stats.count(), 0);
        assert_eq!(stats.sum(), 0.0);
        for read in [
            stats.mean(),
            stats.variance(),
            stats.stdev(),
            stats.min(),
            stats.max(),
            stats.all_time_min(),
            stats.all_time_max(),
            stats.coefficient_of_variation(),
            stats.zscore(1.0),
            stats.skewness().unwrap(),
            stats.kurtosis().unwrap(),
        ] {
            assert!(read.is_nan());
        }
    }

    #[test]
    fn one_value_has_a_mean_but_no_spread() {
        let stats = whole(&[3.5]);
        assert_eq!((stats.mean(), stats.min(), stats.max()), (3.5, 3.5, 3.5));
        assert!(stats.variance().is_nan());
        assert!(stats.zscore(3.5).is_nan());
    }

    #[test]
    fn the_basic_summary_matches_the_textbook() {
        let stats = whole(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
        assert_eq!(stats.count(), 8);
        assert_eq!(stats.sum(), 40.0);
        assert_eq!(stats.mean(), 5.0);
        assert!(close(stats.variance(), 32.0 / 7.0));
        assert_eq!((stats.min(), stats.max()), (2.0, 9.0));
        assert!(close(stats.zscore(9.0), 4.0 / (32.0_f64 / 7.0).sqrt()));
    }

    #[test]
    fn skewness_and_kurtosis_match_scipy() {
        // scipy.stats.skew and scipy.stats.kurtosis of these values.
        let stats = whole(&[1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 10.0]);
        assert!(close(stats.skewness().unwrap(), 1.770_149_282_475_531));
        assert!(close(stats.kurtosis().unwrap(), 1.629_215_708_465_370_2));
    }

    #[test]
    fn a_constant_stream_has_no_spread_and_flags_any_departure() {
        let stats = whole(&[0.1; 10]);
        assert_eq!(stats.variance(), 0.0);
        assert_eq!(stats.zscore(0.1), 0.0);
        assert_eq!(stats.zscore(0.2), f64::INFINITY);
        assert_eq!(stats.zscore(0.0), f64::NEG_INFINITY);
        assert!(stats.skewness().unwrap().is_nan());
    }

    #[test]
    fn a_value_that_is_not_finite_changes_nothing() {
        let mut stats = whole(&[1.0, 2.0]);
        let before = stats.state();
        assert_eq!(
            stats.push(f64::INFINITY),
            Err(NotFinite {
                index: 0,
                value: f64::INFINITY
            })
        );
        let refused = stats.push_slice(&[3.0, 4.0, f64::NAN, 5.0]).unwrap_err();
        assert_eq!(refused.index, 2);
        assert_eq!(stats.state(), before);
    }

    #[test]
    fn a_batch_agrees_with_pushes_one_at_a_time() {
        let values: Vec<f64> = (0..10_000)
            .map(|i| ((i * 7919) % 1000) as f64 / 10.0 + 1e6)
            .collect();
        let one_by_one = whole(&values);
        let mut batched = RunningStats::whole();
        batched.push_slice(&values).unwrap();
        assert_eq!(batched.count(), one_by_one.count());
        for (a, b) in [
            (batched.mean(), one_by_one.mean()),
            (batched.variance(), one_by_one.variance()),
            (batched.skewness().unwrap(), one_by_one.skewness().unwrap()),
            (batched.kurtosis().unwrap(), one_by_one.kurtosis().unwrap()),
        ] {
            assert!(close(a, b), "{a} against {b}");
        }
        assert_eq!(batched.min(), one_by_one.min());
        assert_eq!(batched.max(), one_by_one.max());
    }

    #[test]
    fn merging_agrees_with_pushing_everything_into_one() {
        let (left, right) = ([1.0, 5.0, 2.0, 8.0], [3.0, 3.0, 9.0, -4.0, 0.5]);
        let mut merged = whole(&left);
        merged.merge(&whole(&right)).unwrap();
        let all = whole(&[left.as_slice(), right.as_slice()].concat());
        assert_eq!(merged.count(), all.count());
        for (a, b) in [
            (merged.mean(), all.mean()),
            (merged.variance(), all.variance()),
            (merged.skewness().unwrap(), all.skewness().unwrap()),
            (merged.kurtosis().unwrap(), all.kurtosis().unwrap()),
        ] {
            assert!(close(a, b), "{a} against {b}");
        }
        assert_eq!((merged.min(), merged.max()), (-4.0, 9.0));
    }

    #[test]
    fn merging_an_empty_summary_either_way_changes_nothing() {
        let full = whole(&[1.0, 2.0, 4.0]);
        let mut into_empty = RunningStats::whole();
        into_empty.merge(&full).unwrap();
        assert_eq!(into_empty, full);
        let mut from_empty = full.clone();
        from_empty.merge(&RunningStats::whole()).unwrap();
        assert_eq!(from_empty, full);
    }

    #[test]
    fn a_state_rebuilds_the_summary_exactly() {
        let stats = whole(&[0.1, 0.7, 0.3, 2.9]);
        let rebuilt = RunningStats::from_state(stats.state()).unwrap();
        assert_eq!(rebuilt, stats);
        assert_eq!(rebuilt.variance().to_bits(), stats.variance().to_bits());
        let empty = RunningStats::whole();
        assert_eq!(RunningStats::from_state(empty.state()).unwrap(), empty);
    }

    /// A whole stream's state of 1.0 and 2.0, with the given numbers.
    fn whole_state(mean: f64, m2: f64, min: f64, max: f64) -> State {
        State::Whole {
            count: 2,
            mean,
            m2,
            m3: 0.0,
            m4: 0.125,
            min,
            max,
        }
    }

    #[test]
    fn a_state_with_impossible_numbers_is_refused() {
        assert!(RunningStats::from_state(whole_state(1.5, 0.5, 1.0, 2.0)).is_ok());
        let cases = [
            (
                whole_state(f64::NAN, 0.5, 1.0, 2.0),
                BadState::NotFinite("mean"),
            ),
            (whole_state(1.5, -1.0, 1.0, 2.0), BadState::Negative("m2")),
            (whole_state(1.5, 0.5, 3.0, 2.0), BadState::MinAboveMax),
            (whole_state(5.0, 0.5, 1.0, 4.0), BadState::MeanOutside),
        ];
        for (state, expected) in cases {
            assert_eq!(RunningStats::from_state(state).unwrap_err(), expected);
        }
    }

    #[test]
    fn clearing_keeps_the_mode() {
        let mut stats = whole(&[1.0, 2.0]);
        stats.clear();
        assert_eq!(stats, RunningStats::whole());
        assert_eq!(stats.mode(), Mode::Whole);
    }
}
