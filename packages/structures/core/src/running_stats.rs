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
//!
//! A half-life summary weights each value by half for every `halflife`
//! values pushed after it, normalised by the total weight as pandas'
//! `ewm(halflife=...)` does, so that its start does not lean towards zero.
//!
//! A count window keeps its last n values in a ring, slides its mean and
//! squared deviations as values come and go, and keeps its extremes in
//! monotonic queues. Its shape, trend and quantiles are computed from the
//! ring when read, and kept until the next push.

use std::collections::VecDeque;
use std::num::NonZeroUsize;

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

/// A sum of squares or fourth powers, which rounding can leave just below
/// zero, put back at zero. Unlike `f64::max`, it keeps a NaN, which says
/// the sum overflowed.
fn at_least_zero(sum: f64) -> f64 {
    if sum < 0.0 { 0.0 } else { sum }
}

/// A mean put back inside the extremes of the values it averages, which
/// rounding can leave it just outside. NaN extremes leave it as it is.
fn within(mean: f64, extremes: Extremes) -> f64 {
    if mean < extremes.min {
        extremes.min
    } else if mean > extremes.max {
        extremes.max
    } else {
        mean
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
/// to the second, third and fourth powers. The mean is kept as `shift`, a
/// value near it, plus `offset`, so that the mean of values far from zero,
/// such as timestamps, rounds in proportion to their spread rather than
/// their size as it moves.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Moments {
    count: u64,
    shift: f64,
    offset: f64,
    m2: f64,
    m3: f64,
    m4: f64,
}

impl Moments {
    fn mean(&self) -> f64 {
        self.shift + self.offset
    }

    fn push(&mut self, value: f64) {
        if self.count == 0 {
            self.shift = value;
        }
        let before = self.count as f64;
        self.count += 1;
        let count = self.count as f64;
        let delta = (value - self.shift) - self.offset;
        let step = delta / count;
        let step_sq = step * step;
        let term = delta * step * before;
        self.offset += step;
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
        let (mut m1, mut m2, mut m3, mut m4) =
            ([0.0_f64; 4], [0.0_f64; 4], [0.0_f64; 4], [0.0_f64; 4]);
        for lane in lanes {
            for (i, value) in lane.iter().enumerate() {
                let d = value - mean;
                let d2 = d * d;
                m1[i] += d;
                m2[i] += d2;
                m3[i] += d2 * d;
                m4[i] += d2 * d2;
            }
        }
        let fold = |sums: [f64; 4]| (sums[0] + sums[1]) + (sums[2] + sums[3]);
        let (mut s1, mut s2, mut s3, mut s4) = (fold(m1), fold(m2), fold(m3), fold(m4));
        for value in tail {
            let d = value - mean;
            let d2 = d * d;
            s1 += d;
            s2 += d2;
            s3 += d2 * d;
            s4 += d2 * d2;
        }
        // The first pass's mean rounds in proportion to the values' size,
        // which can be far above their spread, as with timestamps. The
        // deviations from it sum to about zero but not exactly; moving the
        // mean by their average and the sums with it, exactly, removes
        // that rounding (the corrected two-pass method).
        let e = s1 / count;
        Self {
            count: values.len() as u64,
            shift: mean,
            offset: e,
            m2: s2 - s1 * e,
            m3: s3 - 3.0 * e * s2 + 2.0 * count * e * e * e,
            m4: s4 - 4.0 * e * s3 + 6.0 * e * e * s2 - 3.0 * count * e * e * e * e,
        }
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
        let delta = (other.shift - self.shift) + (other.offset - self.offset);
        let delta_sq = delta * delta;
        let ab = a * b;
        let offset = self.offset + delta * (b / count);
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
            shift: self.shift,
            offset,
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
        at_least_zero(self.m2) / (self.count - 1) as f64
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

/// The most relative rounding a window's `m2` may carry before it is
/// recomputed from the values. Steady streams reach it only after millions
/// of pushes, so it costs nothing there; a stream that falls quiet after a
/// burst reaches it as the burst leaves.
const DRIFT_LIMIT: f64 = 1e-9;

/// The window's own statistics that are computed from its values when
/// read, kept until the next push.
#[derive(Clone, Debug, Default)]
struct Cache {
    /// The window's moments from two fresh passes.
    moments: Option<Moments>,
    slope: Option<f64>,
    /// The values in order, valid when `sorted_fresh` is set. The
    /// allocation is kept between pushes.
    sorted: Vec<f64>,
    sorted_fresh: bool,
}

impl Cache {
    fn clear(&mut self) {
        self.moments = None;
        self.slope = None;
        self.sorted_fresh = false;
    }
}

/// The last `size` values, in a ring, with their running mean and sum of
/// squared deviations and queues that keep the extremes.
#[derive(Clone, Debug)]
struct Window {
    size: usize,
    /// The values; once full, the oldest is at `head`.
    ring: Vec<f64>,
    head: usize,
    /// A value near the mean, set when the mean is recomputed. Values are
    /// slid in and out relative to it, so that the mean of values far from
    /// zero, such as timestamps, rounds in proportion to their spread
    /// rather than their size.
    shift: f64,
    /// The mean less `shift`.
    offset: f64,
    m2: f64,
    /// Pushes left before the mean and `m2` are recomputed from the ring.
    /// Sliding a value out and another in rounds a little each time, and
    /// recomputing once per `size` pushes bounds the drift at an amortised
    /// cost of two reads a push.
    until_refresh: usize,
    /// A bound on the rounding in `m2` since it was last recomputed, in
    /// units of the machine epsilon. When a large value leaves, `m2` falls
    /// by far more than its rounding does, and this says when what is left
    /// can no longer be trusted.
    drift: f64,
    /// The number of values this window has taken, which numbers them.
    taken: u64,
    /// Candidates for the minimum, numbered, oldest first, increasing:
    /// a value with a smaller one after it can never be the minimum.
    mins: VecDeque<(u64, f64)>,
    /// Candidates for the maximum, numbered, oldest first, decreasing.
    maxs: VecDeque<(u64, f64)>,
    cache: Cache,
}

impl Window {
    fn new(size: NonZeroUsize) -> Self {
        Self {
            size: size.get(),
            ring: Vec::new(),
            head: 0,
            shift: 0.0,
            offset: 0.0,
            m2: 0.0,
            until_refresh: size.get(),
            drift: 0.0,
            taken: 0,
            mins: VecDeque::new(),
            maxs: VecDeque::new(),
            cache: Cache::default(),
        }
    }

    fn len(&self) -> usize {
        self.ring.len()
    }

    /// The values, oldest first.
    fn ordered(&self) -> impl Iterator<Item = f64> + '_ {
        let (newer, older) = self.ring.split_at(self.head);
        older.iter().chain(newer).copied()
    }

    fn push(&mut self, value: f64) {
        self.cache.clear();
        let term = if self.ring.len() < self.size {
            if self.ring.is_empty() {
                (self.shift, self.offset, self.m2) = (value, 0.0, 0.0);
            }
            self.ring.push(value);
            let shifted = value - self.shift;
            let delta = shifted - self.offset;
            self.offset += delta / self.ring.len() as f64;
            delta * (shifted - self.offset)
        } else {
            let old = std::mem::replace(&mut self.ring[self.head], value);
            // A compare, not `%`: an integer division costs more than the rest.
            self.head += 1;
            if self.head == self.size {
                self.head = 0;
            }
            self.until_refresh -= 1;
            let (shifted, old_shifted) = (value - self.shift, old - self.shift);
            let delta = shifted - old_shifted;
            let old_offset = self.offset;
            self.offset += delta / self.size as f64;
            delta * (shifted - self.offset + old_shifted - old_offset)
        };
        self.m2 += term;
        self.drift += term.abs() + self.m2.abs();
        // Values too large to square overflow `m2`, and leaving then turns
        // it to NaN, which no comparison with the drift would catch.
        let stale = self.m2.is_nan() || self.drift * f64::EPSILON > DRIFT_LIMIT * self.m2;
        if self.until_refresh == 0 || stale {
            self.refresh();
        }
        let number = self.taken;
        self.taken += 1;
        while self.mins.back().is_some_and(|&(_, kept)| kept >= value) {
            self.mins.pop_back();
        }
        self.mins.push_back((number, value));
        while self.maxs.back().is_some_and(|&(_, kept)| kept <= value) {
            self.maxs.pop_back();
        }
        self.maxs.push_back((number, value));
        let oldest = self.taken.saturating_sub(self.size as u64);
        while self.mins.front().is_some_and(|&(n, _)| n < oldest) {
            self.mins.pop_front();
        }
        while self.maxs.front().is_some_and(|&(n, _)| n < oldest) {
            self.maxs.pop_front();
        }
    }

    fn push_slice(&mut self, values: &[f64]) {
        if values.len() < self.size {
            values.iter().for_each(|&value| self.push(value));
            return;
        }
        // Only the last `size` values stay, so the window is rebuilt from
        // them rather than slid through every value.
        let taken = self.taken + values.len() as u64;
        self.fill(&values[values.len() - self.size..], taken);
    }

    /// Replaces the window's values with these, oldest first, which must
    /// number no more than its size, the newest being the `taken`th taken.
    fn fill(&mut self, values: &[f64], taken: u64) {
        self.ring.clear();
        self.ring.extend_from_slice(values);
        self.head = 0;
        self.taken = taken;
        self.refresh();
        self.number_extremes();
    }

    /// Rebuilds the queues of extremes from the ring.
    fn number_extremes(&mut self) {
        self.mins.clear();
        self.maxs.clear();
        let first = self.taken - self.ring.len() as u64;
        let ordered: Vec<f64> = self.ordered().collect();
        for (offset, value) in ordered.into_iter().enumerate() {
            let number = first + offset as u64;
            while self.mins.back().is_some_and(|&(_, kept)| kept >= value) {
                self.mins.pop_back();
            }
            self.mins.push_back((number, value));
            while self.maxs.back().is_some_and(|&(_, kept)| kept <= value) {
                self.maxs.pop_back();
            }
            self.maxs.push_back((number, value));
        }
    }

    /// Recomputes the mean and squared deviations from the ring.
    fn refresh(&mut self) {
        self.cache.clear();
        self.until_refresh = self.size;
        self.drift = 0.0;
        if self.ring.is_empty() {
            (self.shift, self.offset, self.m2) = (0.0, 0.0, 0.0);
            return;
        }
        let moments = Moments::of_batch(&self.ring);
        (self.shift, self.offset, self.m2) = (moments.mean(), 0.0, moments.m2);
    }

    fn extremes(&self) -> Extremes {
        match (self.mins.front(), self.maxs.front()) {
            (Some(&(_, min)), Some(&(_, max))) => Extremes { min, max },
            _ => Extremes::default(),
        }
    }

    /// The moments of the values, from two fresh passes.
    fn moments(&mut self) -> Moments {
        if self.cache.moments.is_none() && !self.ring.is_empty() {
            self.cache.moments = Some(Moments::of_batch(&self.ring));
        }
        self.cache.moments.unwrap_or_default()
    }

    /// The slope of the least-squares line through the values against
    /// their positions, oldest at 0.
    fn slope(&mut self) -> f64 {
        if let Some(slope) = self.cache.slope {
            return slope;
        }
        let count = self.ring.len();
        let slope = if count < 2 {
            f64::NAN
        } else if self.extremes().all_equal() {
            0.0
        } else {
            let n = count as f64;
            let centre = (n - 1.0) / 2.0;
            let (shift, offset) = (self.shift, self.offset);
            let products: f64 = self
                .ordered()
                .enumerate()
                .map(|(i, value)| (i as f64 - centre) * ((value - shift) - offset))
                .sum();
            // The sum of squared distances of 0..n from their centre.
            products / (n * (n * n - 1.0) / 12.0)
        };
        self.cache.slope = Some(slope);
        slope
    }

    fn sorted(&mut self) -> &[f64] {
        if !self.cache.sorted_fresh {
            self.cache.sorted.clear();
            self.cache.sorted.extend_from_slice(&self.ring);
            self.cache.sorted.sort_unstable_by(f64::total_cmp);
            self.cache.sorted_fresh = true;
        }
        &self.cache.sorted
    }
}

/// Interpolates between two values as NumPy does, which keeps the result
/// within them and gives `b` exactly at `t` of 1.
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    let difference = b - a;
    if t >= 0.5 {
        b - difference * (1.0 - t)
    } else {
        a + difference * t
    }
}

/// Every value, weighted by half for each `halflife` values pushed after
/// it, with the weights normalised as pandas' `ewm(halflife=...)` does.
#[derive(Clone, Copy, Debug)]
struct Decayed {
    halflife: f64,
    /// The factor each weight shrinks by at every push: 2^(-1/halflife).
    decay: f64,
    count: u64,
    /// The sum of the weights, the newest weighing 1.
    weight: f64,
    /// The sum of the squared weights, for pandas' unbiased variance.
    weight_sq: f64,
    /// The weighted mean is `shift` plus `offset`, as for a whole stream,
    /// `shift` being the first value.
    shift: f64,
    offset: f64,
    /// The weighted sum of squared deviations from the mean.
    m2: f64,
}

impl Decayed {
    fn new(halflife: f64) -> Self {
        Self {
            halflife,
            decay: (-1.0 / halflife).exp2(),
            count: 0,
            weight: 0.0,
            weight_sq: 0.0,
            shift: 0.0,
            offset: 0.0,
            m2: 0.0,
        }
    }

    /// Adds a value of weight 1 after shrinking every earlier weight: a
    /// weighted form of Welford's update.
    fn push(&mut self, value: f64) {
        if self.count == 0 {
            self.shift = value;
        }
        self.count += 1;
        self.weight = self.weight * self.decay + 1.0;
        self.weight_sq = self.weight_sq * (self.decay * self.decay) + 1.0;
        self.m2 *= self.decay;
        let shifted = value - self.shift;
        let delta = shifted - self.offset;
        self.offset += delta / self.weight;
        self.m2 += delta * (shifted - self.offset);
    }

    fn mean(&self) -> f64 {
        self.shift + self.offset
    }

    /// pandas' default `ewm(...).var()`: the weighted variance times
    /// W^2 / (W^2 - sum of squared weights), which plays the part of
    /// n / (n - 1) for weighted values.
    fn variance(&self) -> f64 {
        let squared = self.weight * self.weight;
        let room = squared - self.weight_sq;
        if self.count < 2 || room <= 0.0 {
            return f64::NAN;
        }
        at_least_zero(self.m2) * self.weight / room
    }
}

/// What a summary covers, chosen when it is made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    /// Every value pushed.
    Whole,
    /// The last n values.
    Window(NonZeroUsize),
    /// Every value, a value pushed n values ago weighing half as much as
    /// the newest. The half-life must be positive and finite.
    HalfLife(f64),
}

/// The summary's numbers, enough to rebuild it. Two summaries with the
/// same state read the same.
#[derive(Clone, Debug, PartialEq)]
pub enum State {
    /// A whole stream: its count, mean, central moment sums and extremes.
    /// When `count` is 0 the rest are 0 in a state given out, and ignored
    /// in one given back. It rebuilds the summary exactly.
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
    /// A count window: its size, its values, oldest first, and the
    /// extremes of everything it was ever given. When there are no values
    /// the extremes are 0 in a state given out, and ignored in one given
    /// back. Its mean and variance are recomputed from the values, so they
    /// may differ from the original's in the last digit.
    Window {
        /// The most values it keeps.
        size: NonZeroUsize,
        /// The values it holds, oldest first.
        values: Vec<f64>,
        /// The smallest value ever pushed.
        all_time_min: f64,
        /// The largest value ever pushed.
        all_time_max: f64,
    },
    /// A half-life summary: its half-life, count, weights, weighted mean,
    /// weighted squared deviations and extremes. When `count` is 0 the rest
    /// but `halflife` are 0 in a state given out, and ignored in one given
    /// back. It rebuilds the summary exactly.
    HalfLife {
        /// The number of pushes that halves a value's weight.
        halflife: f64,
        /// The number of values.
        count: u64,
        /// The sum of the weights, the newest weighing 1.
        weight: f64,
        /// The sum of the squared weights.
        weight_sq: f64,
        /// The weighted mean.
        mean: f64,
        /// The weighted sum of squared deviations from the mean.
        m2: f64,
        /// The smallest value.
        min: f64,
        /// The largest value.
        max: f64,
    },
}

/// Why a state cannot be a summary's. Each carries the numbers at fault.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BadState {
    /// A number that must be finite is not: its field and value.
    NotFinite(&'static str, f64),
    /// One of a window's values is not finite: its index and value.
    ValueNotFinite(usize, f64),
    /// A sum of squared or fourth-power deviations is negative: its field
    /// and value.
    Negative(&'static str, f64),
    /// The smallest value is above the largest: the two.
    MinAboveMax(f64, f64),
    /// The mean is outside the smallest and largest values: the mean, then
    /// the two.
    MeanOutside(f64, f64, f64),
    /// A window holds more values than its size: the size and the number.
    TooManyValues(usize, usize),
    /// A window's values reach outside the all-time extremes: the smallest
    /// and largest value, then the all-time two.
    OutsideAllTime(f64, f64, f64, f64),
    /// A half-life is not positive and finite: the half-life.
    BadHalfLife(f64),
    /// Weights that no stream of values gives: the sum of the weights and
    /// of their squares.
    BadWeights(f64, f64),
}

impl std::fmt::Display for BadState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::NotFinite(field, value) => write!(f, "{field} must be finite, but is {value:?}"),
            Self::ValueNotFinite(index, value) => {
                write!(
                    f,
                    "every value must be finite, but value {index} is {value:?}"
                )
            }
            Self::Negative(field, value) => {
                write!(f, "{field} cannot be negative, but is {value:?}")
            }
            Self::MinAboveMax(min, max) => {
                write!(
                    f,
                    "min cannot be above max, but min is {min:?} and max is {max:?}"
                )
            }
            Self::MeanOutside(mean, min, max) => write!(
                f,
                "mean must lie between min and max, but is {mean:?}, outside {min:?} to {max:?}"
            ),
            Self::TooManyValues(size, count) => {
                write!(f, "a window of {size} cannot hold {count} values")
            }
            Self::OutsideAllTime(low, high, min, max) => write!(
                f,
                "every value must lie between all_time_min and all_time_max, but the values \
                 run from {low:?} to {high:?}, outside {min:?} to {max:?}"
            ),
            Self::BadHalfLife(halflife) => {
                write!(
                    f,
                    "halflife must be positive and finite, but is {halflife:?}"
                )
            }
            Self::BadWeights(weight, weight_sq) => write!(
                f,
                "weight and weight_sq must be at least 1, with weight_sq no more than weight, \
                 but weight is {weight:?} and weight_sq is {weight_sq:?}"
            ),
        }
    }
}

impl std::error::Error for BadState {}

/// Why a quantile cannot be read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QuantileError {
    /// The mode stores no values to read one from.
    NoValues,
    /// The fraction is outside 0 to 1, or NaN.
    OutOfRange,
}

impl std::fmt::Display for QuantileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoValues => f.write_str("only a window stores values to read a quantile from"),
            Self::OutOfRange => f.write_str("a quantile's fraction must run from 0 to 1"),
        }
    }
}

impl std::error::Error for QuantileError {}

#[derive(Clone, Debug)]
enum Kind {
    Whole(Moments),
    Window(Window),
    HalfLife(Decayed),
}

/// A summary of a stream of numbers.
///
/// ```
/// use std::num::NonZeroUsize;
///
/// use aloy_structures_core::running_stats::{Mode, RunningStats};
///
/// let mut stats = RunningStats::whole();
/// stats.push_slice(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]).unwrap();
/// assert_eq!(stats.mean(), 5.0);
/// assert_eq!(stats.variance(), 32.0 / 7.0);
/// assert!(stats.push(f64::NAN).is_err());
/// assert_eq!(stats.count(), 8);
///
/// let mut last_three = RunningStats::new(Mode::Window(NonZeroUsize::new(3).unwrap()));
/// last_three.push_slice(&[1.0, 9.0, 2.0, 3.0, 4.0]).unwrap();
/// assert_eq!((last_three.mean(), last_three.max()), (3.0, 4.0));
/// assert_eq!(last_three.all_time_max(), 9.0);
/// assert_eq!(last_three.slope(), Some(1.0));
/// ```
#[derive(Clone, Debug)]
pub struct RunningStats {
    kind: Kind,
    /// Everything ever pushed, whatever the mode.
    all_time: Extremes,
}

impl RunningStats {
    /// An empty summary of a whole stream.
    pub fn whole() -> Self {
        Self::new(Mode::Whole)
    }

    /// An empty summary in the given mode.
    ///
    /// # Panics
    ///
    /// If a half-life is not positive and finite.
    pub fn new(mode: Mode) -> Self {
        let kind = match mode {
            Mode::Whole => Kind::Whole(Moments::default()),
            Mode::Window(size) => Kind::Window(Window::new(size)),
            Mode::HalfLife(halflife) => {
                assert!(
                    halflife > 0.0 && halflife.is_finite(),
                    "a half-life must be positive and finite, not {halflife}"
                );
                Kind::HalfLife(Decayed::new(halflife))
            }
        };
        Self {
            kind,
            all_time: Extremes::default(),
        }
    }

    /// The mode the summary was made in.
    pub fn mode(&self) -> Mode {
        match &self.kind {
            Kind::Whole(_) => Mode::Whole,
            Kind::Window(window) => {
                Mode::Window(NonZeroUsize::new(window.size).expect("a window is never empty"))
            }
            Kind::HalfLife(decayed) => Mode::HalfLife(decayed.halflife),
        }
    }

    /// Adds a value, or refuses one that is not finite and changes nothing.
    /// O(1), amortised in a window.
    pub fn push(&mut self, value: f64) -> Result<(), NotFinite> {
        if !value.is_finite() {
            return Err(NotFinite { index: 0, value });
        }
        match &mut self.kind {
            Kind::Whole(moments) => moments.push(value),
            Kind::Window(window) => window.push(value),
            Kind::HalfLife(decayed) => decayed.push(value),
        }
        self.all_time.push(value);
        Ok(())
    }

    /// Adds values in order, or refuses them all, changing nothing, if any
    /// is not finite. O(n) for n values.
    pub fn push_slice(&mut self, values: &[f64]) -> Result<(), NotFinite> {
        check_finite(values)?;
        match &mut self.kind {
            Kind::Whole(moments) => moments.push_slice(values),
            Kind::Window(window) => window.push_slice(values),
            Kind::HalfLife(decayed) => values.iter().for_each(|&value| decayed.push(value)),
        }
        self.all_time.push_slice(values);
        Ok(())
    }

    /// The number of values summarised: in a window, those it holds.
    pub fn count(&self) -> u64 {
        match &self.kind {
            Kind::Whole(moments) => moments.count,
            Kind::Window(window) => window.len() as u64,
            Kind::HalfLife(decayed) => decayed.count,
        }
    }

    /// The mean, and the weight it is an average of, before an empty
    /// summary's mean is made NaN.
    fn raw_mean(&self) -> (f64, f64) {
        match &self.kind {
            Kind::Whole(moments) => (within(moments.mean(), self.all_time), moments.count as f64),
            Kind::Window(window) => (
                within(window.shift + window.offset, window.extremes()),
                window.len() as f64,
            ),
            Kind::HalfLife(decayed) => (within(decayed.mean(), self.all_time), decayed.weight),
        }
    }

    /// The sum of the values summarised, 0 when there are none. With a
    /// half-life, the weighted sum, the newest value counting 1.
    pub fn sum(&self) -> f64 {
        let (mean, count) = self.raw_mean();
        if count == 0.0 { 0.0 } else { mean * count }
    }

    /// The mean.
    pub fn mean(&self) -> f64 {
        let (mean, count) = self.raw_mean();
        if count == 0.0 { f64::NAN } else { mean }
    }

    /// The extremes of the values summarised.
    fn extremes(&self) -> Extremes {
        match &self.kind {
            Kind::Whole(_) | Kind::HalfLife(_) => self.all_time,
            Kind::Window(window) => window.extremes(),
        }
    }

    /// The variance, with n - 1 below the line. NaN below two values.
    pub fn variance(&self) -> f64 {
        if self.count() >= 2 && self.extremes().all_equal() {
            return 0.0;
        }
        match &self.kind {
            Kind::Whole(moments) => moments.variance(),
            Kind::Window(window) => Moments {
                count: window.len() as u64,
                m2: window.m2,
                ..Moments::default()
            }
            .variance(),
            Kind::HalfLife(decayed) => decayed.variance(),
        }
    }

    /// The standard deviation: the square root of the variance.
    pub fn stdev(&self) -> f64 {
        self.variance().sqrt()
    }

    /// The smallest value summarised: in a window, of those it holds.
    pub fn min(&self) -> f64 {
        self.extremes().min
    }

    /// The largest value summarised: in a window, of those it holds.
    pub fn max(&self) -> f64 {
        self.extremes().max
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

    /// How many standard deviations `value` lies from the mean,
    /// `(value - mean) / stdev`.
    ///
    /// NaN below two values or for a NaN. When the values summarised are
    /// all equal the standard deviation is 0 and that division has no
    /// answer, so it is 0 for a value equal to them and an infinity of the
    /// right sign for any other. A spike test such as `abs(z) > 3` then
    /// flags the first change in a steady stream.
    pub fn zscore(&self, value: f64) -> f64 {
        if self.count() < 2 || value.is_nan() {
            return f64::NAN;
        }
        let extremes = self.extremes();
        if extremes.all_equal() {
            return if value == extremes.min {
                0.0
            } else {
                f64::INFINITY.copysign(value - extremes.min)
            };
        }
        (value - self.mean()) / self.stdev()
    }

    /// The moments the shape is read from, or `None` in a mode without
    /// them. `None` inside when the shape is undefined: below two values,
    /// or every value the same.
    fn shape_moments(&mut self) -> Option<Option<Moments>> {
        let undefined = self.count() < 2 || self.extremes().all_equal();
        let moments = match &mut self.kind {
            Kind::Whole(moments) => *moments,
            Kind::Window(window) => window.moments(),
            Kind::HalfLife(_) => return None,
        };
        Some((!undefined).then_some(moments))
    }

    /// The skewness, as SciPy computes it by default. NaN below two values
    /// and when every value is the same. `None` in a mode without it.
    pub fn skewness(&mut self) -> Option<f64> {
        self.shape_moments()
            .map(|moments| moments.map_or(f64::NAN, |m| m.skewness()))
    }

    /// The kurtosis, as SciPy computes it by default: Fisher's, so a normal
    /// distribution gives 0. NaN below two values and when every value is
    /// the same. `None` in a mode without it.
    pub fn kurtosis(&mut self) -> Option<f64> {
        self.shape_moments()
            .map(|moments| moments.map_or(f64::NAN, |m| m.kurtosis()))
    }

    /// The least-squares trend of a window's values against their order,
    /// per value. NaN below two values. `None` without a window.
    pub fn slope(&mut self) -> Option<f64> {
        match &mut self.kind {
            Kind::Window(window) => Some(window.slope()),
            Kind::Whole(_) | Kind::HalfLife(_) => None,
        }
    }

    /// The value below which a fraction `q` of a window's values lie,
    /// interpolated linearly between neighbours as `numpy.quantile` does
    /// by default. NaN for an empty window.
    pub fn quantile(&mut self, q: f64) -> Result<f64, QuantileError> {
        let Kind::Window(window) = &mut self.kind else {
            return Err(QuantileError::NoValues);
        };
        if !(0.0..=1.0).contains(&q) {
            return Err(QuantileError::OutOfRange);
        }
        let sorted = window.sorted();
        let Some(last) = sorted.len().checked_sub(1) else {
            return Ok(f64::NAN);
        };
        let position = q * last as f64;
        let below = position.floor();
        let low = below as usize;
        let high = (low + 1).min(last);
        Ok(lerp(sorted[low], sorted[high], position - below))
    }

    /// A window's values, oldest first, or `None` without a window.
    pub fn values(&self) -> Option<Vec<f64>> {
        match &self.kind {
            Kind::Window(window) => Some(window.ordered().collect()),
            Kind::Whole(_) | Kind::HalfLife(_) => None,
        }
    }

    /// Adds another whole-stream summary's values to this one's, as if
    /// they had been pushed here. Unless both summarise whole streams it
    /// changes nothing and gives the mode of the first that does not.
    pub fn merge(&mut self, other: &Self) -> Result<(), Mode> {
        let theirs = match &other.kind {
            Kind::Whole(moments) => *moments,
            Kind::Window(_) | Kind::HalfLife(_) => return Err(other.mode()),
        };
        let Kind::Whole(mine) = &mut self.kind else {
            return Err(self.mode());
        };
        mine.merge(&theirs);
        self.all_time.merge(&other.all_time);
        Ok(())
    }

    /// Empties the summary, keeping its mode.
    pub fn clear(&mut self) {
        *self = Self::new(self.mode());
    }

    /// The numbers that rebuild this summary.
    pub fn state(&self) -> State {
        let all_time = if self.all_time.min.is_nan() {
            // Zeros, not the NaN extremes, so that empty states are equal.
            Extremes { min: 0.0, max: 0.0 }
        } else {
            self.all_time
        };
        match &self.kind {
            Kind::Whole(moments) => {
                let moments = if moments.count == 0 {
                    Moments::default()
                } else {
                    *moments
                };
                // Rounding can leave the mean just outside the extremes and a
                // sum of fourth powers just below zero, where no stream of
                // values could; they are put back so that the state rebuilds.
                State::Whole {
                    count: moments.count,
                    mean: within(moments.mean(), all_time),
                    m2: at_least_zero(moments.m2),
                    m3: moments.m3,
                    m4: at_least_zero(moments.m4),
                    min: all_time.min,
                    max: all_time.max,
                }
            }
            Kind::Window(window) => State::Window {
                size: NonZeroUsize::new(window.size).expect("a window is never empty"),
                values: window.ordered().collect(),
                all_time_min: all_time.min,
                all_time_max: all_time.max,
            },
            Kind::HalfLife(decayed) => {
                let empty = decayed.count == 0;
                let or_zero = |number: f64| if empty { 0.0 } else { number };
                State::HalfLife {
                    halflife: decayed.halflife,
                    count: decayed.count,
                    weight: or_zero(decayed.weight),
                    weight_sq: or_zero(decayed.weight_sq),
                    mean: or_zero(within(decayed.mean(), all_time)),
                    m2: or_zero(at_least_zero(decayed.m2)),
                    min: all_time.min,
                    max: all_time.max,
                }
            }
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
                        return Err(BadState::NotFinite(name, number));
                    }
                }
                if m2 < 0.0 {
                    return Err(BadState::Negative("m2", m2));
                }
                if m4 < 0.0 {
                    return Err(BadState::Negative("m4", m4));
                }
                if min > max {
                    return Err(BadState::MinAboveMax(min, max));
                }
                if mean < min || mean > max {
                    return Err(BadState::MeanOutside(mean, min, max));
                }
                Ok(Self {
                    kind: Kind::Whole(Moments {
                        count,
                        shift: mean,
                        offset: 0.0,
                        m2,
                        m3,
                        m4,
                    }),
                    all_time: Extremes { min, max },
                })
            }
            State::Window {
                size,
                values,
                all_time_min,
                all_time_max,
            } => {
                let mut stats = Self::new(Mode::Window(size));
                if values.is_empty() {
                    return Ok(stats);
                }
                if values.len() > size.get() {
                    return Err(BadState::TooManyValues(size.get(), values.len()));
                }
                if let Err(refused) = check_finite(&values) {
                    return Err(BadState::ValueNotFinite(refused.index, refused.value));
                }
                for (name, number) in [
                    ("all_time_min", all_time_min),
                    ("all_time_max", all_time_max),
                ] {
                    if !number.is_finite() {
                        return Err(BadState::NotFinite(name, number));
                    }
                }
                let mut held = Extremes::default();
                held.push_slice(&values);
                if held.min < all_time_min || held.max > all_time_max {
                    return Err(BadState::OutsideAllTime(
                        held.min,
                        held.max,
                        all_time_min,
                        all_time_max,
                    ));
                }
                if let Kind::Window(window) = &mut stats.kind {
                    window.fill(&values, values.len() as u64);
                }
                stats.all_time = Extremes {
                    min: all_time_min,
                    max: all_time_max,
                };
                Ok(stats)
            }
            State::HalfLife {
                halflife,
                count,
                weight,
                weight_sq,
                mean,
                m2,
                min,
                max,
            } => {
                if !(halflife > 0.0 && halflife.is_finite()) {
                    return Err(BadState::BadHalfLife(halflife));
                }
                let mut decayed = Decayed::new(halflife);
                if count == 0 {
                    return Ok(Self {
                        kind: Kind::HalfLife(decayed),
                        all_time: Extremes::default(),
                    });
                }
                for (name, number) in [
                    ("weight", weight),
                    ("weight_sq", weight_sq),
                    ("mean", mean),
                    ("m2", m2),
                    ("min", min),
                    ("max", max),
                ] {
                    if !number.is_finite() {
                        return Err(BadState::NotFinite(name, number));
                    }
                }
                if weight < 1.0 || weight_sq < 1.0 || weight_sq > weight {
                    return Err(BadState::BadWeights(weight, weight_sq));
                }
                if m2 < 0.0 {
                    return Err(BadState::Negative("m2", m2));
                }
                if min > max {
                    return Err(BadState::MinAboveMax(min, max));
                }
                if mean < min || mean > max {
                    return Err(BadState::MeanOutside(mean, min, max));
                }
                decayed.count = count;
                decayed.weight = weight;
                decayed.weight_sq = weight_sq;
                decayed.shift = mean;
                decayed.m2 = m2;
                Ok(Self {
                    kind: Kind::HalfLife(decayed),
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
        let mut stats = RunningStats::whole();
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
        let mut stats = whole(&[1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 10.0]);
        assert!(close(stats.skewness().unwrap(), 1.770_149_282_475_531));
        assert!(close(stats.kurtosis().unwrap(), 1.629_215_708_465_370_2));
    }

    #[test]
    fn a_constant_stream_has_no_spread_and_flags_any_departure() {
        let mut stats = whole(&[0.1; 10]);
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
        let mut one_by_one = whole(&values);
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
        let mut all = whole(&[left.as_slice(), right.as_slice()].concat());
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
        // Compared as messages, since a NaN in the error is unequal to itself.
        let cases = [
            (
                whole_state(f64::NAN, 0.5, 1.0, 2.0),
                "mean must be finite, but is NaN",
            ),
            (
                whole_state(1.5, -1.0, 1.0, 2.0),
                "m2 cannot be negative, but is -1.0",
            ),
            (
                whole_state(1.5, 0.5, 3.0, 2.0),
                "min cannot be above max, but min is 3.0 and max is 2.0",
            ),
            (
                whole_state(5.0, 0.5, 1.0, 4.0),
                "mean must lie between min and max, but is 5.0, outside 1.0 to 4.0",
            ),
        ];
        for (state, expected) in cases {
            assert_eq!(
                RunningStats::from_state(state).unwrap_err().to_string(),
                expected
            );
        }
        let mut negative = whole_state(1.5, 0.5, 1.0, 2.0);
        if let State::Whole { m4, .. } = &mut negative {
            *m4 = -0.25;
        }
        assert_eq!(
            RunningStats::from_state(negative).unwrap_err(),
            BadState::Negative("m4", -0.25)
        );
    }

    fn window(size: usize, values: &[f64]) -> RunningStats {
        let mut stats = RunningStats::new(Mode::Window(NonZeroUsize::new(size).unwrap()));
        for &value in values {
            stats.push(value).unwrap();
        }
        stats
    }

    #[test]
    fn a_window_summarises_only_its_last_values() {
        let mut stats = window(3, &[100.0, -50.0, 1.0, 2.0, 6.0]);
        assert_eq!(stats.count(), 3);
        assert_eq!(stats.values(), Some(vec![1.0, 2.0, 6.0]));
        assert!(close(stats.mean(), 3.0));
        assert!(close(stats.sum(), 9.0));
        assert!(close(stats.variance(), 7.0));
        assert_eq!((stats.min(), stats.max()), (1.0, 6.0));
        assert_eq!((stats.all_time_min(), stats.all_time_max()), (-50.0, 100.0));
        let mut fresh = whole(&[1.0, 2.0, 6.0]);
        assert!(close(stats.skewness().unwrap(), fresh.skewness().unwrap()));
        assert!(close(stats.kurtosis().unwrap(), fresh.kurtosis().unwrap()));
    }

    #[test]
    fn a_window_of_one_holds_the_latest_value() {
        let stats = window(1, &[3.0, 8.0, 5.0]);
        assert_eq!(stats.values(), Some(vec![5.0]));
        assert_eq!((stats.mean(), stats.min(), stats.max()), (5.0, 5.0, 5.0));
        assert!(stats.variance().is_nan());
    }

    #[test]
    fn extremes_leave_with_their_values() {
        let mut stats = window(3, &[]);
        let mut seen = Vec::new();
        for value in [5.0, 1.0, 4.0, 3.0, 2.0, 9.0, 0.0] {
            stats.push(value).unwrap();
            seen.push((stats.min(), stats.max()));
        }
        assert_eq!(
            seen,
            [
                (5.0, 5.0),
                (1.0, 5.0),
                (1.0, 5.0),
                (1.0, 4.0),
                (2.0, 4.0),
                (2.0, 9.0),
                (0.0, 9.0),
            ]
        );
    }

    #[test]
    fn a_window_that_settles_to_a_constant_has_no_spread() {
        // Large values that slid out leave rounding behind in the running
        // sums; the extremes say the window is constant all the same.
        let mut values = vec![1e12, -3e11, 7e12];
        values.extend([0.1; 5]);
        let stats = window(4, &values);
        assert_eq!(stats.variance(), 0.0);
        assert_eq!(stats.zscore(0.1), 0.0);
    }

    #[test]
    fn a_window_that_falls_quiet_after_a_burst_is_exact_again() {
        let stats = window(3, &[999_998.375, 0.0, 0.0, 0.125]);
        let fresh = whole(&[0.0, 0.0, 0.125]);
        assert!((stats.variance() - fresh.variance()).abs() <= 1e-15 * fresh.variance());
        assert!((stats.mean() - fresh.mean()).abs() <= 1e-15 * fresh.mean());
    }

    #[test]
    fn a_long_run_stays_accurate() {
        let mut stats = window(10, &[]);
        for i in 0..100_003 {
            let value = if i % 2 == 0 { 1e9 + f64::from(i) } else { -1e9 };
            stats.push(value).unwrap();
        }
        let held = stats.values().unwrap();
        let mut fresh = whole(&held);
        assert!(close(stats.mean(), fresh.mean()));
        assert!(close(stats.variance(), fresh.variance()));
        assert!(close(stats.skewness().unwrap(), fresh.skewness().unwrap()));
    }

    #[test]
    fn a_long_slice_agrees_with_pushes_one_at_a_time() {
        let values: Vec<f64> = (0..50).map(|i| ((i * 37) % 11) as f64).collect();
        for size in [1, 7, 49, 50, 80] {
            let mut one_by_one = window(size, &values[..3]);
            let mut sliced = one_by_one.clone();
            for &value in &values {
                one_by_one.push(value).unwrap();
            }
            sliced.push_slice(&values).unwrap();
            assert_eq!(sliced.values(), one_by_one.values());
            assert_eq!(sliced.count(), one_by_one.count());
            assert_eq!(
                (sliced.min(), sliced.max()),
                (one_by_one.min(), one_by_one.max())
            );
            assert!(close(sliced.mean(), one_by_one.mean()));
            assert!(close(sliced.variance(), one_by_one.variance()) || size == 1);
            // The window goes on sliding as if it had taken each value.
            for value in [100.0, -100.0, 3.0] {
                sliced.push(value).unwrap();
                one_by_one.push(value).unwrap();
                assert_eq!(
                    (sliced.min(), sliced.max()),
                    (one_by_one.min(), one_by_one.max())
                );
            }
        }
    }

    #[test]
    fn quantiles_interpolate_as_numpy_does() {
        let mut stats = window(10, &[4.0, 1.0, 3.0, 2.0]);
        // numpy.quantile([4, 1, 3, 2], q) for each q.
        for (q, expected) in [(0.0, 1.0), (0.25, 1.75), (0.5, 2.5), (0.9, 3.7), (1.0, 4.0)] {
            assert!(close(stats.quantile(q).unwrap(), expected), "q = {q}");
        }
        assert_eq!(stats.quantile(1.5), Err(QuantileError::OutOfRange));
        assert_eq!(stats.quantile(f64::NAN), Err(QuantileError::OutOfRange));
        assert!(window(5, &[]).quantile(0.5).unwrap().is_nan());
        assert_eq!(whole(&[1.0]).quantile(0.5), Err(QuantileError::NoValues));
        stats.push(10.0).unwrap();
        assert_eq!(stats.quantile(1.0), Ok(10.0));
    }

    #[test]
    fn slope_is_the_fitted_trend_per_value() {
        let mut stats = window(4, &[50.0, 1.0, 3.0, 5.0, 7.0]);
        assert!(close(stats.slope().unwrap(), 2.0));
        stats.push(0.0).unwrap();
        // 3, 5, 7, 0: the least-squares line falls by 0.7 a value.
        assert!(close(stats.slope().unwrap(), -0.7));
        assert_eq!(window(3, &[2.0, 2.0, 2.0]).slope(), Some(0.0));
        assert!(window(3, &[2.0]).slope().unwrap().is_nan());
        assert_eq!(whole(&[1.0, 2.0]).slope(), None);
    }

    #[test]
    fn windows_do_not_merge() {
        let mut stats = window(3, &[1.0]);
        let size = NonZeroUsize::new(3).unwrap();
        assert_eq!(stats.merge(&whole(&[1.0])), Err(Mode::Window(size)));
        let mut total = whole(&[2.0]);
        assert_eq!(total.merge(&stats), Err(Mode::Window(size)));
        assert_eq!(total, whole(&[2.0]));
    }

    #[test]
    fn a_window_state_rebuilds_its_values_and_extremes() {
        let stats = window(3, &[9.0, 1.0, 2.0, 4.0]);
        let state = stats.state();
        assert_eq!(
            state,
            State::Window {
                size: NonZeroUsize::new(3).unwrap(),
                values: vec![1.0, 2.0, 4.0],
                all_time_min: 1.0,
                all_time_max: 9.0,
            }
        );
        let mut rebuilt = RunningStats::from_state(state).unwrap();
        assert_eq!(rebuilt, stats);
        rebuilt.push(0.0).unwrap();
        assert_eq!(rebuilt.values(), Some(vec![2.0, 4.0, 0.0]));
        assert_eq!((rebuilt.min(), rebuilt.max()), (0.0, 4.0));
        let empty = window(3, &[]);
        assert_eq!(RunningStats::from_state(empty.state()).unwrap(), empty);
    }

    #[test]
    fn a_window_state_with_impossible_numbers_is_refused() {
        let size = NonZeroUsize::new(2).unwrap();
        let state = |values: Vec<f64>, min: f64, max: f64| State::Window {
            size,
            values,
            all_time_min: min,
            all_time_max: max,
        };
        let cases = [
            (
                state(vec![1.0, 2.0, 3.0], 0.0, 5.0),
                "a window of 2 cannot hold 3 values",
            ),
            (
                state(vec![1.0, f64::NAN], 0.0, 5.0),
                "every value must be finite, but value 1 is NaN",
            ),
            (
                state(vec![1.0], f64::NEG_INFINITY, 5.0),
                "all_time_min must be finite, but is -inf",
            ),
            (
                state(vec![1.0, 6.0], 0.0, 5.0),
                "every value must lie between all_time_min and all_time_max, but the values \
                 run from 1.0 to 6.0, outside 0.0 to 5.0",
            ),
        ];
        for (state, expected) in cases {
            assert_eq!(
                RunningStats::from_state(state).unwrap_err().to_string(),
                expected
            );
        }
    }

    fn halflife(halflife: f64, values: &[f64]) -> RunningStats {
        let mut stats = RunningStats::new(Mode::HalfLife(halflife));
        stats.push_slice(values).unwrap();
        stats
    }

    #[test]
    fn a_half_life_matches_pandas() {
        // pandas.Series(values).ewm(halflife=2).mean() and .var() at each step.
        let values = [1.0, 5.0, 2.0, 8.0, 3.0];
        let means = [
            1.0,
            3.343_145_750_507_620_3,
            2.734_590_803_390_136,
            4.790_861_000_676_826,
            4.153_693_612_510_23,
        ];
        let variances = [
            f64::NAN,
            8.000_000_000_000_002,
            4.011_384_254_745_29,
            11.435_410_234_292_67,
            7.943_575_940_711_148,
        ];
        let mut stats = RunningStats::new(Mode::HalfLife(2.0));
        for ((&value, &mean), &variance) in values.iter().zip(&means).zip(&variances) {
            stats.push(value).unwrap();
            assert!(
                (stats.mean() - mean).abs() <= 1e-14 * mean,
                "{}",
                stats.mean()
            );
            if variance.is_nan() {
                assert!(stats.variance().is_nan());
            } else {
                assert!((stats.variance() - variance).abs() <= 1e-13 * variance);
            }
        }
        assert_eq!(stats.count(), 5);
        assert_eq!((stats.min(), stats.max()), (1.0, 8.0));
    }

    #[test]
    fn a_half_life_halves_a_values_weight() {
        // After one push of 0, a value of 1 weighs half its first weight
        // with a half-life of 1: the mean is 1 * 0.5 / 1.5.
        let stats = halflife(1.0, &[1.0, 0.0]);
        assert!(close(stats.mean(), 0.5 / 1.5));
        assert!(close(stats.sum(), 0.5));
    }

    #[test]
    fn a_half_life_starts_unbiased_and_flags_departures_from_a_constant() {
        let stats = halflife(10.0, &[50.0]);
        assert_eq!(stats.mean(), 50.0);
        let constant = halflife(3.0, &[7.0; 6]);
        assert_eq!(constant.variance(), 0.0);
        assert_eq!(constant.zscore(7.0), 0.0);
        assert_eq!(constant.zscore(8.0), f64::INFINITY);
    }

    #[test]
    fn a_half_life_has_no_shape_window_or_merge() {
        let mut stats = halflife(5.0, &[1.0, 2.0, 4.0]);
        assert_eq!(stats.skewness(), None);
        assert_eq!(stats.kurtosis(), None);
        assert_eq!(stats.slope(), None);
        assert_eq!(stats.values(), None);
        assert_eq!(stats.quantile(0.5), Err(QuantileError::NoValues));
        assert_eq!(stats.merge(&whole(&[1.0])), Err(Mode::HalfLife(5.0)));
        assert_eq!(whole(&[1.0]).merge(&stats), Err(Mode::HalfLife(5.0)));
    }

    #[test]
    fn a_half_life_state_rebuilds_it_exactly() {
        let stats = halflife(2.5, &[0.3, 1.7, 0.2, 9.0]);
        let mut rebuilt = RunningStats::from_state(stats.state()).unwrap();
        assert_eq!(rebuilt, stats);
        let mut original = stats.clone();
        rebuilt.push(4.0).unwrap();
        original.push(4.0).unwrap();
        assert_eq!(rebuilt.variance().to_bits(), original.variance().to_bits());
        let empty = halflife(2.5, &[]);
        assert_eq!(RunningStats::from_state(empty.state()).unwrap(), empty);
        assert_ne!(empty, halflife(3.0, &[]));
    }

    #[test]
    fn a_half_life_state_with_impossible_numbers_is_refused() {
        let state = |halflife: f64, weight: f64, weight_sq: f64| State::HalfLife {
            halflife,
            count: 2,
            weight,
            weight_sq,
            mean: 1.5,
            m2: 0.5,
            min: 1.0,
            max: 2.0,
        };
        assert!(RunningStats::from_state(state(2.0, 1.7, 1.5)).is_ok());
        let cases = [
            (
                state(0.0, 1.7, 1.5),
                "halflife must be positive and finite, but is 0.0",
            ),
            (
                state(f64::INFINITY, 1.7, 1.5),
                "halflife must be positive and finite, but is inf",
            ),
            (
                state(2.0, 0.5, 0.5),
                "weight and weight_sq must be at least 1, with weight_sq no more than weight, \
                 but weight is 0.5 and weight_sq is 0.5",
            ),
            (
                state(2.0, 1.5, 1.7),
                "weight and weight_sq must be at least 1, with weight_sq no more than weight, \
                 but weight is 1.5 and weight_sq is 1.7",
            ),
            (
                state(2.0, f64::NAN, 1.5),
                "weight must be finite, but is NaN",
            ),
        ];
        for (state, expected) in cases {
            assert_eq!(
                RunningStats::from_state(state).unwrap_err().to_string(),
                expected
            );
        }
    }

    #[test]
    fn a_mean_that_rounding_pushes_outside_the_values_is_put_back() {
        // 0.1 + 0.1 + 0.1 is 0.30000000000000004, a third of which is above 0.1.
        for stats in [
            whole(&[0.1, 0.1, 0.1]),
            window(3, &[0.1, 0.1, 0.1]),
            window(2, &[5.0, 0.1, 0.1]),
        ] {
            assert_eq!(stats.mean(), 0.1);
            assert_eq!(RunningStats::from_state(stats.state()).unwrap(), stats);
        }
        let mut merged = whole(&[0.1, 0.1, 0.1]);
        merged.merge(&whole(&[0.1, 0.1])).unwrap();
        assert_eq!(merged.mean(), 0.1);
        assert_eq!(RunningStats::from_state(merged.state()).unwrap(), merged);
    }

    #[test]
    fn a_tiny_half_life_rebuilds_from_its_state() {
        // Each value outweighs the last by 2^100, so the weights round to 1
        // and the decayed squares can round below zero.
        let values: Vec<f64> = (0..50).map(|i| f64::from(i * 37 % 11) / 7.0).collect();
        let mut stats = RunningStats::new(Mode::HalfLife(0.01));
        for &value in &values {
            stats.push(value).unwrap();
            assert_eq!(RunningStats::from_state(stats.state()).unwrap(), stats);
            assert!(stats.min() <= stats.mean() && stats.mean() <= stats.max());
        }
    }

    #[test]
    fn a_window_recovers_once_values_too_large_to_square_leave() {
        let mut stats = window(100, &[1e160, -1e160]);
        assert_eq!(stats.variance(), f64::INFINITY);
        let quiet: Vec<f64> = (0..150).map(|i| f64::from(i % 3)).collect();
        for &value in &quiet {
            stats.push(value).unwrap();
        }
        let exact = window(100, &quiet[50..]);
        assert!((stats.mean() - exact.mean()).abs() < 1e-12);
        assert!((stats.variance() - exact.variance()).abs() < 1e-12);
    }

    #[test]
    fn values_far_from_zero_keep_their_spread() {
        // Timestamps in seconds with millisecond jitter. A mean that moves
        // by whole values rounds in proportion to their size, 1.7e9, far
        // above their spread, unless they are taken relative to a value
        // near them. Subtracting the base is exact, so a summary of the
        // differences is the reference.
        let base = 1.7e9;
        let values: Vec<f64> = (0..1999)
            .map(|i| base + f64::from(i * 7919 % 1000) * 1e-6)
            .collect();
        let differences: Vec<f64> = values.iter().map(|value| value - base).collect();
        let agree = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs();
        for mode in [
            Mode::Whole,
            Mode::Window(NonZeroUsize::new(1000).unwrap()),
            Mode::HalfLife(50.0),
        ] {
            let (mut stats, mut reference) = (RunningStats::new(mode), RunningStats::new(mode));
            for (&value, &difference) in values.iter().zip(&differences) {
                stats.push(value).unwrap();
                reference.push(difference).unwrap();
            }
            assert!(
                agree(stats.variance(), reference.variance()),
                "{mode:?}: {} against {}",
                stats.variance(),
                reference.variance()
            );
            assert!((stats.mean() - base - reference.mean()).abs() < 1e-6);
            let mut batched = RunningStats::new(mode);
            batched.push_slice(&values).unwrap();
            assert!(
                agree(batched.variance(), reference.variance()),
                "{mode:?} batched"
            );
            let rebuilt = RunningStats::from_state(stats.state()).unwrap();
            assert!(
                agree(rebuilt.variance(), reference.variance()),
                "{mode:?} rebuilt"
            );
        }
    }

    #[test]
    fn a_quantile_error_says_what_is_wrong() {
        assert_eq!(
            QuantileError::NoValues.to_string(),
            "only a window stores values to read a quantile from"
        );
        assert_eq!(
            QuantileError::OutOfRange.to_string(),
            "a quantile's fraction must run from 0 to 1"
        );
    }

    #[test]
    fn clearing_keeps_the_mode() {
        let mut stats = whole(&[1.0, 2.0]);
        stats.clear();
        assert_eq!(stats, RunningStats::whole());
        assert_eq!(stats.mode(), Mode::Whole);
    }
}
