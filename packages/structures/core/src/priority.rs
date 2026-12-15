//! Priorities: numbers, and tuples of numbers, in one exact order.
//!
//! Integers and floats compare by value, as they do in Python. Converting
//! both to `f64` would be faster to write but wrong: `2^53 + 1` and `2^53`
//! become the same float, and a queue ordered that way pops them in the
//! wrong order.

use std::cmp::Ordering;
use std::error::Error;
use std::fmt;

/// The error for a float that is NaN, which has no place in an order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NanError;

impl fmt::Display for NanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("NaN cannot be a priority, because it is neither less than, equal to nor greater than any number")
    }
}

impl Error for NanError {}

/// A float that is not NaN.
///
/// ```
/// use aloy_structures_core::priority::NotNan;
///
/// assert_eq!(NotNan::new(2.5).map(NotNan::get), Ok(2.5));
/// assert!(NotNan::new(f64::NAN).is_err());
/// ```
#[derive(Clone, Copy, Debug)]
pub struct NotNan(f64);

impl NotNan {
    /// Wraps a float, or fails if it is NaN. Infinities are allowed.
    pub fn new(value: f64) -> Result<Self, NanError> {
        if value.is_nan() {
            Err(NanError)
        } else {
            Ok(Self(value))
        }
    }

    /// Returns the float.
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// An integer or a float, compared exactly with any other.
///
/// `1` equals `1.0`, and `2^53 + 1` is greater than `2.0^53`. A number keeps
/// the kind it was made from, so a caller can hand back what it was given.
///
/// ```
/// use aloy_structures_core::priority::Number;
///
/// let big = Number::from((1_i64 << 53) + 1);
/// let float = Number::try_from(9_007_199_254_740_992.0).unwrap();
/// assert!(big > float);
/// assert_eq!(Number::from(1), Number::try_from(1.0).unwrap());
/// ```
#[derive(Clone, Copy, Debug)]
pub enum Number {
    /// A 64-bit signed integer.
    Int(i64),
    /// A float that is not NaN.
    Float(NotNan),
}

impl From<i64> for Number {
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl TryFrom<f64> for Number {
    type Error = NanError;

    fn try_from(value: f64) -> Result<Self, NanError> {
        NotNan::new(value).map(Self::Float)
    }
}

/// Compares an integer with a float that is not NaN, exactly.
fn compare_int_float(int: i64, float: f64) -> Ordering {
    // 2^63 is the first float above every i64, and -2^63 is i64::MIN.
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    if float >= LIMIT {
        return Ordering::Less;
    }
    if float < -LIMIT {
        return Ordering::Greater;
    }
    let whole = float.trunc();
    // Inside [-2^63, 2^63) a whole float converts to i64 without loss.
    match int.cmp(&(whole as i64)) {
        Ordering::Equal => whole.partial_cmp(&float).unwrap_or(Ordering::Equal),
        unequal => unequal,
    }
}

impl Ord for Number {
    fn cmp(&self, other: &Self) -> Ordering {
        match (*self, *other) {
            (Self::Int(a), Self::Int(b)) => a.cmp(&b),
            // Never None, because neither float is NaN.
            (Self::Float(a), Self::Float(b)) => a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal),
            (Self::Int(a), Self::Float(b)) => compare_int_float(a, b.0),
            (Self::Float(a), Self::Int(b)) => compare_int_float(b, a.0).reverse(),
        }
    }
}

impl PartialOrd for Number {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Number {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Number {}

/// Whether a priority is a number or a tuple of numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A single number.
    Number,
    /// A tuple of numbers.
    Tuple,
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Number => "a number",
            Self::Tuple => "a tuple",
        })
    }
}

/// A priority: a number, or a tuple of numbers.
///
/// Tuples compare element by element, as Python's do, so `(1, 2)` comes
/// before `(1, 3)`, and `(1,)` before `(1, 0)`. A queue never compares a
/// number with a tuple; the order puts every number first only so that the
/// order is total.
///
/// ```
/// use aloy_structures_core::priority::{Number, Priority};
///
/// let short = Priority::Tuple(vec![Number::from(1)].into());
/// let long = Priority::Tuple(vec![Number::from(1), Number::from(0)].into());
/// assert!(short < long);
/// ```
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    /// A single number.
    Number(Number),
    /// A tuple of numbers, of any length.
    Tuple(Box<[Number]>),
}

impl Priority {
    /// Whether this is a number or a tuple.
    pub const fn kind(&self) -> Kind {
        match self {
            Self::Number(_) => Kind::Number,
            Self::Tuple(_) => Kind::Tuple,
        }
    }
}

impl From<Number> for Priority {
    fn from(value: Number) -> Self {
        Self::Number(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int(value: i64) -> Number {
        Number::from(value)
    }

    fn float(value: f64) -> Number {
        Number::try_from(value).unwrap()
    }

    #[test]
    fn nan_is_refused() {
        assert_eq!(Number::try_from(f64::NAN).unwrap_err(), NanError);
    }

    #[test]
    fn ints_and_floats_compare_by_value() {
        let two_53 = 1_i64 << 53;
        let cases = [
            (int(1), float(1.0), Ordering::Equal),
            (int(0), float(-0.0), Ordering::Equal),
            (int(1), float(1.5), Ordering::Less),
            (int(-1), float(-1.5), Ordering::Greater),
            (int(-2), float(-1.5), Ordering::Less),
            (int(two_53 + 1), float(two_53 as f64), Ordering::Greater),
            (int(two_53 - 1), float(two_53 as f64), Ordering::Less),
            (
                int(i64::MAX),
                float(9_223_372_036_854_775_808.0),
                Ordering::Less,
            ),
            (
                int(i64::MIN),
                float(-9_223_372_036_854_775_808.0),
                Ordering::Equal,
            ),
            (
                int(i64::MIN),
                float(-9_223_372_036_854_777_856.0),
                Ordering::Greater,
            ),
            (int(i64::MAX), float(f64::INFINITY), Ordering::Less),
            (int(i64::MIN), float(f64::NEG_INFINITY), Ordering::Greater),
        ];
        for (a, b, expected) in cases {
            assert_eq!(a.cmp(&b), expected, "{a:?} against {b:?}");
            assert_eq!(b.cmp(&a), expected.reverse(), "{b:?} against {a:?}");
        }
    }

    #[test]
    fn small_ints_agree_with_float_comparison() {
        // Below 2^53 every int is exactly a float, so f64 comparison is right.
        let ints = [
            -9_007_199_254_740_991,
            -3,
            -1,
            0,
            1,
            2,
            7,
            9_007_199_254_740_991,
        ];
        let floats = [
            -1e300, -2.5, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 2.0, 7.25, 1e300,
        ];
        for a in ints {
            for b in floats {
                let expected = (a as f64).partial_cmp(&b).unwrap();
                assert_eq!(int(a).cmp(&float(b)), expected, "{a} against {b}");
            }
        }
    }

    #[test]
    fn tuples_compare_element_by_element() {
        let tuple = |values: &[i64]| Priority::Tuple(values.iter().map(|&v| int(v)).collect());
        assert!(tuple(&[1, 2]) < tuple(&[1, 3]));
        assert!(tuple(&[1]) < tuple(&[1, 0]));
        assert!(tuple(&[]) < tuple(&[0]));
        assert!(tuple(&[2]) > tuple(&[1, 9]));
        let mixed = Priority::Tuple(vec![float(1.0), int(2)].into());
        assert_eq!(mixed, tuple(&[1, 2]));
    }
}
