//! Priorities: numbers, and tuples of numbers, in one exact order.
//!
//! Numbers compare exactly, as [`crate::number`] describes, and tuples
//! compare element by element.

use std::fmt;

use crate::number::Number;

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
/// use aloy_structures_core::number::Number;
/// use aloy_structures_core::priority::Priority;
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
