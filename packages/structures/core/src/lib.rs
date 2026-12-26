//! Five data structures in pure Rust, with no dependencies and no unsafe
//! code.
//!
//! | Type | Answers |
//! | --- | --- |
//! | [`PriorityQueue`] | What comes next, when a queued item can change priority or leave early |
//! | [`DisjointSet`] | Whether two items share a group, as groups merge |
//! | [`IntervalTree`] | What overlaps a range or covers a point, and where the gaps are |
//! | [`Trie`] | Which keys start with a prefix, and the longest key that starts a string |
//! | [`RunningStats`] | The mean, spread, shape, trend and quantiles of a stream, whole, over the last n values or s seconds, or by half-life |
//!
//! ```
//! use aloy_structures_core::interval_tree::Span;
//! use aloy_structures_core::{DisjointSet, IntervalTree, RunningStats, Trie};
//!
//! let mut network = DisjointSet::new();
//! network.extend(5);
//! network.merge(0, 1);
//! network.merge(1, 2);
//! assert!(network.connected(0, 2));
//! assert_eq!(network.group_count(), 3);
//!
//! let span = |start, end| Span::new(start, end).unwrap();
//! let mut bookings = IntervalTree::new();
//! bookings.insert(span(540, 630), "planning");
//! bookings.insert(span(780, 840), "review");
//! assert_eq!(bookings.gaps(span(630, 900)), [span(630, 780), span(840, 900)]);
//!
//! let mut codes = Trie::new();
//! codes.insert("+44", "UK");
//! codes.insert("+441481", "Guernsey");
//! assert_eq!(codes.longest_prefix("+441481720000"), Some((7, &"Guernsey")));
//!
//! let mut latency = RunningStats::whole();
//! latency.push_slice(&[12.0, 9.0, 10.0, 35.0]).unwrap();
//! assert_eq!((latency.mean(), latency.max()), (16.5, 35.0));
//! ```
//!
//! This crate is the core of the [`aloy-structures`] Python package, whose
//! binding converts Python values to the plain types used here: dense
//! integer ids, numbers and byte strings. So a queue holds `usize` ids with
//! [`Priority`](priority::Priority) values that are numbers or tuples of
//! numbers, and a disjoint set's items are the ids `0` to `len() - 1`. The
//! [design notes] give each type's reasons and rivals, and the benchmarks
//! against them.
//!
//! The crate is versioned on its own, apart from the Python package. While
//! it is 0.x, a release that can break a caller is a minor bump.
//!
//! [`aloy-structures`]: https://github.com/OllieKampo/aloy/tree/main/packages/structures
//! [design notes]: https://github.com/OllieKampo/aloy/blob/main/docs/structures.md

#![forbid(unsafe_code)]

pub mod disjoint_set;
pub mod interval_tree;
pub mod number;
pub mod priority;
pub mod priority_queue;
pub mod running_stats;
pub mod trie;

pub use disjoint_set::DisjointSet;
pub use interval_tree::IntervalTree;
pub use priority_queue::PriorityQueue;
pub use running_stats::RunningStats;
pub use trie::Trie;

/// The version of this crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Runs the README's examples as doc tests, so they stay true.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_has_three_numeric_parts() {
        let parts: Vec<&str> = VERSION.split('.').collect();
        assert_eq!(parts.len(), 3);
        assert!(parts.iter().all(|part| part.parse::<u32>().is_ok()));
    }
}
