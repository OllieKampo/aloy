//! Data structures, algorithms and channels from aloy, in pure Rust.
//!
//! Aloy is a family of small Python packages with Rust cores. Every
//! algorithm and data structure lives in a core crate with no Python
//! dependency, and this crate re-exports each core as a module named after
//! its Python package, behind a feature of the same name.
//!
//! | Feature | Module | Holds |
//! | --- | --- | --- |
//! | `structures` (default) | [`structures`] | A priority queue whose items change priority, a disjoint set, an interval tree, a trie and running statistics |
//! | `concurrency` | [`concurrency`] | Channels, ticks and stop signals with a fair select over them all, and a lock for readers and writers |
//!
//! ```
//! use aloy::structures::{PriorityQueue, RunningStats};
//! use aloy::structures::number::Number;
//! use aloy::structures::priority::Priority;
//!
//! let p = |value: i64| Priority::from(Number::from(value));
//! let mut jobs = PriorityQueue::default();
//! jobs.push(0, p(5)).unwrap();
//! jobs.push(1, p(9)).unwrap();
//! jobs.push(1, p(1)).unwrap(); // re-prioritise
//! assert_eq!(jobs.pop(), Some((1, p(1))));
//!
//! let mut latency = RunningStats::whole();
//! latency.push_slice(&[12.0, 9.0, 10.0, 35.0]).unwrap();
//! assert_eq!(latency.mean(), 16.5);
//! ```
//!
//! More areas join as their cores are released: geometry, graphs and polling.
//! A minor release of a core is a minor release here. The Python packages,
//! their design and the source are at <https://github.com/OllieKampo/aloy>.

#![forbid(unsafe_code)]

#[cfg(feature = "concurrency")]
#[doc(inline)]
pub use aloy_concurrency_core as concurrency;
#[cfg(feature = "structures")]
#[doc(inline)]
pub use aloy_structures_core as structures;

/// Runs the README's examples as doc tests, so they stay true.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
