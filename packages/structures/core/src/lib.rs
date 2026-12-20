//! Core of `aloy-structures`: data structures and algorithms in pure Rust.
//!
//! Nothing here knows about Python. The binding crate one directory up
//! converts Python values to the plain types this crate works on.

#![forbid(unsafe_code)]

pub mod disjoint_set;
pub mod interval_tree;
pub mod number;
pub mod priority;
pub mod priority_queue;
pub mod running_stats;
pub mod trie;

/// The version of this crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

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
