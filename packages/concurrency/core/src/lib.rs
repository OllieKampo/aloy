//! Core of `aloy-concurrency`: channels, ticks, stop signals and a wait on
//! several of them at once, in pure Rust.
//!
//! Nothing here knows about Python. The binding crate one directory up
//! converts Python values to the plain types this crate works on.

#![forbid(unsafe_code)]

mod alarm;
pub mod channel;
pub mod rwlock;
pub mod select;
pub mod streak;
pub mod tick;
pub mod token;
pub mod wait;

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
