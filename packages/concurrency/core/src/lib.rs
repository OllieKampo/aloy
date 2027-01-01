//! Channels, ticks, stop signals and a fair wait on several of them at once,
//! with no unsafe code.
//!
//! | Type | Does |
//! | --- | --- |
//! | [`Channel`] | Passes each value to one receiver, and then has a full channel's sender wait or drops the oldest value |
//! | [`Ticks`] | Is ready at a steady rate, and never builds up a backlog |
//! | [`Token`] | Tells everybody to stop, once and for good, by hand or at a deadline |
//! | [`RwLock`] | Lets many read or one write, in turns, so that neither side starves the other |
//!
//! [`select_with`](select::select_with) waits on any number of channels, ticks
//! and tokens. A set token comes first, and then the source that has gone
//! longest without being chosen.
//!
//! ```
//! use std::num::NonZeroUsize;
//! use std::thread;
//!
//! use aloy_concurrency_core::select::{Received, Source, select_with};
//! use aloy_concurrency_core::wait::forever;
//! use aloy_concurrency_core::{Channel, Overflow, Token};
//!
//! let jobs = Channel::new(NonZeroUsize::new(100), Overflow::Wait);
//! let stop = Token::new(None);
//! let sum = thread::scope(|scope| {
//!     let worker = scope.spawn(|| {
//!         let sources = [Source::Channel(&jobs), Source::Token(&stop)];
//!         let mut sum = 0;
//!         // It ends once `stop` is set, or `jobs` is closed and empty.
//!         while let Ok((_, Received::Value(job))) = select_with(&sources, forever) {
//!             sum += job;
//!         }
//!         sum
//!     });
//!     for job in 1..=4 {
//!         jobs.send_with(job, forever).unwrap(); // waits while 100 are waiting
//!     }
//!     jobs.close();
//!     worker.join().unwrap()
//! });
//! assert_eq!(sum, 10);
//! ```
//!
//! # How a call waits
//!
//! - A call that starts with `try_` never waits.
//! - One that ends in `_with` waits on the current thread. It is given a
//!   function that does the waiting: [`forever`](wait::forever),
//!   [`within`](wait::within) a time, or one of your own that also ends the wait
//!   for another reason, such as a signal.
//! - One that ends in `_or_wait` puts a [`Waiter`](wait::Waiter) in line and
//!   returns. It can wake anything that implements [`Wake`](wait::Wake), such as
//!   a task of an event loop.
//!
//! Nothing is handed to a waiter. One that is woken takes what is there itself,
//! so a wait that is given up loses no value.
//!
//! This crate is the core of the [`aloy-concurrency`] Python package, whose
//! binding waits in all three ways. The [design notes] give the reasons. The
//! crate is versioned on its own, apart from the Python package. While it is
//! 0.x, a release that can break a caller is a minor bump.
//!
//! [`aloy-concurrency`]: https://github.com/OllieKampo/aloy/tree/main/packages/concurrency
//! [design notes]: https://github.com/OllieKampo/aloy/blob/main/docs/concurrency.md

#![forbid(unsafe_code)]

mod alarm;
pub mod channel;
pub mod rwlock;
pub mod select;
pub mod streak;
pub mod tick;
pub mod token;
pub mod wait;

pub use channel::{Channel, Overflow};
pub use rwlock::RwLock;
pub use tick::Ticks;
pub use token::Token;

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
