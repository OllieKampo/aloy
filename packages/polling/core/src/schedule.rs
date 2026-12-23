//! When each source is next polled.
//!
//! A [`Schedule`] has no clock and no threads. The caller passes the time in
//! as a [`Duration`] since any fixed moment, so a test can step it by hand.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

/// Names a source in one [`Schedule`]. No number is used twice, so a source
/// that has been removed is never mistaken for a newer one.
pub type SourceId = u64;

/// A poll that has fallen due.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Poll {
    /// The source to fetch.
    pub source: SourceId,
    /// When the poll fell due, which is never later than now.
    pub due: Duration,
}

#[derive(Debug)]
struct Source {
    interval: Duration,
    /// When the next poll is due or, while a fetch runs, the time its polls
    /// are counted from.
    due: Duration,
    fetching: bool,
}

/// Polls many sources, each at its own fixed rate.
///
/// A source's polls are due one interval apart, however long each fetch
/// takes. Polls that fall due while its fetch runs are skipped, so a source
/// has one fetch at a time. A call takes `O(log n)` for `n` sources, unless
/// it says otherwise.
///
/// ```
/// use std::time::Duration;
/// use aloy_polling_core::schedule::{Poll, Schedule};
///
/// let second = Duration::from_secs(1);
/// let mut schedule = Schedule::new();
/// let source = schedule.add(second, Duration::ZERO);
/// let poll = Poll { source, due: Duration::ZERO };
/// assert_eq!(schedule.take_due(Duration::ZERO), Some(poll));
///
/// // The fetch took 2.5 s, so the polls due at 1 s and 2 s are skipped.
/// schedule.finish(source, second * 5 / 2);
/// assert_eq!(schedule.next_due(), Some(second * 3));
/// ```
#[derive(Debug, Default)]
pub struct Schedule {
    sources: BTreeMap<SourceId, Source>,
    /// Every source that is not being fetched, earliest poll first.
    waiting: BTreeSet<(Duration, SourceId)>,
    added: SourceId,
}

impl Schedule {
    /// Makes a schedule with no sources.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a source whose first poll is due at `first`, then one every
    /// `interval`.
    ///
    /// # Panics
    ///
    /// If `interval` is zero.
    pub fn add(&mut self, interval: Duration, first: Duration) -> SourceId {
        assert!(!interval.is_zero(), "a source's interval must not be zero");
        let id = self.added;
        self.added += 1;
        let source = Source {
            interval,
            due: first,
            fetching: false,
        };
        self.sources.insert(id, source);
        self.waiting.insert((first, id));
        id
    }

    /// Removes a source, and says whether it was there. A fetch of it that
    /// is still running may be finished or not.
    pub fn remove(&mut self, id: SourceId) -> bool {
        let Some(source) = self.sources.remove(&id) else {
            return false;
        };
        self.waiting.remove(&(source.due, id));
        true
    }

    /// When the next poll is due, or `None` if every source is being
    /// fetched.
    pub fn next_due(&self) -> Option<Duration> {
        self.nth_due(0)
    }

    /// When the poll that comes after the next `n` is due. Takes `O(n)`.
    pub fn nth_due(&self, n: usize) -> Option<Duration> {
        self.waiting.iter().nth(n).map(|&(due, _)| due)
    }

    /// Takes the earliest poll that is due by `now`. Its fetch is then
    /// running, until [`finish`](Self::finish).
    pub fn take_due(&mut self, now: Duration) -> Option<Poll> {
        let &(due, id) = self.waiting.first().filter(|&&(due, _)| due <= now)?;
        self.waiting.pop_first();
        if let Some(source) = self.sources.get_mut(&id) {
            source.fetching = true;
        }
        Some(Poll { source: id, due })
    }

    /// Starts a fetch on demand, and says whether the caller should run it.
    ///
    /// It counts as a poll: the next is due one interval from `now`. It is
    /// refused if the source is being fetched already or has been removed.
    pub fn start(&mut self, id: SourceId, now: Duration) -> bool {
        match self.sources.get_mut(&id) {
            Some(source) if !source.fetching => {
                self.waiting.remove(&(source.due, id));
                source.fetching = true;
                source.due = now;
                true
            }
            _ => false,
        }
    }

    /// Ends a source's fetch. Its next poll is the first that falls due at
    /// `now` or later. Does nothing if no fetch of it is running.
    pub fn finish(&mut self, id: SourceId, now: Duration) {
        if let Some(source) = self.sources.get_mut(&id)
            && source.fetching
        {
            source.fetching = false;
            source.due = following(source.due, source.interval, now);
            self.waiting.insert((source.due, id));
        }
    }
}

/// The first moment at `now` or later that is a whole number of intervals,
/// at least one, after `due`.
fn following(due: Duration, interval: Duration, now: Duration) -> Duration {
    let next = due.saturating_add(interval);
    let past = now.saturating_sub(next).as_nanos() % interval.as_nanos();
    if now <= next {
        next
    } else if past == 0 {
        now
    } else {
        now.saturating_add(interval.saturating_sub(nanos(past)))
    }
}

/// A duration from nanoseconds that came from one, so the seconds fit.
fn nanos(total: u128) -> Duration {
    const SECOND: u128 = 1_000_000_000;
    let seconds = u64::try_from(total / SECOND).unwrap_or(u64::MAX);
    let rest = u32::try_from(total % SECOND).unwrap_or(0);
    Duration::new(seconds, rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    #[test]
    fn a_far_away_poll_does_not_overflow() {
        let mut schedule = Schedule::new();
        let source = schedule.add(Duration::MAX, MS);
        assert!(schedule.take_due(MS).is_some());
        schedule.finish(source, MS * 2);
        assert_eq!(schedule.next_due(), Some(Duration::MAX));
    }

    #[test]
    fn a_rate_does_not_drift_over_a_million_polls() {
        let interval = Duration::from_nanos(33_333_333);
        let mut schedule = Schedule::new();
        let source = schedule.add(interval, MS);
        for count in 0..1_000_000 {
            let due = MS + interval * count;
            let now = due + MS * 3;
            assert_eq!(schedule.take_due(now), Some(Poll { source, due }));
            schedule.finish(source, now + MS);
        }
    }

    #[test]
    #[should_panic(expected = "interval must not be zero")]
    fn a_zero_interval_is_refused() {
        Schedule::new().add(Duration::ZERO, MS);
    }
}
