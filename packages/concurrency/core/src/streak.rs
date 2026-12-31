//! When a task that never has to wait lets the others have a turn.

use std::time::{Duration, Instant};

/// How long the tasks of an event loop can go on finding what they want, before
/// one of them gives way.
pub const TURN: Duration = Duration::from_millis(10);

/// The most calls between two looks at the clock. A look can take a quarter of
/// the time of a quick call. But quick calls can be followed by slow work, such
/// as a burst of sends by the handling of each value.
const MOST: u32 = 8;

/// The calls that an event loop's tasks have made since one last had to wait.
#[derive(Clone, Copy, Debug, Default)]
pub struct Streak {
    /// When it began, with its first call, and when it last looked at the clock.
    times: Option<(Instant, Instant)>,
    /// How many calls it makes between two looks.
    step: u32,
    /// How many it has made since the last.
    calls: u32,
}

impl Streak {
    /// A streak with no calls yet.
    pub const fn new() -> Self {
        Self {
            times: None,
            step: 1,
            calls: 0,
        }
    }

    /// Counts a call. Returns whether it should give way, which is once `TURN`
    /// has passed. A new streak then begins.
    ///
    /// It looks at the clock as often as the calls so far were slow, so that at
    /// a steady pace it is late by one call at most. If they become slow all at
    /// once, it is late by up to 8.
    #[inline]
    pub fn go_on(&mut self, clock: impl FnOnce() -> Instant) -> bool {
        self.calls += 1;
        self.calls >= self.step && self.look(clock())
    }

    fn look(&mut self, now: Instant) -> bool {
        let Some((began, last)) = self.times else {
            self.times = Some((now, now));
            self.calls = 0;
            return false;
        };
        let left = TURN.saturating_sub(now.saturating_duration_since(began));
        if left.is_zero() {
            *self = Self::new();
            return true;
        }
        let each = now.saturating_duration_since(last).as_nanos() / u128::from(self.step);
        let fit = left.as_nanos() / each.max(1);
        let most = MOST.min(self.step * 2);
        self.step = u32::try_from(fit).unwrap_or(most).clamp(1, most);
        self.times = Some((began, now));
        self.calls = 0;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Makes calls until one gives way, each after some work. Returns how long
    /// that took, how many calls it was and how often they looked at the clock.
    fn run(work: impl Fn(u32) -> Duration) -> (Duration, u32, u32) {
        let mut streak = Streak::new();
        let start = Instant::now();
        let (mut passed, mut calls, mut looks) = (Duration::ZERO, 0, 0);
        loop {
            calls += 1;
            let gives_way = streak.go_on(|| {
                looks += 1;
                start + passed
            });
            if gives_way {
                return (passed, calls, looks);
            }
            passed += work(calls);
        }
    }

    #[test]
    fn it_gives_way_on_time_however_long_each_call_takes() {
        for micros in [1, 7, 50, 300, 999, 1_000, 3_000, 9_999, 10_000, 70_000] {
            let each = Duration::from_micros(micros);
            let (passed, _, _) = run(|_| each);
            assert!(passed >= TURN, "{each:?} each: only {passed:?}");
            assert!(passed < TURN + each, "{each:?} each: {passed:?}");
        }
    }

    #[test]
    fn quick_calls_seldom_look_at_the_clock() {
        let (_, calls, looks) = run(|_| Duration::from_nanos(200));
        assert_eq!(calls, 50_001);
        assert!(looks < calls / 8 + 20, "{looks} looks for {calls} calls");
    }

    #[test]
    fn calls_that_become_slow_all_at_once_are_late_once() {
        let slow = Duration::from_millis(5);
        let (passed, _, _) = run(|call| {
            if call < 1_000 {
                Duration::from_nanos(200)
            } else {
                slow
            }
        });
        assert!(passed < TURN + slow * 8, "{passed:?}");
    }

    #[test]
    fn a_new_streak_begins_once_it_has_given_way() {
        let start = Instant::now();
        let mut streak = Streak::new();
        assert!(!streak.go_on(|| start));
        assert!(streak.go_on(|| start + TURN));
        assert!(!streak.go_on(|| start + TURN * 5));
    }
}
