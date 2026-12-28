//! A timer that falls due at a fixed rate.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::channel::ReceiveError;
use crate::select::Turn;
use crate::wait::{self, Attempt, Line, Place, Rest, Sleeper, WaitError, Waiter, Wake};

/// The shortest time between two ticks. No receiver can keep up with less.
pub const SHORTEST: Duration = Duration::from_micros(1);

/// A timer that falls due at a fixed rate, and gives each tick to one receiver.
///
/// Ticks are numbered from 1. The first is due one interval after the start.
/// They are not saved up: a receiver gets the latest to fall due, and those
/// before it are gone.
///
/// Nothing runs behind it. Whoever looks at it compares it with the clock,
/// and whoever waits on it sleeps until the next tick is due.
pub struct Ticks {
    start: Instant,
    /// In seconds. As a `Duration` it would be rounded to whole nanoseconds,
    /// and a rate such as 30 a second would drift.
    interval: f64,
    /// The number of the last tick that was received, or 0.
    taken: AtomicU64,
    /// Written under the lock of `receivers`, and read without it.
    closed: AtomicBool,
    /// Those that wait. Only closing wakes them, since each knows the time.
    receivers: Mutex<Line>,
    chosen: Turn,
}

impl Ticks {
    /// Makes a timer that starts at the given time.
    ///
    /// # Panics
    ///
    /// If the interval, in seconds, is not a number of at least [`SHORTEST`].
    #[must_use]
    pub fn new(start: Instant, interval: f64) -> Self {
        assert!(
            interval >= SHORTEST.as_secs_f64(),
            "an interval of {interval} s is too short"
        );
        Self {
            start,
            interval,
            taken: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            receivers: Mutex::default(),
            chosen: Turn::default(),
        }
    }

    fn receivers(&self) -> MutexGuard<'_, Line> {
        self.receivers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn chosen(&self) -> &Turn {
        &self.chosen
    }

    /// The seconds between two ticks.
    pub fn interval(&self) -> f64 {
        self.interval
    }

    /// The seconds from the start to a tick. It is counted from the start
    /// each time, so no error adds up.
    #[expect(clippy::cast_precision_loss, reason = "exact for the first 2^53")]
    pub fn offset(&self, tick: u64) -> f64 {
        tick as f64 * self.interval
    }

    /// When a tick is due.
    pub fn due(&self, tick: u64) -> Instant {
        let offset = Duration::try_from_secs_f64(self.offset(tick)).unwrap_or(Duration::MAX);
        // Too far off for the system's clock is as good as never.
        let never = || self.start + Duration::from_secs(1 << 32);
        self.start.checked_add(offset).unwrap_or_else(never)
    }

    /// The latest tick to be due by now, or 0.
    fn latest(&self, now: Instant) -> u64 {
        let passed = now.saturating_duration_since(self.start).as_secs_f64();
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "it is not negative, and a fraction is cut off"
        )]
        let tick = (passed / self.interval) as u64;
        // The division can be out by one either way.
        if self.due(tick + 1) <= now {
            tick + 1
        } else if tick > 0 && self.due(tick) > now {
            tick - 1
        } else {
            tick
        }
    }

    /// When the next tick that nobody has received is due.
    pub fn next_due(&self) -> Instant {
        self.due(self.taken.load(Ordering::Acquire) + 1)
    }

    /// Whether a tick is due that nobody has received.
    pub fn is_due(&self, now: Instant) -> bool {
        !self.is_closed() && self.next_due() <= now
    }

    /// Whether it has been closed.
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Ends the timer. No more ticks can be received, not even one that is
    /// due, and every waiter is woken.
    pub fn close(&self) {
        let receivers = {
            let mut receivers = self.receivers();
            self.closed.store(true, Ordering::Release);
            receivers.all()
        };
        for receiver in receivers {
            receiver.wake();
        }
    }

    /// Takes the latest tick to be due by now, and returns its number.
    ///
    /// # Errors
    ///
    /// If no tick is due that nobody has received, or if it is closed.
    pub fn try_receive(&self, now: Instant) -> Result<u64, ReceiveError> {
        if self.is_closed() {
            return Err(ReceiveError::Closed);
        }
        let latest = self.latest(now);
        if self.taken.fetch_max(latest, Ordering::AcqRel) < latest {
            Ok(latest)
        } else {
            Err(ReceiveError::Empty)
        }
    }

    /// Puts a waiter in the line of those that are woken when it is closed.
    /// Nobody wakes them when a tick is due. Returns false if it is closed.
    pub fn join(&self, waiter: Waiter<'_>) -> bool {
        let mut receivers = self.receivers();
        let open = !self.is_closed();
        if open {
            receivers.join(waiter);
        }
        open
    }

    /// Takes a waiter out of the line.
    pub fn leave(&self, place: &mut Place) {
        self.receivers().leave(place);
    }

    /// Calls `visit` with what wakes each waiter, under the lock.
    pub fn for_each_waker(&self, mut visit: impl FnMut(&dyn Wake)) {
        self.receivers().for_each(&mut visit);
    }

    /// Takes every waiter out of the line without waking it. It is for tearing
    /// a timer down.
    pub fn forget_waiters(&self) -> Vec<Arc<dyn Wake>> {
        self.receivers().all()
    }

    /// As [`try_receive`](Self::try_receive), and if no tick is due, stands in
    /// line. The waiter must look again when it is woken, and also at the time
    /// that [`next_due`](Self::next_due) gives.
    ///
    /// # Errors
    ///
    /// As for [`try_receive`](Self::try_receive). Unless it is
    /// [`ReceiveError::Empty`], the waiter has left the line.
    pub fn receive_or_wait(&self, waiter: Option<Waiter<'_>>) -> Result<u64, ReceiveError> {
        let Some(Waiter { place, waker }) = waiter else {
            return self.try_receive(Instant::now());
        };
        // It joins first, so that closing it after the look wakes the waiter.
        self.join(Waiter { place, waker });
        let received = self.try_receive(Instant::now());
        if received != Err(ReceiveError::Empty) {
            self.leave(place);
        }
        received
    }

    /// Takes the latest tick to be due, waiting for one. `sleep` is called
    /// whenever the thread has to wait. It must call [`Rest::rest`], and
    /// returns an error to end the wait.
    ///
    /// # Errors
    ///
    /// If it is closed or `sleep` gave up.
    pub fn receive_with<E>(
        &self,
        sleep: impl FnMut(Rest<'_>) -> Result<(), E>,
    ) -> Result<u64, WaitError<E>> {
        let attempt = |waiter: Option<Waiter<'_>>| match self.receive_or_wait(waiter) {
            Ok(tick) => Attempt::Done(tick),
            Err(ReceiveError::Closed) => Attempt::Closed,
            Err(ReceiveError::Empty) => Attempt::Wait(Some(self.next_due())),
        };
        let ready = || self.is_closed() || self.is_due(Instant::now());
        let stand = || (Sleeper::exact(), Place::default());
        wait::wait(attempt, &ready, stand, sleep, |place| self.leave(place))
    }
}

impl fmt::Debug for Ticks {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Ticks")
            .field("interval", &self.interval)
            .field("taken", &self.taken)
            .field("closed", &self.closed)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;

    const LONG: Duration = Duration::from_secs(20);

    fn within(limit: Duration) -> impl FnMut(Rest<'_>) -> Result<(), &'static str> {
        let until = Some(Instant::now() + limit);
        move |rest| match rest.rest(until, || Ok(false))? {
            true => Ok(()),
            false => Err("too late"),
        }
    }

    #[test]
    fn each_tick_is_received_once_and_no_sooner_than_it_is_due() {
        let start = Instant::now();
        for interval in [1e-6, 1.0 / 3.0, 0.1, 0.7, 60.0, 1e9] {
            let ticks = Ticks::new(start, interval);
            let nano = Duration::from_nanos(1);
            assert_eq!(ticks.try_receive(start), Err(ReceiveError::Empty));
            let mut last = 0;
            for tick in [1, 2, 3, 7, 1000, 1_000_003] {
                let due = ticks.due(tick);
                // Just before, the tick to be had is the one before, if any.
                let before = ticks.try_receive(due - nano).ok();
                assert_eq!(before, (last + 1 < tick).then_some(tick - 1));
                assert_eq!(ticks.next_due(), due);
                assert!(!ticks.is_due(due - nano) && ticks.is_due(due));
                assert_eq!(ticks.try_receive(due), Ok(tick));
                assert_eq!(ticks.try_receive(due), Err(ReceiveError::Empty));
                last = tick;
            }
        }
    }

    #[test]
    fn a_late_receiver_gets_the_latest_tick_alone() {
        let start = Instant::now();
        let ticks = Ticks::new(start, 1.0);
        let at = |seconds| start + Duration::from_secs_f64(seconds);
        assert_eq!(ticks.try_receive(at(3.5)), Ok(3));
        assert_eq!(ticks.try_receive(at(3.9)), Err(ReceiveError::Empty));
        assert_eq!(ticks.try_receive(at(4.0)), Ok(4));
        // A thread that read the clock earlier takes nothing.
        assert_eq!(ticks.try_receive(at(2.0)), Err(ReceiveError::Empty));
        assert_eq!(ticks.next_due(), at(5.0));
    }

    #[test]
    fn a_rate_does_not_drift() {
        let start = Instant::now();
        let ticks = Ticks::new(start, 1.0 / 3.0);
        assert_eq!(ticks.due(3_000_000), start + Duration::from_secs(1_000_000));
    }

    #[test]
    fn threads_share_the_ticks_and_closing_ends_every_wait() {
        let ticks = Ticks::new(Instant::now(), 0.001);
        let received = thread::scope(|scope| {
            let receivers: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        let mut taken = Vec::new();
                        loop {
                            match ticks.receive_with(within(LONG)) {
                                Ok(tick) => taken.push(tick),
                                Err(error) => return (taken, error),
                            }
                        }
                    })
                })
                .collect();
            thread::sleep(Duration::from_millis(50));
            ticks.close();
            receivers
                .into_iter()
                .map(|receiver| receiver.join().unwrap())
                .collect::<Vec<_>>()
        });
        let mut all = Vec::new();
        for (taken, error) in received {
            assert!(taken.is_sorted());
            assert_eq!(error, WaitError::Closed);
            all.extend(taken);
        }
        let count = all.len();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), count);
        assert!(count > 0);
        assert_eq!(ticks.receivers().len(), 0);
    }

    #[test]
    fn a_wait_that_gives_up_has_taken_nothing() {
        let ticks = Ticks::new(Instant::now(), 3600.0);
        let soon = Duration::from_millis(1);
        assert_eq!(
            ticks.receive_with(within(soon)),
            Err(WaitError::GaveUp("too late"))
        );
        assert_eq!(ticks.receivers().len(), 0);
        assert_eq!(ticks.taken.load(Ordering::Relaxed), 0);
    }
}
