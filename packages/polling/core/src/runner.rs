//! Runs a [`Schedule`] in real time, on threads or for an event loop.

use std::io;
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::alarm::{Alarm, lock};
use crate::schedule::{Poll, Schedule, SourceId};

/// How long to wait before calling an event loop again that was not reached.
const RETRY: Duration = Duration::from_millis(1);

/// The caller's clock, which counts from a moment of its own.
#[derive(Clone, Copy, Debug)]
pub struct Clock {
    read_at: Instant,
    time: Duration,
}

impl Clock {
    /// Makes a clock that reads `time` now.
    pub fn new(time: Duration) -> Self {
        Self {
            read_at: Instant::now(),
            time,
        }
    }

    fn now(self) -> Duration {
        self.time.saturating_add(self.read_at.elapsed())
    }
}

#[derive(Default)]
struct State {
    schedule: Schedule,
    /// Threads on their way to take a poll that is due.
    coming: usize,
    /// A thread is waiting for the next poll to fall due.
    watched: bool,
    /// The event loop has been called, and has not yet taken its polls.
    called: bool,
    stopped: bool,
}

impl State {
    /// When the next poll is due that no thread is on its way to take.
    fn next_due(&self) -> Option<Duration> {
        self.schedule.nth_due(self.coming)
    }
}

/// Runs a schedule on the caller's own threads.
///
/// Either any number of threads each [`wait`](Self::wait) for a poll, then
/// [`take`](Self::take) and fetch it themselves, or one calls
/// [`watch`](Self::watch) and tells an event loop when to
/// [`take_due`](Self::take_due).
pub struct Runner {
    state: Mutex<State>,
    /// Wakes the thread that waits for the next poll to fall due.
    alarm: Alarm,
    /// Wakes a thread that has nothing to do, to take over that wait.
    idle: Condvar,
}

impl Runner {
    /// Makes a runner whose schedule has no sources.
    ///
    /// # Errors
    ///
    /// On macOS, if the process has no file descriptor to spare.
    pub fn new() -> io::Result<Self> {
        Ok(Self {
            state: Mutex::default(),
            alarm: Alarm::new()?,
            idle: Condvar::new(),
        })
    }

    /// Reads or changes the schedule. A poll that falls due sooner as a
    /// result is run on time.
    pub fn update<R>(&self, change: impl FnOnce(&mut Schedule) -> R) -> R {
        self.change(&mut lock(&self.state), change)
    }

    /// When the next poll is due, or `None` if there is none to wait for, as
    /// once the runner has stopped.
    pub fn next_due(&self) -> Option<Duration> {
        let state = lock(&self.state);
        state.schedule.next_due().filter(|_| !state.stopped)
    }

    fn change<R>(&self, state: &mut State, change: impl FnOnce(&mut Schedule) -> R) -> R {
        let before = state.next_due().unwrap_or(Duration::MAX);
        let result = change(&mut state.schedule);
        if state.next_due().is_some_and(|due| due < before) {
            if state.watched {
                self.alarm.ring();
            } else {
                self.idle.notify_one();
            }
        }
        result
    }

    /// Waits until a poll is due that no other thread is on its way to
    /// [`take`](Self::take). Returns false once the runner has stopped.
    ///
    /// The threads take turns to watch the clock, and the one that sees a
    /// poll fall due goes to take it, so no poll waits for a second thread to
    /// wake.
    pub fn wait(&self, clock: Clock) -> bool {
        let mut state = lock(&self.state);
        while !state.stopped {
            let now = clock.now();
            let next = state.next_due();
            if next.is_some_and(|due| due <= now) {
                state.coming += 1;
                // Each thread that wakes wakes two, while more are due. One
                // would do, but without the GIL 200 polls then start later.
                let watch = !state.watched;
                let more = state.next_due().is_some_and(|due| due <= now);
                // First, or they would wake only to wait for the lock.
                drop(state);
                if watch {
                    self.idle.notify_one();
                }
                if more {
                    self.idle.notify_one();
                }
                return true;
            }
            state = match next {
                Some(due) if !state.watched => {
                    state.watched = true;
                    let left = due.saturating_sub(now);
                    let mut state = self.alarm.wait(&self.state, state, left);
                    state.watched = false;
                    state
                }
                _ => self
                    .idle
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner),
            };
        }
        false
    }

    /// Takes the earliest poll that is due, if there is one. `came` says that
    /// this thread has just returned from [`wait`](Self::wait), and
    /// `finished` names the source whose fetch it has just ended.
    ///
    /// A thread is given a poll only when it asks for one, so a thread that
    /// is slow to get this far holds none up.
    pub fn take(&self, clock: Clock, came: bool, finished: Option<SourceId>) -> Option<Poll> {
        let now = clock.now();
        let mut state = lock(&self.state);
        if came {
            state.coming -= 1;
            // The poll it came for can be gone, and the watching thread has
            // then left the next one to this thread.
            let gone = state.next_due().is_none_or(|due| due > now);
            if gone && state.watched {
                self.alarm.ring();
            }
        }
        if let Some(source) = finished {
            self.change(&mut state, |schedule| schedule.finish(source, now));
        }
        if state.stopped {
            return None;
        }
        state.schedule.take_due(now)
    }

    /// Watches the clock on this thread until the runner stops. Each time a
    /// poll falls due it calls `wake`, then waits for the event loop to
    /// [`take_due`](Self::take_due). `wake` says whether it reached the loop,
    /// and is soon called again if not.
    pub fn watch(&self, clock: Clock, wake: impl Fn() -> bool) {
        let mut state = lock(&self.state);
        state.watched = true;
        while !state.stopped {
            let due = state.schedule.next_due().filter(|_| !state.called);
            let left = due.map_or(Duration::MAX, |due| due.saturating_sub(clock.now()));
            state = if left.is_zero() {
                state.called = true;
                drop(state);
                let woken = wake();
                let mut state = lock(&self.state);
                if !woken {
                    state.called = false;
                    state = self.alarm.wait(&self.state, state, RETRY);
                }
                state
            } else {
                self.alarm.wait(&self.state, state, left)
            };
        }
    }

    /// Takes every poll that is due by `now`, earliest first, and none once
    /// the runner has stopped. The caller finishes each one through
    /// [`update`](Self::update).
    pub fn take_due(&self, now: Duration) -> Vec<Poll> {
        let mut state = lock(&self.state);
        if state.stopped {
            return Vec::new();
        }
        if state.called {
            state.called = false;
            self.alarm.ring();
        }
        std::iter::from_fn(|| state.schedule.take_due(now)).collect()
    }

    /// Stops the runner for good. No poll is taken from then on, and each
    /// thread that waits for one is released.
    pub fn stop(&self) {
        lock(&self.state).stopped = true;
        self.alarm.ring();
        self.idle.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::thread;

    const MS: Duration = Duration::from_millis(1);
    const HOUR: Duration = Duration::from_secs(3600);

    /// Stops the runner even if a test fails, so that its threads end.
    struct Stop<'a>(&'a Runner);

    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.stop();
        }
    }

    /// Runs polls on this thread until the runner stops, as Python does.
    fn run(runner: &Runner, arrive: impl Fn(), fetch: impl Fn(Poll)) {
        let clock = Clock::new(Duration::ZERO);
        while runner.wait(clock) {
            arrive();
            let mut next = runner.take(clock, true, None);
            while let Some(poll) = next {
                fetch(poll);
                next = runner.take(clock, false, Some(poll.source));
            }
        }
    }

    /// Runs `body` beside `threads` threads that send each poll they run.
    fn beside(threads: usize, body: impl FnOnce(&Runner, &mpsc::Receiver<Poll>)) {
        let runner = Runner::new().expect("a runner");
        let (sent, polls) = mpsc::channel();
        thread::scope(|scope| {
            for _ in 0..threads {
                let (runner, sent) = (&runner, sent.clone());
                scope.spawn(move || {
                    run(runner, || {}, |poll| sent.send(poll).unwrap_or_default());
                });
            }
            let _stop = Stop(&runner);
            body(&runner, &polls);
        });
    }

    #[test]
    fn every_source_is_polled_at_its_rate() {
        beside(3, |runner, polls| {
            let every = [MS, MS * 2];
            let ids = every.map(|every| runner.update(|s| s.add(every, Duration::ZERO)));
            let polls: Vec<Poll> = polls.iter().take(20).collect();
            for (id, every) in ids.into_iter().zip(every) {
                let mine = polls.iter().filter(|poll| poll.source == id);
                let due: Vec<Duration> = mine.map(|poll| poll.due).collect();
                assert_eq!(due.first(), Some(&Duration::ZERO));
                for pair in due.windows(2) {
                    // A late poll can skip some, but never runs between two.
                    let gap = (pair[1] - pair[0]).as_nanos();
                    assert!(gap > 0 && gap % every.as_nanos() == 0, "{due:?}");
                }
            }
        });
    }

    #[test]
    fn a_sooner_poll_interrupts_the_wait_for_a_later_one() {
        beside(2, |runner, polls| {
            runner.update(|schedule| schedule.add(HOUR, HOUR));
            // Long enough, most often, for a thread to be waiting an hour.
            thread::sleep(MS * 20);
            let soon = runner.update(|schedule| schedule.add(HOUR, Duration::ZERO));
            assert_eq!(polls.recv().map(|poll| poll.source), Ok(soon));
        });
    }

    #[test]
    fn a_watcher_wakes_the_loop_once_until_it_takes_its_polls() {
        let runner = Runner::new().expect("a runner");
        let (sent, wakes) = mpsc::channel();
        thread::scope(|scope| {
            let _stop = Stop(&runner);
            scope.spawn(|| {
                runner.watch(Clock::new(Duration::ZERO), || sent.send(()).is_ok());
            });
            let [first, second, third] =
                [(); 3].map(|()| runner.update(|s| s.add(HOUR, Duration::ZERO)));
            assert_eq!(wakes.recv(), Ok(()));
            let polls = runner.take_due(Duration::ZERO);
            let taken: Vec<_> = polls.iter().map(|poll| poll.source).collect();
            assert_eq!(taken, [first, second, third]);

            // Long enough, most often, for a second wake to arrive.
            thread::sleep(MS * 5);
            assert!(wakes.try_recv().is_err());
            runner.update(|schedule| schedule.add(HOUR, Duration::ZERO));
            assert_eq!(wakes.recv(), Ok(()));
        });
    }

    #[test]
    fn a_watcher_calls_again_when_it_does_not_reach_the_loop() {
        let runner = Runner::new().expect("a runner");
        let (sent, calls) = mpsc::channel();
        let reached = AtomicBool::new(false);
        thread::scope(|scope| {
            let _stop = Stop(&runner);
            scope.spawn(|| {
                runner.watch(Clock::new(Duration::ZERO), || {
                    sent.send(()).is_ok() && reached.load(Ordering::Relaxed)
                });
            });
            runner.update(|schedule| schedule.add(HOUR, Duration::ZERO));
            for _ in 0..3 {
                assert_eq!(calls.recv(), Ok(()));
            }
            reached.store(true, Ordering::Relaxed);
        });
    }

    #[test]
    fn a_stopped_runner_has_no_polls_left() {
        let runner = Runner::new().expect("a runner");
        runner.update(|schedule| schedule.add(HOUR, Duration::ZERO));
        assert_eq!(runner.next_due(), Some(Duration::ZERO));
        runner.stop();
        assert_eq!(runner.next_due(), None);
        assert!(runner.take_due(HOUR).is_empty());
    }

    #[test]
    fn a_thread_that_leaves_for_a_poll_hands_on_the_watch() {
        let runner = Runner::new().expect("a runner");
        let [slow, next] =
            [MS * 40, MS * 60].map(|first| runner.update(|schedule| schedule.add(HOUR, first)));
        let (sent, polls) = mpsc::channel();
        let gate = Mutex::new(());
        thread::scope(|scope| {
            let _stop = Stop(&runner);
            let shut = lock(&gate);
            for _ in 0..2 {
                scope.spawn(|| {
                    let fetch = |poll: Poll| {
                        if poll.source == slow {
                            drop(lock(&gate));
                        }
                        sent.send(poll).unwrap_or_default();
                    };
                    run(&runner, || {}, fetch);
                });
            }
            // One thread waits for the slow poll, and is then held at the
            // gate. The other had nothing to do, and must watch in its place.
            let poll = polls.recv_timeout(Duration::from_secs(10));
            assert_eq!(poll.map(|poll| poll.source), Ok(next));
            drop(shut);
        });
    }

    #[test]
    fn a_thread_that_finds_no_poll_hands_on_the_next() {
        let runner = Runner::new().expect("a runner");
        let ids = [Duration::ZERO, MS * 60, HOUR]
            .map(|first| runner.update(|schedule| schedule.add(HOUR, first)));
        let (sent, polls) = mpsc::channel();
        let (came, arrivals) = mpsc::channel();
        let gate = Mutex::new(());
        thread::scope(|scope| {
            let _stop = Stop(&runner);
            let shut = lock(&gate);
            for _ in 0..2 {
                scope.spawn(|| {
                    let arrive = || {
                        came.send(()).unwrap_or_default();
                        drop(lock(&gate));
                    };
                    run(&runner, arrive, |poll| sent.send(poll).unwrap_or_default());
                });
            }
            // One thread comes for the first poll, and is held at the gate.
            // Without that poll, the other takes it to be there for the next.
            assert_eq!(arrivals.recv(), Ok(()));
            runner.update(|schedule| schedule.remove(ids[0]));
            thread::sleep(MS * 10);
            runner.alarm.ring();
            thread::sleep(MS * 10);
            drop(shut);
            let poll = polls.recv_timeout(Duration::from_secs(10));
            assert_eq!(poll.map(|poll| poll.source), Ok(ids[1]));
        });
    }
}
