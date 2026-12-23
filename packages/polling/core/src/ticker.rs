//! A prototype scheduler, written to be raced against one in Python.
//!
//! Each source falls due at a fixed rate. The threads take turns to watch
//! the clock: the one that is watching when a tick falls due runs it
//! itself, after waking another to watch in its place. A tick then starts
//! one wake-up after it was due, not two, as it would if one thread kept
//! the time and passed the work to others.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

/// How far a timed wait on a condition can overrun on Windows: one tick of
/// the system's timer. The last of a wait is slept there instead, since
/// Windows times a sleep more finely.
const COARSE: Duration = Duration::from_millis(if cfg!(windows) { 16 } else { 0 });
/// The longest sleep, so that a stop is seen soon.
const NAP: Duration = Duration::from_millis(2);

/// A tick to run: when it is due, its source, and how many came before it.
type Tick = Reverse<(Instant, usize, u32)>;

struct State {
    ticks: BinaryHeap<Tick>,
    /// Whether each source's last tick is still running.
    running: Vec<bool>,
    /// Whether a thread is waiting for the next tick to fall due.
    watched: bool,
    stopped: bool,
}

/// Calls a function for each of many sources, each at the same fixed rate.
///
/// The threads are the caller's own: each one calls [`work`](Self::work).
pub struct Ticker {
    state: Mutex<State>,
    changed: Condvar,
    interval: Duration,
}

impl Ticker {
    /// Makes a ticker whose sources are all first due at `start`, then once
    /// every `interval`.
    pub fn new(sources: usize, start: Instant, interval: Duration) -> Self {
        Self {
            state: Mutex::new(State {
                ticks: (0..sources).map(|s| Reverse((start, s, 0))).collect(),
                running: vec![false; sources],
                watched: false,
                stopped: false,
            }),
            changed: Condvar::new(),
            interval,
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs ticks on this thread until the ticker stops. Each calls
    /// `on_tick` with a source and the number of ticks that fell due for it
    /// before this one.
    pub fn work(&self, on_tick: impl Fn(usize, u32)) {
        let mut state = self.lock();
        while !state.stopped {
            let now = Instant::now();
            let next = state.ticks.peek().map(|tick| tick.0);
            match next {
                Some((due, source, count)) if due <= now => {
                    state.ticks.pop();
                    let following = (due + self.interval, source, count + 1);
                    state.ticks.push(Reverse(following));
                    // A tick that would overlap the last one is skipped.
                    if state.running[source] {
                        continue;
                    }
                    state.running[source] = true;
                    if !state.watched {
                        self.changed.notify_one();
                        // Two for each one that wakes, while more are due.
                        if state.ticks.peek().is_some_and(|tick| tick.0.0 <= now) {
                            self.changed.notify_one();
                        }
                    }
                    drop(state);
                    on_tick(source, count);
                    state = self.lock();
                    state.running[source] = false;
                }
                Some((due, ..)) if !state.watched => {
                    state.watched = true;
                    let left = due - now;
                    if left > COARSE {
                        let waited = self.changed.wait_timeout(state, left - COARSE);
                        state = waited.unwrap_or_else(PoisonError::into_inner).0;
                    } else {
                        drop(state);
                        thread::sleep(left.min(NAP));
                        state = self.lock();
                    }
                    state.watched = false;
                }
                _ => {
                    let waited = self.changed.wait(state);
                    state = waited.unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
    }

    /// Stops the ticks. Each thread returns from [`work`](Self::work) when
    /// the tick it is running ends.
    pub fn stop(&self) {
        self.lock().stopped = true;
        self.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn every_source_ticks_in_order_from_its_first() {
        let (send, receive) = mpsc::channel();
        let ticker = Ticker::new(3, Instant::now(), Duration::from_millis(1));
        let mut seen = [const { Vec::new() }; 3];
        thread::scope(|scope| {
            for _ in 0..4 {
                let (ticker, send) = (&ticker, send.clone());
                scope.spawn(move || {
                    ticker.work(|source, count| send.send((source, count)).unwrap());
                });
            }
            while seen.iter().any(|counts: &Vec<u32>| counts.len() < 5) {
                let (source, count) = receive.recv().unwrap();
                seen[source].push(count);
            }
            ticker.stop();
        });
        for counts in seen {
            assert!(counts.is_sorted_by(|a, b| a < b), "{counts:?}");
        }
    }

    #[test]
    fn tick_that_would_overlap_is_skipped() {
        let (send, receive) = mpsc::channel();
        let ticker = Ticker::new(1, Instant::now(), Duration::from_millis(1));
        thread::scope(|scope| {
            for _ in 0..4 {
                let (ticker, send) = (&ticker, send.clone());
                scope.spawn(move || {
                    ticker.work(|_, count| {
                        send.send(count).unwrap();
                        thread::sleep(Duration::from_millis(5));
                    });
                });
            }
            let first = receive.recv().unwrap();
            let second = receive.recv().unwrap();
            ticker.stop();
            assert!(second > first + 1, "{first} then {second}");
        });
    }
}
