//! How a waiter stands in line and is woken, whatever kind of waiter it is.
//!
//! Nothing is ever handed to a waiter. One that is woken looks again, and
//! takes what it finds itself. So a waiter that has given up holds nothing
//! that could be lost.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use crate::alarm::Alarm;

/// Something that waits and can be woken, such as a thread or a task.
pub trait Wake: Send + Sync {
    /// Wakes the waiter. Returns false if it was awake already or can no
    /// longer be reached, so that another is woken in its place.
    fn wake(&self) -> bool;
}

/// A waiter's place in one line.
pub struct Place {
    waiter: Arc<dyn Wake>,
    /// Given when it first joins, and kept, so that a waiter which was woken
    /// and found nothing goes back to where it stood.
    ticket: Option<u64>,
}

impl Place {
    /// Makes a place for a waiter that has not joined the line yet.
    pub fn new(waiter: Arc<dyn Wake>) -> Self {
        Self {
            waiter,
            ticket: None,
        }
    }

    /// Whether it stands in the line, or did until it was woken.
    pub(crate) fn has_joined(&self) -> bool {
        self.ticket.is_some()
    }
}

/// The waiters for one thing, the first to come at the front.
#[derive(Default)]
pub(crate) struct Line {
    /// In order of their tickets.
    waiting: VecDeque<(u64, Arc<dyn Wake>)>,
    tickets: u64,
}

impl Line {
    fn find(&self, ticket: u64) -> Result<usize, usize> {
        self.waiting.binary_search_by_key(&ticket, |entry| entry.0)
    }

    /// Puts a waiter in line, unless it stands there already.
    pub(crate) fn join(&mut self, place: &mut Place) {
        let ticket = *place.ticket.get_or_insert_with(|| {
            self.tickets += 1;
            self.tickets
        });
        if let Err(index) = self.find(ticket) {
            let entry = (ticket, place.waiter.clone());
            self.waiting.insert(index, entry);
        }
    }

    /// Takes a waiter out of the line. Returns false if it had joined and
    /// was gone, which means that it has been woken.
    pub(crate) fn leave(&mut self, place: &mut Place) -> bool {
        let Some(ticket) = place.ticket.take() else {
            return true;
        };
        match self.find(ticket) {
            Ok(index) => {
                self.waiting.remove(index);
                true
            }
            Err(_) => false,
        }
    }

    /// Takes the first waiter out of the line, for the caller to wake once
    /// it has let go of its lock.
    pub(crate) fn next(&mut self) -> Option<Arc<dyn Wake>> {
        self.waiting.pop_front().map(|(_, waiter)| waiter)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.waiting.len()
    }

    /// Empties the line.
    pub(crate) fn all(&mut self) -> Vec<Arc<dyn Wake>> {
        self.waiting.drain(..).map(|(_, waiter)| waiter).collect()
    }
}

/// How many times a thread looks again before it joins a line and sleeps.
/// Waking a thread that sleeps takes far longer than most answers do to come.
const SPINS: usize = 40;

/// How often a sleeping thread calls its check.
const CHECK_EVERY: Duration = Duration::from_millis(50);

/// A thread that waits. Only the thread that made it can sleep on it.
pub struct Sleeper {
    woken: AtomicBool,
    thread: Thread,
    /// What ends a sleep on time, for a sleeper that is exact.
    alarm: Option<Alarm>,
}

impl Sleeper {
    /// Makes a sleeper for the current thread.
    #[must_use]
    pub fn new() -> Self {
        Self {
            woken: AtomicBool::new(false),
            thread: thread::current(),
            alarm: None,
        }
    }

    /// Makes a sleeper for the current thread that wakes on time for what it
    /// has due. A plain one may be late, by as much as 16 ms on Windows and
    /// 70 on macOS.
    #[must_use]
    pub fn exact() -> Self {
        Self {
            alarm: Alarm::new(),
            ..Self::new()
        }
    }

    /// Forgets an earlier wake-up. Call it before looking again for what the
    /// thread waits for, so that no later wake-up is missed.
    pub fn reset(&self) {
        self.woken.store(false, Ordering::Release);
    }

    fn woken(&self) -> bool {
        self.woken.load(Ordering::Acquire)
    }

    /// Sleeps until woken, until something is due, or until the deadline.
    /// Returns false for the deadline alone.
    ///
    /// While the thread sleeps it calls `check` every 50 ms, until that
    /// returns false. Python can be interrupted only by a call that asks.
    ///
    /// # Errors
    ///
    /// The error that `check` returned, which ends the sleep.
    pub fn sleep<E>(
        &self,
        due: Option<Instant>,
        until: Option<Instant>,
        mut check: impl FnMut() -> Result<bool, E>,
    ) -> Result<bool, E> {
        debug_assert_eq!(self.thread.id(), thread::current().id());
        let mut next_check = Some(Instant::now() + CHECK_EVERY);
        loop {
            // Another use of the thread's park, or none at all, can end one
            // early, so what counts is the flag.
            if self.woken() {
                return Ok(true);
            }
            let now = Instant::now();
            if due.is_some_and(|due| due <= now) {
                return Ok(true);
            }
            // Before the deadline, since a system may end a sleep late enough
            // to miss both.
            if next_check.is_some_and(|due| due <= now) {
                next_check = check()?.then(|| Instant::now() + CHECK_EVERY);
                continue;
            }
            if until.is_some_and(|until| until <= now) {
                return Ok(false);
            }
            let end = [due, until, next_check].into_iter().flatten().min();
            match (&self.alarm, due, end) {
                (Some(alarm), Some(due), Some(end)) => alarm.sleep(end - now, due - now),
                (_, _, Some(end)) => thread::park_timeout(end - now),
                (_, _, None) => thread::park(),
            }
        }
    }
}

/// A thread that has found nothing, and rests before it looks again.
pub enum Rest<'a> {
    /// It has joined no line yet. It is told whether to look again.
    Spin(&'a (dyn Fn() -> bool + Sync)),
    /// It stands in line, and sleeps until it is woken or something is due.
    Sleep(&'a Sleeper, Option<Instant>),
}

impl Rest<'_> {
    /// Rests until it is worth looking again, or until the deadline if there
    /// is one. Returns whether to look again. One that spins looks once more
    /// after the deadline, since there may be room for less than `ready` asks
    /// for. `check` is as for [`Sleeper::sleep`].
    ///
    /// # Errors
    ///
    /// The error that `check` returned.
    pub fn rest<E>(
        &self,
        until: Option<Instant>,
        check: impl FnMut() -> Result<bool, E>,
    ) -> Result<bool, E> {
        match self {
            Self::Spin(ready) => {
                for _ in 0..SPINS {
                    // On a busy machine, each yield can last for a few ms.
                    if ready() || until.is_some_and(|until| until <= Instant::now()) {
                        break;
                    }
                    thread::yield_now();
                }
                Ok(true)
            }
            Self::Sleep(sleeper, due) => sleeper.sleep(*due, until, check),
        }
    }
}

impl Default for Sleeper {
    fn default() -> Self {
        Self::new()
    }
}

impl Wake for Sleeper {
    fn wake(&self) -> bool {
        let first = !self.woken.swap(true, Ordering::AcqRel);
        if first {
            self.thread.unpark();
            if let Some(alarm) = &self.alarm {
                alarm.ring();
            }
        }
        first
    }
}

/// Why a call that waits came back without what it waited for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitError<E> {
    /// The channel is closed and, for a receiver, empty. For `select`, every
    /// channel is.
    Closed,
    /// The caller's `sleep` ended the wait.
    GaveUp(E),
}

/// What came of one try at a call that waits.
pub(crate) enum Attempt<R> {
    Done(R),
    Closed,
    /// The waiter stands in line, if it has a place. It is to look again at
    /// the given time, even if nobody wakes it.
    Wait(Option<Instant>),
}

/// Tries until an attempt is done, resting in between. `stand` makes the
/// sleeper and its place in line, or its places.
pub(crate) fn wait<P, R, E>(
    mut attempt: impl FnMut(Option<&mut P>) -> Attempt<R>,
    ready: &(dyn Fn() -> bool + Sync),
    stand: impl FnOnce() -> (Arc<Sleeper>, P),
    mut sleep: impl FnMut(Rest<'_>) -> Result<(), E>,
    leave: impl FnOnce(&mut P),
) -> Result<R, WaitError<E>> {
    // Most calls need not wait, so the first try makes no place in line.
    match attempt(None) {
        Attempt::Done(result) => return Ok(result),
        Attempt::Closed => return Err(WaitError::Closed),
        Attempt::Wait(_) => {}
    }
    sleep(Rest::Spin(ready)).map_err(WaitError::GaveUp)?;
    let (sleeper, mut place) = stand();
    loop {
        sleeper.reset();
        let due = match attempt(Some(&mut place)) {
            Attempt::Done(result) => return Ok(result),
            Attempt::Closed => return Err(WaitError::Closed),
            Attempt::Wait(due) => due,
        };
        if let Err(reason) = sleep(Rest::Sleep(&sleeper, due)) {
            leave(&mut place);
            return Err(WaitError::GaveUp(reason));
        }
    }
}

/// Makes a place in line for a sleeper that stands in no other.
pub(crate) fn alone(sleeper: Sleeper) -> (Arc<Sleeper>, Place) {
    let sleeper = Arc::new(sleeper);
    let place = Place::new(sleeper.clone());
    (sleeper, place)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    fn place() -> Place {
        Place::new(Arc::new(Sleeper::new()))
    }

    #[test]
    fn a_waiter_that_rejoins_goes_back_to_where_it_stood() {
        let mut line = Line::default();
        let (mut first, mut second) = (place(), place());
        line.join(&mut first);
        line.join(&mut second);
        assert!(Arc::ptr_eq(&line.next().unwrap(), &first.waiter));
        line.join(&mut first);
        assert!(Arc::ptr_eq(&line.next().unwrap(), &first.waiter));
        assert!(Arc::ptr_eq(&line.next().unwrap(), &second.waiter));
        assert!(line.next().is_none());
    }

    #[test]
    fn leaving_says_whether_the_waiter_had_been_woken() {
        let mut line = Line::default();
        let (mut stays, mut woken, mut never) = (place(), place(), place());
        line.join(&mut woken);
        line.join(&mut stays);
        line.next();
        assert!(!line.leave(&mut woken));
        assert!(line.leave(&mut stays));
        assert!(line.leave(&mut never));
        assert!(line.next().is_none());
    }

    #[test]
    fn a_sleeper_is_woken_once_until_it_is_reset() {
        let sleeper = Sleeper::new();
        assert!(sleeper.wake());
        assert!(!sleeper.wake());
        assert_eq!(sleeper.sleep(None, None, || Ok::<_, ()>(true)), Ok(true));
        sleeper.reset();
        let soon = Some(Instant::now() + Duration::from_millis(1));
        assert_eq!(sleeper.sleep(None, soon, || Ok::<_, ()>(true)), Ok(false));
        assert!(sleeper.wake());
    }

    #[test]
    fn a_spin_ends_when_it_may_look_again_or_at_the_deadline() {
        let looks = AtomicUsize::new(0);
        let count = |until, enough| {
            looks.store(0, Ordering::Relaxed);
            let ready = || looks.fetch_add(1, Ordering::Relaxed) + 1 == enough;
            let again = Rest::Spin(&ready).rest(until, || Ok::<_, ()>(true));
            assert_eq!(again, Ok(true));
            looks.load(Ordering::Relaxed)
        };
        let now = Instant::now();
        assert_eq!(count(None, 3), 3);
        assert_eq!(count(None, usize::MAX), SPINS);
        assert_eq!(count(Some(now + Duration::from_secs(60)), 3), 3);
        assert_eq!(count(Some(now), usize::MAX), 1);
    }

    #[test]
    fn a_sleep_ends_when_something_is_due_and_not_before() {
        for sleeper in [Sleeper::new(), Sleeper::exact()] {
            let due = Instant::now() + Duration::from_millis(30);
            let later = Some(due + Duration::from_secs(20));
            assert_eq!(
                sleeper.sleep(Some(due), later, || Ok::<_, ()>(true)),
                Ok(true)
            );
            assert!(Instant::now() >= due);
            // The deadline comes first here, and ends the sleep with nothing.
            let soon = Some(Instant::now() + Duration::from_millis(1));
            assert_eq!(sleeper.sleep(later, soon, || Ok::<_, ()>(true)), Ok(false));
        }
    }

    #[test]
    fn a_wake_up_ends_an_exact_sleep() {
        let later = Instant::now() + Duration::from_secs(20);
        for due in [Some(later), None] {
            let sleeper = Arc::new(Sleeper::exact());
            thread::scope(|scope| {
                let waker = sleeper.clone();
                scope.spawn(move || {
                    thread::sleep(Duration::from_millis(5));
                    assert!(waker.wake());
                });
                let ended = sleeper.sleep(due, None, || Ok::<_, ()>(true));
                assert_eq!(ended, Ok(true));
            });
            assert!(Instant::now() < later);
        }
    }

    #[test]
    fn a_check_can_end_a_sleep_or_ask_not_to_be_called_again() {
        let sleeper = Sleeper::new();
        assert_eq!(
            sleeper.sleep(None, None, || Err("interrupted")),
            Err("interrupted")
        );
        let mut checks = 0;
        let later = Some(Instant::now() + 3 * CHECK_EVERY);
        let woken = sleeper.sleep(None, later, || {
            checks += 1;
            Ok::<_, ()>(false)
        });
        assert_eq!((woken, checks), (Ok(false), 1));
    }
}
