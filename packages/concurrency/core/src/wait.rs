//! How a waiter stands in line and is woken, whatever kind of waiter it is.
//!
//! Nothing is ever handed to a waiter. One that is woken looks again, and
//! takes what it finds itself. So a waiter that has given up holds nothing
//! that could be lost.
//!
//! # A wait that something else can end
//!
//! A call that ends in `_with` is given a function that rests. While the
//! thread sleeps, [`Rest::rest`] calls a check of yours every 50 ms.
//!
//! ```
//! use std::sync::atomic::{AtomicBool, Ordering};
//!
//! use aloy_concurrency_core::wait::WaitError;
//! use aloy_concurrency_core::{Channel, Overflow};
//!
//! let interrupted = AtomicBool::new(true); // as a signal's handler sets it
//! let channel: Channel<u32> = Channel::new(None, Overflow::Wait);
//! let received = channel.receive_with(|rest| {
//!     let check = || match interrupted.load(Ordering::Relaxed) {
//!         true => Err("interrupted"),
//!         false => Ok(true), // ask again in 50 ms
//!     };
//!     rest.rest(None, check).map(drop)
//! });
//! assert_eq!(received, Err(WaitError::GaveUp("interrupted")));
//! ```
//!
//! # A waiter that is no thread
//!
//! A call that ends in `_or_wait` puts anything that is [`Wake`] in line, and
//! returns at once. Once woken, call it again with the same [`Place`]. One that
//! gives up must leave the line, which wakes another in its place if need be.
//!
//! ```
//! use std::sync::Arc;
//! use std::sync::atomic::{AtomicBool, Ordering};
//!
//! use aloy_concurrency_core::channel::ReceiveError;
//! use aloy_concurrency_core::wait::{Place, Waiter, Wake};
//! use aloy_concurrency_core::{Channel, Overflow};
//!
//! #[derive(Default)]
//! struct Task {
//!     runnable: AtomicBool, // an event loop would queue the task instead
//! }
//!
//! impl Wake for Task {
//!     fn wake(&self) -> bool {
//!         !self.runnable.swap(true, Ordering::AcqRel)
//!     }
//! }
//!
//! let channel = Channel::new(None, Overflow::Wait);
//! let task = Arc::new(Task::default());
//! let waker = || Arc::clone(&task) as Arc<dyn Wake>;
//! let mut place = Place::default();
//! let mut look = || {
//!     channel.receive_or_wait(Some(Waiter {
//!         place: &mut place,
//!         waker: &waker,
//!     }))
//! };
//!
//! assert_eq!(look(), Err(ReceiveError::Empty)); // so it stands in line
//! channel.try_send("a value").unwrap();
//! assert!(task.runnable.load(Ordering::Acquire));
//! assert_eq!(look(), Ok("a value"));
//! channel.leave_receivers(&mut place); // does nothing if it has left already
//! ```

use std::any::Any;
use std::collections::VecDeque;
use std::convert::Infallible;
use std::error::Error;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use crate::alarm::Alarm;

/// Something that waits and can be woken, such as a thread or a task.
///
/// It is `Any`, so that whoever makes one can find it again in a line.
pub trait Wake: Any + Send + Sync {
    /// Wakes the waiter. Returns false if it was awake already or can no
    /// longer be reached, so that another is woken in its place.
    fn wake(&self) -> bool;
}

/// A waiter's place in one line. A new one has not joined the line yet.
#[derive(Debug, Default)]
pub struct Place {
    /// Given when it first joins, and kept, so that a waiter which was woken
    /// and found nothing goes back to where it stood.
    ticket: Option<u64>,
}

impl Place {
    /// Whether it stands in the line, or did until it was woken.
    pub(crate) fn has_joined(&self) -> bool {
        self.ticket.is_some()
    }

    /// The number it was given when it joined. A lower one is further ahead.
    pub(crate) fn ticket(&self) -> Option<u64> {
        self.ticket
    }
}

/// A waiter that stands in line if there is nothing for it: its place there,
/// or its places in several, and what makes that which wakes it.
///
/// Only the line keeps what `waker` makes, and only for as long as the waiter
/// stands there. So the owner of a line can tell a garbage collector all that
/// the line refers to.
pub struct Waiter<'a, P: ?Sized = Place> {
    /// Its place in the line. It is for one line alone.
    pub place: &'a mut P,
    /// Makes that which wakes it.
    pub waker: &'a dyn Fn() -> Arc<dyn Wake>,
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
    pub(crate) fn join(&mut self, waiter: Waiter<'_>) {
        let ticket = *waiter.place.ticket.get_or_insert_with(|| {
            self.tickets += 1;
            self.tickets
        });
        if let Err(index) = self.find(ticket) {
            self.waiting.insert(index, (ticket, (waiter.waker)()));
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

    /// Takes the first waiter out of the line, with its ticket, for the caller
    /// to wake once it has let go of its lock.
    pub(crate) fn next(&mut self) -> Option<(u64, Arc<dyn Wake>)> {
        self.waiting.pop_front()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }

    pub(crate) fn len(&self) -> usize {
        self.waiting.len()
    }

    /// Calls `visit` with what wakes each waiter.
    pub(crate) fn for_each(&self, visit: &mut dyn FnMut(&dyn Wake)) {
        for (_, waiter) in &self.waiting {
            visit(&**waiter);
        }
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

/// Waits for as long as it takes. Pass it to a call that ends in `_with`.
///
/// # Errors
///
/// None. The type says so to the call that waits.
pub fn forever(rest: Rest<'_>) -> Result<(), Infallible> {
    rest.rest(None, || Ok(false)).map(drop)
}

/// Waits for `limit` at most, counted from now. Pass what it returns to a call
/// that ends in `_with`, and make a new one for each call.
///
/// ```
/// use std::time::Duration;
///
/// use aloy_concurrency_core::wait::{TimedOut, WaitError, within};
/// use aloy_concurrency_core::{Channel, Overflow};
///
/// let empty: Channel<u32> = Channel::new(None, Overflow::Wait);
/// let received = empty.receive_with(within(Duration::from_millis(5)));
/// assert_eq!(received, Err(WaitError::GaveUp(TimedOut)));
/// ```
pub fn within(limit: Duration) -> impl FnMut(Rest<'_>) -> Result<(), TimedOut> {
    // A limit that no clock reaches is none.
    let until = Instant::now().checked_add(limit);
    move |rest| {
        if rest.rest(until, || Ok(false))? {
            Ok(())
        } else {
            Err(TimedOut)
        }
    }
}

/// The time given to [`within`] has passed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimedOut;

impl fmt::Display for TimedOut {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("the time limit has passed; wait again, or give a longer one")
    }
}

impl Error for TimedOut {}

/// Why a call that waits came back without what it waited for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitError<E> {
    /// The channel is closed and, for a receiver, empty. For `select`, every
    /// channel is.
    Closed,
    /// The caller's `sleep` ended the wait.
    GaveUp(E),
}

impl<E: fmt::Display> fmt::Display for WaitError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Closed => formatter.write_str("closed, so there is nothing to wait for"),
            Self::GaveUp(reason) => reason.fmt(formatter),
        }
    }
}

impl<E: Error> Error for WaitError<E> {
    // It has the words of the reason, and so the reason's source.
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Closed => None,
            Self::GaveUp(reason) => reason.source(),
        }
    }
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
    mut attempt: impl FnMut(Option<Waiter<'_, P>>) -> Attempt<R>,
    ready: &(dyn Fn() -> bool + Sync),
    stand: impl FnOnce() -> (Sleeper, P),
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
    let sleeper = Arc::new(sleeper);
    let waker = || -> Arc<dyn Wake> { sleeper.clone() };
    loop {
        sleeper.reset();
        let waiter = Waiter {
            place: &mut place,
            waker: &waker,
        };
        let due = match attempt(Some(waiter)) {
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

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::channel::{Channel, Overflow, ReceiveError, SendError};
    use crate::rwlock::{EnterError, Held};

    /// Joins the line, and says what stands there for the waiter.
    fn join(line: &mut Line, place: &mut Place) -> Arc<dyn Wake> {
        let sleeper: Arc<dyn Wake> = Arc::new(Sleeper::new());
        let waker: &dyn Fn() -> Arc<dyn Wake> = &|| sleeper.clone();
        line.join(Waiter { place, waker });
        sleeper
    }

    #[test]
    fn a_limit_that_no_clock_reaches_is_none() {
        let sleeper = Sleeper::new();
        sleeper.wake();
        assert_eq!(
            within(Duration::MAX)(Rest::Sleep(&sleeper, None)),
            Ok::<(), TimedOut>(())
        );
    }

    #[test]
    fn an_error_says_what_to_do() {
        let waited: WaitError<TimedOut> = WaitError::GaveUp(TimedOut);
        assert!(waited.to_string().contains("give a longer one"));
        assert!(SendError::Full(1).to_string().contains("wait for room"));
        assert!(ReceiveError::Empty.to_string().contains("wait for one"));
        assert!(Held.to_string().contains("enter it once"));
    }

    #[test]
    fn an_error_keeps_its_source() {
        #[derive(Debug)]
        struct Stopped(TimedOut);
        impl fmt::Display for Stopped {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("stopped")
            }
        }
        impl Error for Stopped {
            fn source(&self) -> Option<&(dyn Error + 'static)> {
                Some(&self.0)
            }
        }
        assert!(WaitError::GaveUp(Stopped(TimedOut)).source().is_some());
        assert!(EnterError::GaveUp(Stopped(TimedOut)).source().is_some());
        assert!(WaitError::<Stopped>::Closed.source().is_none());
    }

    #[test]
    fn a_send_of_what_has_no_debug_can_be_unwrapped() {
        let jobs: Channel<Box<dyn FnOnce() + Send>> = Channel::new(None, Overflow::Wait);
        assert!(jobs.try_send(Box::new(|| ())).unwrap().is_none());
        jobs.close();
        let refused = jobs.try_send(Box::new(|| ())).map(drop);
        assert_eq!(format!("{refused:?}"), "Err(Closed(..))");
    }

    #[test]
    fn a_waiter_that_rejoins_goes_back_to_where_it_stood() {
        let mut line = Line::default();
        let (mut first, mut second) = (Place::default(), Place::default());
        let early = join(&mut line, &mut first);
        let late = join(&mut line, &mut second);
        assert!(Arc::ptr_eq(&line.next().unwrap().1, &early));
        let early = join(&mut line, &mut first);
        // It stands there already, so nothing more is made for it.
        join(&mut line, &mut first);
        assert!(Arc::ptr_eq(&line.next().unwrap().1, &early));
        assert!(Arc::ptr_eq(&line.next().unwrap().1, &late));
        assert!(line.next().is_none());
    }

    #[test]
    fn leaving_says_whether_the_waiter_had_been_woken() {
        let mut line = Line::default();
        let [mut stays, mut woken, mut never] = [(); 3].map(|()| Place::default());
        join(&mut line, &mut woken);
        join(&mut line, &mut stays);
        line.next();
        assert!(!line.leave(&mut woken));
        assert!(line.leave(&mut stays));
        assert!(line.leave(&mut never));
        assert!(line.next().is_none());
    }

    #[test]
    fn only_the_line_keeps_what_wakes_a_waiter() {
        let mut line = Line::default();
        let mut place = Place::default();
        let sleeper = join(&mut line, &mut place);
        let mut seen = 0;
        line.for_each(&mut |waiter| {
            let waiter: &dyn Any = waiter;
            seen += usize::from(waiter.is::<Sleeper>());
        });
        assert_eq!((seen, Arc::strong_count(&sleeper)), (1, 2));
        line.leave(&mut place);
        assert_eq!(Arc::strong_count(&sleeper), 1);
        join(&mut line, &mut place);
        drop(line.next());
        line.for_each(&mut |_| panic!("the line is empty"));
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
