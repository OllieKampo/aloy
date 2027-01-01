//! A lock that any number can hold to read, or one alone to write.
//!
//! The two sides take turns while both want it. A writer that waits holds
//! back new readers, so they cannot starve it. Once a writer has finished,
//! the readers that wait by then go before the next writer, so writers cannot
//! starve them either.

use std::error::Error;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, ThreadId};

use crate::wait::{self, Attempt, Line, Place, Rest, Sleeper, WaitError, Waiter, Wake};

/// What a lock is held for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// Many can read at the same time.
    Read,
    /// One can write, while nobody reads.
    Write,
}

/// Who holds a lock or asks for it: a thread, or one task of an event loop
/// that runs on the thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Holder {
    thread: ThreadId,
    task: Option<usize>,
}

impl Holder {
    /// The current thread.
    #[must_use]
    pub fn thread() -> Self {
        Self {
            thread: thread::current().id(),
            task: None,
        }
    }

    /// A task that runs on the current thread. No other task may have the
    /// same `id` for as long as this one holds a lock.
    #[must_use]
    pub fn task(id: usize) -> Self {
        Self {
            task: Some(id),
            ..Self::thread()
        }
    }

    /// Whether it cannot let go of a lock while `other` waits for it: they
    /// are the same, or `other` is a task and its whole thread holds the lock.
    fn waits_for(self, other: Self) -> bool {
        self.thread == other.thread && (self.task.is_none() || self.task == other.task)
    }
}

/// Whoever asks for the lock holds it already, and would wait for itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Held;

/// Why a call that waits for the lock came back without it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnterError<E> {
    /// Whoever asks for the lock holds it already.
    Held,
    /// The caller's `sleep` ended the wait.
    GaveUp(E),
}

impl fmt::Display for Held {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(
            "whoever asks for the lock holds it already, and would wait for ever; enter it once, \
             around everything that needs it",
        )
    }
}

impl Error for Held {}

impl<E: fmt::Display> fmt::Display for EnterError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Held => Held.fmt(formatter),
            Self::GaveUp(reason) => reason.fmt(formatter),
        }
    }
}

impl<E: Error> Error for EnterError<E> {
    // It has the words of the reason, and so the reason's source.
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Held => None,
            Self::GaveUp(reason) => reason.source(),
        }
    }
}

/// Those who wait to read, or those who wait to write.
#[derive(Default)]
struct Side {
    line: Line,
    /// The tickets of those that have been woken and have not looked yet, the
    /// lowest first. They still count as waiting.
    called: Vec<u64>,
}

impl Side {
    fn is_empty(&self) -> bool {
        self.line.is_empty() && self.called.is_empty()
    }

    fn len(&self) -> usize {
        self.line.len() + self.called.len()
    }

    fn has_called(&self, ticket: u64) -> bool {
        self.called.binary_search(&ticket).is_ok()
    }

    /// Notes that one that was called has looked, or cannot. Returns whether
    /// it was called.
    fn answer(&mut self, ticket: u64) -> bool {
        let found = self.called.binary_search(&ticket);
        if let Ok(index) = found {
            self.called.remove(index);
        }
        found.is_ok()
    }

    /// Takes up to `count` waiters out of the line, for the caller to wake
    /// once it has let go of its lock.
    fn call(&mut self, count: usize) -> Vec<(u64, Arc<dyn Wake>)> {
        let mut called = Vec::new();
        while called.len() < count
            && let Some((ticket, waiter)) = self.line.next()
        {
            if let Err(index) = self.called.binary_search(&ticket) {
                self.called.insert(index, ticket);
            }
            called.push((ticket, waiter));
        }
        called
    }
}

/// While nobody holds the lock and anybody waits, somebody has been called.
/// So no wake-up is lost as long as each of those looks or leaves.
#[derive(Default)]
struct State {
    readers: Vec<Holder>,
    writer: Option<Holder>,
    /// Once called, one of these is sure to get the lock.
    to_read: Side,
    /// One of these is called at a time. It may find that a newer one, which
    /// had no need to wake up first, has taken the lock.
    to_write: Side,
    /// The ticket of a writer to which that has happened. No newer one goes
    /// ahead of it again.
    owed: Option<u64>,
}

impl State {
    fn side(&mut self, access: Access) -> &mut Side {
        match access {
            Access::Read => &mut self.to_read,
            Access::Write => &mut self.to_write,
        }
    }

    /// Whether the lock is free for one that asks, which has a ticket if it
    /// has waited.
    fn admits(&self, access: Access, ticket: Option<u64>) -> bool {
        if self.writer.is_some() {
            return false;
        }
        match access {
            Access::Read => {
                self.to_write.is_empty()
                    || ticket.is_some_and(|ticket| self.to_read.has_called(ticket))
            }
            Access::Write => {
                self.readers.is_empty()
                    && self.to_read.called.is_empty()
                    && self
                        .owed
                        .is_none_or(|owed| ticket.is_some_and(|ticket| ticket <= owed))
            }
        }
    }

    fn is_held_by(&self, asker: Holder) -> bool {
        self.writer
            .iter()
            .chain(&self.readers)
            .any(|holder| holder.waits_for(asker))
    }

    /// Takes a waiter out of the line, whether it has been called or not.
    fn leave(&mut self, access: Access, place: &mut Place) {
        if let Some(ticket) = place.ticket() {
            self.strike(access, ticket);
        }
        self.side(access).line.leave(place);
    }

    /// Ends the turn of a waiter that has been called, and what it is owed.
    fn strike(&mut self, access: Access, ticket: u64) {
        self.side(access).answer(ticket);
        if access == Access::Write && self.owed == Some(ticket) {
            self.owed = None;
        }
    }

    /// Puts a waiter in line, or back to where it stood.
    fn join(&mut self, access: Access, waiter: Waiter<'_>) {
        let ticket = waiter.place.ticket();
        let side = self.side(access);
        let was_called = ticket.is_some_and(|ticket| side.answer(ticket));
        side.line.join(waiter);
        if was_called && access == Access::Write && self.owed.is_none() {
            self.owed = ticket;
        }
    }

    /// Which side's turn it is, now that somebody has left, and how many of
    /// it.
    fn next(&self, after_write: bool) -> (Access, usize) {
        if self.writer.is_some() {
            return (Access::Write, 0);
        }
        if self.to_write.is_empty() || (after_write && !self.to_read.line.is_empty()) {
            return (Access::Read, usize::MAX);
        }
        let free = self.readers.is_empty() && self.to_read.called.is_empty();
        let nobody_called = self.to_write.called.is_empty();
        (Access::Write, usize::from(free && nobody_called))
    }
}

/// A lock that any number can hold to read, or one alone to write.
///
/// It guards nothing by itself: it is for a program whose data is elsewhere,
/// such as in Python objects.
#[derive(Default)]
pub struct RwLock {
    state: Mutex<State>,
}

impl RwLock {
    /// Makes a lock that nobody holds.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes the lock if it is free, and returns whether it was. If not, the
    /// waiter, if there is one, joins the line in the same step.
    ///
    /// # Errors
    ///
    /// If the holder has the lock already. The waiter is then not in line.
    pub fn enter_or_wait(
        &self,
        access: Access,
        holder: Holder,
        waiter: Option<Waiter<'_>>,
    ) -> Result<bool, Held> {
        let mut state = self.lock();
        if state.is_held_by(holder) {
            drop(state);
            if let Some(waiter) = waiter {
                self.leave(access, waiter.place);
            }
            return Err(Held);
        }
        let ticket = waiter.as_ref().and_then(|waiter| waiter.place.ticket());
        if !state.admits(access, ticket) {
            if let Some(waiter) = waiter {
                state.join(access, waiter);
            }
            return Ok(false);
        }
        if let Some(waiter) = waiter {
            state.leave(access, waiter.place);
        }
        match access {
            Access::Read => state.readers.push(holder),
            Access::Write => state.writer = Some(holder),
        }
        Ok(true)
    }

    /// Lets go of the lock. It does nothing if the holder does not have it.
    pub fn exit(&self, access: Access, holder: Holder) {
        let mut state = self.lock();
        match access {
            Access::Read => {
                let found = state.readers.iter().position(|reader| *reader == holder);
                let Some(index) = found else { return };
                state.readers.swap_remove(index);
            }
            Access::Write => {
                if state.writer != Some(holder) {
                    return;
                }
                state.writer = None;
            }
        }
        self.wake_next(state, access == Access::Write);
    }

    /// Takes a waiter that has given up out of the line.
    pub fn leave(&self, access: Access, place: &mut Place) {
        let mut state = self.lock();
        state.leave(access, place);
        self.wake_next(state, false);
    }

    /// Unlocks, then wakes those whose turn it is.
    fn wake_next<'a>(&'a self, mut state: MutexGuard<'a, State>, mut after_write: bool) {
        loop {
            let (access, count) = state.next(after_write);
            let called = state.side(access).call(count);
            // Waking a task takes the interpreter, and what wakes it can be
            // the last that knows of an event loop, whose end runs Python
            // code. So neither happens under the lock.
            drop(state);
            let gone: Vec<u64> = called
                .into_iter()
                .filter_map(|(ticket, waiter)| (!waiter.wake()).then_some(ticket))
                .collect();
            if gone.is_empty() {
                return;
            }
            // The turn of one that is out of reach goes to the next. If it
            // does look again, it joins the line anew.
            state = self.lock();
            for ticket in gone {
                state.strike(access, ticket);
            }
            after_write = false;
        }
    }

    /// Takes the lock, waiting until it is free.
    ///
    /// `sleep` is called whenever the thread has to wait. It must call
    /// [`Rest::rest`], and returns an error to end the wait.
    ///
    /// # Errors
    ///
    /// If the holder has the lock already, or `sleep` gave up.
    pub fn enter_with<E>(
        &self,
        access: Access,
        holder: Holder,
        sleep: impl FnMut(Rest<'_>) -> Result<(), E>,
    ) -> Result<(), EnterError<E>> {
        let attempt = |waiter: Option<Waiter<'_>>| match self.enter_or_wait(access, holder, waiter)
        {
            Ok(true) => Attempt::Done(Ok(())),
            Ok(false) => Attempt::Wait(None),
            Err(Held) => Attempt::Done(Err(EnterError::Held)),
        };
        // A writer holds back new readers once it is in line. So it joins at
        // once if others read, or they could keep it from getting there.
        let ready = || {
            let state = self.lock();
            state.admits(access, None) || (access == Access::Write && !state.readers.is_empty())
        };
        match wait::wait(
            attempt,
            &ready,
            || (Sleeper::new(), Place::default()),
            sleep,
            |place| self.leave(access, place),
        ) {
            Ok(entered) => entered,
            Err(WaitError::GaveUp(reason)) => Err(EnterError::GaveUp(reason)),
            Err(WaitError::Closed) => unreachable!("no attempt says that a lock is closed"),
        }
    }

    /// Calls `visit` with what wakes each waiter, under the lock.
    pub fn for_each_waker(&self, mut visit: impl FnMut(&dyn Wake)) {
        let state = self.lock();
        state.to_read.line.for_each(&mut visit);
        state.to_write.line.for_each(&mut visit);
    }

    /// Takes every waiter out of the line without waking it. It is for tearing
    /// a lock down.
    pub fn forget_waiters(&self) -> Vec<Arc<dyn Wake>> {
        let mut state = self.lock();
        let mut waiters = state.to_read.line.all();
        waiters.append(&mut state.to_write.line.all());
        waiters
    }

    /// How many hold the lock to read, and whether one holds it to write.
    #[must_use]
    pub fn holders(&self) -> (usize, bool) {
        let state = self.lock();
        (state.readers.len(), state.writer.is_some())
    }

    /// How many wait for the lock.
    #[must_use]
    pub fn waiting(&self) -> usize {
        let state = self.lock();
        state.to_read.len() + state.to_write.len()
    }
}

impl fmt::Debug for RwLock {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (readers, writes) = self.holders();
        formatter
            .debug_struct("RwLock")
            .field("readers", &readers)
            .field("writes", &writes)
            .field("waiting", &self.waiting())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;
    use crate::wait::{forever, within};

    #[test]
    fn threads_share_it_to_read_and_have_it_alone_to_write() {
        const EACH: usize = 3_000;
        let lock = RwLock::new();
        // Above zero while others read, and -1 while one writes.
        let inside = AtomicI32::new(0);
        let most = AtomicI32::new(0);
        let entered = AtomicUsize::new(0);
        thread::scope(|scope| {
            for number in 0..6 {
                let (lock, inside, most, entered) = (&lock, &inside, &most, &entered);
                scope.spawn(move || {
                    let me = Holder::thread();
                    for turn in 0..EACH {
                        let write = turn % 3 == number % 3;
                        let access = if write { Access::Write } else { Access::Read };
                        let limit = Duration::from_micros(50 * (turn as u64 % 3));
                        if limit.is_zero() {
                            lock.enter_with(access, me, forever).unwrap();
                        } else if lock.enter_with(access, me, within(limit)).is_err() {
                            continue;
                        }
                        entered.fetch_add(1, Ordering::Relaxed);
                        if write {
                            assert_eq!(inside.swap(-1, Ordering::Relaxed), 0);
                            thread::yield_now();
                            assert_eq!(inside.swap(0, Ordering::Relaxed), -1);
                        } else {
                            let others = inside.fetch_add(1, Ordering::Relaxed);
                            assert!(others >= 0);
                            most.fetch_max(others + 1, Ordering::Relaxed);
                            thread::yield_now();
                            inside.fetch_sub(1, Ordering::Relaxed);
                        }
                        lock.exit(access, me);
                    }
                });
            }
        });
        assert!(entered.into_inner() >= 6 * EACH / 3);
        assert!(most.into_inner() > 1);
        assert_eq!(lock.holders(), (0, false));
        assert_eq!(lock.waiting(), 0);
    }

    #[test]
    fn neither_side_can_starve_the_other() {
        for (greedy, patient) in [(Access::Read, Access::Write), (Access::Write, Access::Read)] {
            let lock = RwLock::new();
            let left = AtomicUsize::new(50);
            thread::scope(|scope| {
                for _ in 0..4 {
                    scope.spawn(|| {
                        let me = Holder::thread();
                        while left.load(Ordering::Relaxed) > 0 {
                            lock.enter_with(greedy, me, forever).unwrap();
                            // Long enough that these always overlap.
                            thread::sleep(Duration::from_micros(200));
                            lock.exit(greedy, me);
                        }
                    });
                }
                let me = Holder::thread();
                while left.load(Ordering::Relaxed) > 0 {
                    let entered = lock.enter_with(patient, me, within(Duration::from_secs(20)));
                    if entered.is_err() {
                        // The others stop too, so that the test ends.
                        left.store(0, Ordering::Relaxed);
                        panic!("{patient:?} waited for 20 s");
                    }
                    lock.exit(patient, me);
                    left.fetch_sub(1, Ordering::Relaxed);
                }
            });
        }
    }

    #[test]
    fn asking_again_for_a_lock_one_holds_is_an_error() {
        let lock = RwLock::new();
        let (thread, task, other) = (Holder::thread(), Holder::task(1), Holder::task(2));
        for held in [Access::Read, Access::Write] {
            for asked in [Access::Read, Access::Write] {
                for (holder, asker, refused) in [
                    (thread, thread, true),
                    (thread, task, true),
                    (task, task, true),
                    (task, other, false),
                    (task, thread, false),
                ] {
                    assert_eq!(lock.enter_or_wait(held, holder, None), Ok(true));
                    let answer = lock.enter_or_wait(asked, asker, None);
                    let both_read = held == Access::Read && asked == Access::Read;
                    let expected = if refused { Err(Held) } else { Ok(both_read) };
                    assert_eq!(answer, expected, "{holder:?} {asker:?}");
                    let entered = lock.enter_with(asked, asker, within(Duration::ZERO));
                    if refused {
                        assert_eq!(entered, Err(EnterError::Held));
                    }
                    lock.exit(asked, asker);
                    lock.exit(asked, asker);
                    lock.exit(held, holder);
                    assert_eq!(lock.holders(), (0, false));
                }
            }
        }
    }

    #[test]
    fn letting_go_of_what_one_does_not_hold_does_nothing() {
        let lock = RwLock::new();
        let (first, second) = (Holder::task(1), Holder::task(2));
        assert_eq!(lock.enter_or_wait(Access::Write, first, None), Ok(true));
        lock.exit(Access::Write, second);
        lock.exit(Access::Read, first);
        assert_eq!(lock.holders(), (0, true));
        assert_eq!(
            format!("{lock:?}"),
            "RwLock { readers: 0, writes: true, waiting: 0 }"
        );
    }
}
