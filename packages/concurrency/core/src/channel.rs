//! A queue that passes values between waiters of any kind.

use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::select::Turn;
use crate::wait::{self, Attempt, Line, Place, Rest, Sleeper, WaitError, Waiter, Wake};

/// The room for values that an empty channel keeps. More than this is given
/// back, or one burst would hold its memory for as long as the channel lives.
const KEEP: usize = 1024;

/// What `glance` says of a closed channel that still has values.
const CLOSED: usize = usize::MAX;

/// What `glance` says of a channel that is closed and empty.
const ENDED: usize = usize::MAX - 1;

/// What a full channel does with one more value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Overflow {
    /// The sender waits for room.
    #[default]
    Wait,
    /// The value that has waited longest is dropped to make room.
    DropOldest,
}

/// Why a value was not sent. It hands the value back.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SendError<T> {
    /// The channel has no room, and does not drop values.
    Full(T),
    /// The channel has been closed.
    Closed(T),
}

/// Why no value was received.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReceiveError {
    /// The channel is empty, for now.
    Empty,
    /// The channel is closed and empty, so no value will come.
    Closed,
}

// By hand, so that a channel of values without `Debug`, such as closures, can
// unwrap what a send returns.
impl<T> fmt::Debug for SendError<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Full(_) => "Full(..)",
            Self::Closed(_) => "Closed(..)",
        })
    }
}

impl<T> fmt::Display for SendError<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Full(_) => "the channel is full; wait for room, or send the value later",
            Self::Closed(_) => "the channel is closed, and takes no more values",
        })
    }
}

impl<T> Error for SendError<T> {}

impl fmt::Display for ReceiveError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Empty => "no value is there; wait for one, or look again later",
            Self::Closed => "the channel is closed and empty, so no value will come",
        })
    }
}

impl Error for ReceiveError {}

#[repr(C)]
struct State<T> {
    values: VecDeque<T>,
    closed: bool,
    receivers: Line,
    senders: Line,
}

/// What the threads that share a channel write to.
///
/// All that a call without a wait changes is laid out first, in one cache
/// line, which moves between the processors that send and receive. It is
/// boxed, so that nothing else is written to that line.
#[repr(C, align(64))]
struct Shared<T> {
    /// How many values are waiting, or `CLOSED`, or `ENDED`. It is written
    /// under the lock and read without it, by threads that decide whether to
    /// look again.
    glance: AtomicUsize,
    state: Mutex<State<T>>,
    /// When `select` last chose this channel, as told by its `Turn`. It comes
    /// last, far from what every call writes to.
    chosen: Turn,
}

/// The line that a waiter stands in.
#[derive(Clone, Copy)]
enum Side {
    Receivers,
    Senders,
}

impl<T> State<T> {
    fn line(&mut self, side: Side) -> &mut Line {
        match side {
            Side::Receivers => &mut self.receivers,
            Side::Senders => &mut self.senders,
        }
    }
}

/// A queue that passes each value to one receiver, in the order sent.
///
/// The `try_` calls never wait. The calls that end in `_or_wait` join a line
/// if there is nothing for them, and suit a waiter of any kind. The calls
/// that end in `_with` wait on the current thread.
///
/// A waiter that is woken takes its value itself, so one that gives up has
/// taken nothing. It must then [leave the line](Self::leave_receivers), which
/// wakes another in its place if it had been woken.
pub struct Channel<T> {
    shared: Box<Shared<T>>,
    capacity: Option<NonZeroUsize>,
    overflow: Overflow,
}

impl<T: Send> Channel<T> {
    /// Makes an open, empty channel. With no capacity it is never full.
    #[must_use]
    pub fn new(capacity: Option<NonZeroUsize>, overflow: Overflow) -> Self {
        Self {
            shared: Box::new(Shared {
                glance: AtomicUsize::new(0),
                state: Mutex::new(State {
                    values: VecDeque::new(),
                    closed: false,
                    receivers: Line::default(),
                    senders: Line::default(),
                }),
                chosen: Turn::default(),
            }),
            capacity,
            overflow,
        }
    }

    // No code of the caller's runs under the lock, not even a value's drop.
    fn lock(&self) -> MutexGuard<'_, State<T>> {
        self.shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Updates `glance` after a change.
    fn show(&self, state: &State<T>) {
        let count = match (state.closed, state.values.len()) {
            (false, count) => count,
            (true, 0) => ENDED,
            (true, _) => CLOSED,
        };
        self.shared.glance.store(count, Ordering::Relaxed);
    }

    /// Whether a receiver is likely to find a value, or the end.
    fn may_receive(&self) -> bool {
        self.shared.glance.load(Ordering::Relaxed) > 0
    }

    /// Whether a value is waiting, or `None` once no more will come. It is
    /// never wrong about what this thread did, or was told of.
    pub fn has_value(&self) -> Option<bool> {
        match self.shared.glance.load(Ordering::Relaxed) {
            ENDED => None,
            count => Some(count > 0),
        }
    }

    /// Whether a send would end at once, also because the channel is closed. It
    /// is as sure as [`has_value`](Self::has_value).
    pub fn has_room(&self) -> bool {
        let count = self.shared.glance.load(Ordering::Relaxed);
        count >= ENDED
            || self.overflow == Overflow::DropOldest
            || self.capacity.is_none_or(|capacity| count < capacity.get())
    }

    pub(crate) fn chosen(&self) -> &Turn {
        &self.shared.chosen
    }

    /// Whether it is time for a sender to look for room, or the end.
    ///
    /// The receivers have work enough for now, so it lets a quarter of the
    /// room come free. It then sends that many without stopping, where it
    /// would otherwise wait again for each value.
    fn may_send(&self) -> bool {
        let count = self.shared.glance.load(Ordering::Relaxed);
        let enough = |capacity: NonZeroUsize| count <= capacity.get() - capacity.get().div_ceil(4);
        count >= ENDED || self.capacity.is_none_or(enough)
    }

    /// The most values it holds, or `None` if there is no limit.
    pub fn capacity(&self) -> Option<NonZeroUsize> {
        self.capacity
    }

    /// What it does when it is full.
    pub fn overflow(&self) -> Overflow {
        self.overflow
    }

    /// How many values are waiting.
    pub fn len(&self) -> usize {
        self.lock().values.len()
    }

    /// Whether no values are waiting.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether it has been closed.
    pub fn is_closed(&self) -> bool {
        self.lock().closed
    }

    /// Calls `visit` with each value that is waiting, under the lock.
    pub fn for_each(&self, visit: impl FnMut(&T)) {
        self.lock().values.iter().for_each(visit);
    }

    /// Takes every value out, without waking the senders that wait for room.
    /// It is for tearing a channel down.
    pub fn clear(&self) -> impl Iterator<Item = T> + use<T> {
        let mut state = self.lock();
        let values = std::mem::take(&mut state.values);
        self.show(&state);
        values.into_iter()
    }

    /// Calls `visit` with what wakes each waiter, under the lock.
    pub fn for_each_waker(&self, mut visit: impl FnMut(&dyn Wake)) {
        let state = self.lock();
        state.receivers.for_each(&mut visit);
        state.senders.for_each(&mut visit);
    }

    /// Takes every waiter out of its line without waking it. It is for tearing
    /// a channel down.
    pub fn forget_waiters(&self) -> Vec<Arc<dyn Wake>> {
        let mut state = self.lock();
        let mut waiters = state.receivers.all();
        waiters.extend(state.senders.all());
        waiters
    }

    /// Ends the channel. No more values can be sent, those that wait can
    /// still be received, and every waiter is woken.
    pub fn close(&self) {
        let mut state = self.lock();
        state.closed = true;
        self.show(&state);
        let mut waiters = state.receivers.all();
        waiters.extend(state.senders.all());
        drop(state);
        for waiter in waiters {
            waiter.wake();
        }
    }

    /// Adds a value if there is room, or if the channel drops its oldest,
    /// which is then returned.
    ///
    /// # Errors
    ///
    /// The value, if the channel is full or closed.
    pub fn try_send(&self, value: T) -> Result<Option<T>, SendError<T>> {
        self.send_or_wait(value, None)
    }

    /// Takes the oldest value.
    ///
    /// # Errors
    ///
    /// If there is no value.
    pub fn try_receive(&self) -> Result<T, ReceiveError> {
        self.receive_or_wait(None)
    }

    /// Takes the oldest values, up to `limit` of them.
    ///
    /// # Errors
    ///
    /// If there is no value.
    pub fn try_receive_many(&self, limit: NonZeroUsize) -> Result<Vec<T>, ReceiveError> {
        self.receive_many_or_wait(limit, None)
    }

    /// As [`try_send`](Self::try_send), and if the channel is full, joins the
    /// line of those that wait for room, in the same step.
    ///
    /// # Errors
    ///
    /// The value, if the channel is full or closed.
    pub fn send_or_wait(
        &self,
        value: T,
        waiter: Option<Waiter<'_>>,
    ) -> Result<Option<T>, SendError<T>> {
        let mut state = self.lock();
        let mut dropped = None;
        if state.closed {
            return Err(SendError::Closed(value));
        }
        if let Some(capacity) = self.capacity
            && state.values.len() >= capacity.get()
        {
            if self.overflow == Overflow::Wait {
                if let Some(waiter) = waiter {
                    state.senders.join(waiter);
                }
                return Err(SendError::Full(value));
            }
            dropped = state.values.pop_front();
        }
        state.values.push_back(value);
        self.show(&state);
        if let Some(waiter) = waiter {
            state.senders.leave(waiter.place);
        }
        self.wake(state, Side::Receivers, 1);
        Ok(dropped)
    }

    /// As [`try_receive`](Self::try_receive), and if the channel is empty,
    /// joins the line of those that wait for a value, in the same step.
    ///
    /// # Errors
    ///
    /// If there is no value.
    pub fn receive_or_wait(&self, waiter: Option<Waiter<'_>>) -> Result<T, ReceiveError> {
        self.take_or_wait(waiter, |values| {
            let value = values.pop_front().expect("the channel is not empty");
            (value, 1)
        })
    }

    /// As [`try_receive_many`](Self::try_receive_many), and if the channel is
    /// empty, joins the line of those that wait for a value, in the same step.
    ///
    /// # Errors
    ///
    /// If there is no value.
    pub fn receive_many_or_wait(
        &self,
        limit: NonZeroUsize,
        waiter: Option<Waiter<'_>>,
    ) -> Result<Vec<T>, ReceiveError> {
        self.take_or_wait(waiter, |values| {
            let count = values.len().min(limit.get());
            (values.drain(..count).collect(), count)
        })
    }

    /// Puts back values that were just received, in the order they came out.
    /// It is for a receiver that was interrupted before it could keep them.
    ///
    /// A bounded channel may then hold more than its capacity, if a sender
    /// took the room in the meantime.
    pub fn give_back(&self, values: impl DoubleEndedIterator<Item = T>) {
        let mut state = self.lock();
        let before = state.values.len();
        for value in values.rev() {
            state.values.push_front(value);
        }
        let count = state.values.len() - before;
        self.show(&state);
        self.wake(state, Side::Receivers, count);
    }

    /// Calls `take` if there is a value. It returns how many it took.
    fn take_or_wait<R>(
        &self,
        waiter: Option<Waiter<'_>>,
        take: impl FnOnce(&mut VecDeque<T>) -> (R, usize),
    ) -> Result<R, ReceiveError> {
        let mut state = self.lock();
        if state.values.is_empty() {
            if state.closed {
                return Err(ReceiveError::Closed);
            }
            if let Some(waiter) = waiter {
                state.receivers.join(waiter);
            }
            return Err(ReceiveError::Empty);
        }
        let (taken, count) = take(&mut state.values);
        self.show(&state);
        if state.values.is_empty() && state.values.capacity() > KEEP {
            state.values = VecDeque::new();
        }
        if let Some(waiter) = waiter {
            state.receivers.leave(waiter.place);
        }
        self.wake(state, Side::Senders, count);
        Ok(taken)
    }

    /// Unlocks, then wakes up to `count` of those in a line.
    fn wake<'a>(&'a self, mut state: MutexGuard<'a, State<T>>, side: Side, mut count: usize) {
        while count > 0 {
            let Some((_, waiter)) = state.line(side).next() else {
                return;
            };
            // Waking a task takes the interpreter, so not under the lock.
            drop(state);
            if waiter.wake() {
                count -= 1;
            }
            // It can be the last that knows of an event loop, whose end runs
            // Python code, so not under the lock either.
            drop(waiter);
            if count == 0 {
                return;
            }
            state = self.lock();
        }
    }

    /// Joins the line of those that wait for a value. Returns false, and may
    /// not have joined, if there is a value now.
    pub fn join_receivers(&self, waiter: Waiter<'_>) -> bool {
        let mut state = self.lock();
        if !state.values.is_empty() {
            return false;
        }
        if !state.closed {
            state.receivers.join(waiter);
        }
        true
    }

    /// Takes a receiver that has given up out of the line.
    pub fn leave_receivers(&self, place: &mut Place) {
        if !place.has_joined() {
            return;
        }
        let mut state = self.lock();
        // It had been woken for a value and leaves without it.
        if !state.receivers.leave(place) && !state.values.is_empty() {
            self.wake(state, Side::Receivers, 1);
        }
    }

    /// Takes a sender that has given up out of the line.
    pub fn leave_senders(&self, place: &mut Place) {
        let mut state = self.lock();
        let room = self
            .capacity
            .is_none_or(|capacity| state.values.len() < capacity.get());
        if !state.senders.leave(place) && room {
            self.wake(state, Side::Senders, 1);
        }
    }

    /// Adds a value, waiting for room. Returns a value it dropped.
    ///
    /// `sleep` is called whenever the thread has to wait. It must call
    /// [`Rest::rest`], and returns an error to end the wait.
    ///
    /// # Errors
    ///
    /// If the channel is closed or `sleep` gave up. The value is dropped.
    pub fn send_with<E>(
        &self,
        value: T,
        sleep: impl FnMut(Rest<'_>) -> Result<(), E>,
    ) -> Result<Option<T>, WaitError<E>> {
        let mut unsent = Some(value);
        let attempt = |waiter: Option<Waiter<'_>>| {
            let value = unsent.take().expect("a value that is refused comes back");
            match self.send_or_wait(value, waiter) {
                Ok(dropped) => Attempt::Done(dropped),
                Err(SendError::Closed(value)) => {
                    // Kept, so that it is dropped by the caller's return.
                    unsent = Some(value);
                    Attempt::Closed
                }
                Err(SendError::Full(value)) => {
                    unsent = Some(value);
                    Attempt::Wait(None)
                }
            }
        };
        let ready = || self.may_send();
        wait::wait(
            attempt,
            &ready,
            || (Sleeper::new(), Place::default()),
            sleep,
            |place| self.leave_senders(place),
        )
    }

    /// Takes the oldest value, waiting for one. `sleep` is as for
    /// [`send_with`](Self::send_with).
    ///
    /// # Errors
    ///
    /// If the channel is closed and empty or `sleep` gave up.
    pub fn receive_with<E>(
        &self,
        sleep: impl FnMut(Rest<'_>) -> Result<(), E>,
    ) -> Result<T, WaitError<E>> {
        let attempt = |waiter: Option<Waiter<'_>>| self.receive_or_wait(waiter).into();
        let ready = || self.may_receive();
        wait::wait(
            attempt,
            &ready,
            || (Sleeper::new(), Place::default()),
            sleep,
            |place| self.leave_receivers(place),
        )
    }

    /// Waits for one value, then takes whatever else is there, up to `limit`
    /// values. `sleep` is as for [`send_with`](Self::send_with).
    ///
    /// # Errors
    ///
    /// If the channel is closed and empty or `sleep` gave up.
    pub fn receive_many_with<E>(
        &self,
        limit: NonZeroUsize,
        sleep: impl FnMut(Rest<'_>) -> Result<(), E>,
    ) -> Result<Vec<T>, WaitError<E>> {
        let attempt = |waiter: Option<Waiter<'_>>| self.receive_many_or_wait(limit, waiter).into();
        let ready = || self.may_receive();
        wait::wait(
            attempt,
            &ready,
            || (Sleeper::new(), Place::default()),
            sleep,
            |place| self.leave_receivers(place),
        )
    }
}

impl<T: Send> fmt::Debug for Channel<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (len, closed) = {
            let state = self.lock();
            (state.values.len(), state.closed)
        };
        formatter
            .debug_struct("Channel")
            .field("len", &len)
            .field("closed", &closed)
            .field("capacity", &self.capacity)
            .field("overflow", &self.overflow)
            .finish()
    }
}

impl<R> From<Result<R, ReceiveError>> for Attempt<R> {
    fn from(result: Result<R, ReceiveError>) -> Self {
        match result {
            Ok(taken) => Self::Done(taken),
            Err(ReceiveError::Closed) => Self::Closed,
            Err(ReceiveError::Empty) => Self::Wait(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::thread;
    use std::time::Duration;

    use super::*;
    use crate::wait::{TimedOut, within};

    fn bounded(capacity: usize) -> Channel<u32> {
        Channel::new(NonZeroUsize::new(capacity), Overflow::Wait)
    }

    const LONG: Duration = Duration::from_secs(20);

    #[test]
    fn threads_pass_every_value_once_and_in_order() {
        const EACH: u32 = 20_000;
        for capacity in [1, 7, 1_000_000] {
            let channel = bounded(capacity);
            let received = thread::scope(|scope| {
                let receivers: Vec<_> = (0..3)
                    .map(|_| {
                        scope.spawn(|| {
                            let mut taken = Vec::new();
                            // Some of these waits are cut short.
                            let mut limit = Duration::from_micros(5);
                            loop {
                                match channel.receive_with(within(limit)) {
                                    Ok(value) => taken.push(value),
                                    Err(WaitError::Closed) => return taken,
                                    Err(WaitError::GaveUp(_)) => {
                                        limit = limit.mul_f32(1.1).min(LONG)
                                    }
                                }
                            }
                        })
                    })
                    .collect();
                let senders: Vec<_> = (0..3)
                    .map(|sender| {
                        let channel = &channel;
                        scope.spawn(move || {
                            for value in 0..EACH {
                                let value = sender * EACH + value;
                                channel.send_with(value, within(LONG)).unwrap();
                            }
                        })
                    })
                    .collect();
                for sender in senders {
                    sender.join().unwrap();
                }
                channel.close();
                let taken = receivers
                    .into_iter()
                    .map(|receiver| receiver.join().unwrap());
                taken.collect::<Vec<_>>()
            });
            for taken in &received {
                for sender in 0..3 {
                    let from = |value: &&u32| **value / EACH == sender;
                    assert!(taken.iter().filter(from).is_sorted());
                }
            }
            let mut all: Vec<u32> = received.into_iter().flatten().collect();
            all.sort_unstable();
            assert!(all.into_iter().eq(0..3 * EACH));
        }
    }

    #[test]
    fn closing_wakes_every_waiter() {
        let (empty, full) = (bounded(1), bounded(1));
        full.try_send(0).unwrap();
        thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    assert_eq!(empty.receive_with(within(LONG)), Err(WaitError::Closed));
                });
                scope.spawn(|| {
                    assert_eq!(full.send_with(1, within(LONG)), Err(WaitError::Closed));
                });
            }
            while empty.lock().receivers.len() < 3 || full.lock().senders.len() < 3 {
                thread::yield_now();
            }
            empty.close();
            full.close();
        });
        assert_eq!(full.try_receive(), Ok(0));
        assert_eq!(full.try_receive(), Err(ReceiveError::Closed));
    }

    #[test]
    fn a_wait_that_gives_up_sends_nothing() {
        let channel = bounded(1);
        channel.try_send(0).unwrap();
        let soon = within(Duration::from_millis(1));
        assert_eq!(channel.send_with(1, soon), Err(WaitError::GaveUp(TimedOut)));
        assert_eq!(
            channel.receive_many_with(NonZeroUsize::MAX, within(LONG)),
            Ok(vec![0])
        );
        assert!(channel.is_empty());
    }

    #[test]
    fn values_that_are_given_back_come_out_first_and_wake_their_receivers() {
        let channel = bounded(3);
        for value in 0..3 {
            channel.try_send(value).unwrap();
        }
        let two = NonZeroUsize::new(2).unwrap();
        let taken = channel.try_receive_many(two).unwrap();
        channel.try_send(3).unwrap();
        channel.give_back(taken.into_iter());
        let all = channel.try_receive_many(NonZeroUsize::MAX);
        assert_eq!(all, Ok(vec![0, 1, 2, 3]));
        thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| channel.receive_with(within(LONG)).unwrap());
            }
            while channel.lock().receivers.len() < 2 {
                thread::yield_now();
            }
            channel.give_back([4, 5].into_iter());
        });
        assert!(channel.is_empty());
    }

    #[test]
    fn a_waiter_that_cannot_be_woken_is_dropped_outside_the_lock() {
        struct Gone(Arc<Channel<u32>>);
        impl Wake for Gone {
            fn wake(&self) -> bool {
                false
            }
        }
        impl Drop for Gone {
            fn drop(&mut self) {
                assert!(self.0.shared.state.try_lock().is_ok());
            }
        }
        let channel = Arc::new(bounded(1));
        for _ in 0..2 {
            let waiter = Waiter {
                place: &mut Place::default(),
                waker: &|| Arc::new(Gone(Arc::clone(&channel))),
            };
            let received = channel.receive_or_wait(Some(waiter));
            assert_eq!(received, Err(ReceiveError::Empty));
        }
        assert_eq!(channel.try_send(0), Ok(None));
    }

    #[test]
    fn an_empty_channel_gives_back_the_room_of_a_burst() {
        let channel = Channel::new(None, Overflow::Wait);
        for value in 0..10 * KEEP {
            channel.try_send(value).unwrap();
        }
        channel.try_receive_many(NonZeroUsize::MAX).unwrap();
        assert_eq!(channel.lock().values.capacity(), 0);
    }
}
