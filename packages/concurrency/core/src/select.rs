//! A wait on several things at once, for whichever is ready first.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::channel::{Channel, ReceiveError};
use crate::tick::Ticks;
use crate::token::Token;
use crate::wait::{self, Attempt, Place, Rest, Sleeper, WaitError, Waiter};

/// Something that `select` waits on.
pub enum Source<'a, T> {
    /// Ready when it has a value.
    Channel(&'a Channel<T>),
    /// Ready when a tick is due.
    Ticks(&'a Ticks),
    /// Ready once it is set, for good.
    Token(&'a Token),
}

/// What `select` received.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Received<T> {
    /// A value from a channel.
    Value(T),
    /// The number of a tick.
    Tick(u64),
    /// The token is set.
    Set,
}

/// When `select` last chose a source, on a clock that counts choices.
///
/// Each choice is given a turn later than that of every source it was made
/// from. So the source with the earliest turn is the one that has gone
/// longest without being chosen. Threads that share a source share its turn.
#[derive(Default)]
pub(crate) struct Turn(AtomicU64);

impl<T> Clone for Source<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Source<'_, T> {}

/// What one look at every source found.
enum Look {
    /// The source to try, and the turn it is to have if it is chosen.
    Ready(usize, u64),
    Nothing,
    /// No value will ever come.
    Ended,
}

impl<T: Send> Source<'_, T> {
    fn turn(&self) -> Option<&Turn> {
        match self {
            Self::Channel(channel) => Some(channel.chosen()),
            Self::Ticks(ticks) => Some(ticks.chosen()),
            Self::Token(_) => None,
        }
    }

    /// Stands in line, unless there is something to receive now, or never
    /// will be again. Returns false if there is something now.
    fn join(&self, waiter: Waiter<'_>) -> bool {
        match self {
            Self::Channel(channel) => channel.join_receivers(waiter),
            Self::Ticks(ticks) => {
                ticks.join(waiter);
                true
            }
            Self::Token(token) => !token.is_set_or_wait(waiter),
        }
    }

    fn leave(&self, place: &mut Place) {
        match self {
            Self::Channel(channel) => channel.leave_receivers(place),
            Self::Ticks(ticks) => ticks.leave(place),
            Self::Token(token) => token.leave(place),
        }
    }

    /// Takes what is there. Another receiver may have been faster.
    fn take(&self, waiter: Option<Waiter<'_>>) -> Result<Received<T>, ReceiveError> {
        match self {
            Self::Channel(channel) => channel.receive_or_wait(waiter).map(Received::Value),
            Self::Ticks(ticks) => ticks.try_receive(Instant::now()).map(Received::Tick),
            Self::Token(_) => Ok(Received::Set),
        }
    }

    /// When it is ready even if nobody wakes those that wait on it.
    fn due(&self) -> Option<Instant> {
        match self {
            Self::Channel(_) => None,
            Self::Ticks(ticks) => (!ticks.is_closed()).then(|| ticks.next_due()),
            Self::Token(token) => token.deadline(),
        }
    }
}

/// Looks at every source once, without a lock.
fn look<T: Send>(sources: &[Source<'_, T>]) -> Look {
    // The earliest turn of a source that is ready, and the source.
    let mut ready: Option<(u64, usize)> = None;
    let mut latest = 0;
    let mut now = None;
    let (mut has_channel, mut channel_is_open, mut other_is_open) = (false, false, false);
    for (index, source) in sources.iter().enumerate() {
        let is_ready = match source {
            Source::Token(token) if token.is_set() => return Look::Ready(index, 0),
            Source::Token(_) => {
                other_is_open = true;
                false
            }
            Source::Ticks(ticks) => {
                other_is_open |= !ticks.is_closed();
                ticks.is_due(*now.get_or_insert_with(Instant::now))
            }
            Source::Channel(channel) => {
                has_channel = true;
                let has_value = channel.has_value();
                channel_is_open |= has_value.is_some();
                has_value.unwrap_or(false)
            }
        };
        if let Some(Turn(turn)) = source.turn() {
            let turn = turn.load(Ordering::Relaxed);
            latest = latest.max(turn);
            if is_ready && ready.is_none_or(|(earliest, _)| turn < earliest) {
                ready = Some((turn, index));
            }
        }
    }
    let is_open = if has_channel {
        channel_is_open
    } else {
        other_is_open
    };
    match ready {
        _ if !is_open => Look::Ended,
        Some((_, index)) => Look::Ready(index, latest + 1),
        None => Look::Nothing,
    }
}

/// Receives from the source that is ready, without waiting. Returns which
/// one it was.
///
/// A token that is set comes first. Then comes the source that has gone
/// longest without being chosen.
///
/// # Errors
///
/// [`ReceiveError::Empty`] if nothing is ready.
/// [`ReceiveError::Closed`] if every channel is closed and empty, or if there
/// are no channels, no tokens, and every timer is closed.
pub fn try_select<T: Send>(
    sources: &[Source<'_, T>],
) -> Result<(usize, Received<T>), ReceiveError> {
    select_or_wait(sources, None)
}

/// As [`try_select`], and if nothing is ready, stands in the line of every
/// source. There is a place for each. The waiter must look again when it is
/// woken, and also at the time that [`due`] gives.
///
/// # Errors
///
/// As for [`try_select`]. Unless it is [`ReceiveError::Empty`], the waiter
/// has left every line.
pub fn select_or_wait<T: Send>(
    sources: &[Source<'_, T>],
    mut waiter: Option<Waiter<'_, [Place]>>,
) -> Result<(usize, Received<T>), ReceiveError> {
    let result = loop {
        // It stands in every line before it looks, so whatever comes after
        // the look wakes it.
        let mut nothing_yet = true;
        if let Some(Waiter { place, waker }) = &mut waiter {
            for (source, place) in sources.iter().zip(place.iter_mut()) {
                nothing_yet &= source.join(Waiter { place, waker });
            }
        }
        match look(sources) {
            Look::Ready(index, turn) => {
                let source = &sources[index];
                let waiter = waiter.as_mut().map(|waiter| Waiter {
                    place: &mut waiter.place[index],
                    waker: waiter.waker,
                });
                // If it fails, another receiver was faster, so look again.
                if let Ok(received) = source.take(waiter) {
                    if let Some(Turn(chosen)) = source.turn() {
                        chosen.store(turn, Ordering::Relaxed);
                    }
                    break Ok((index, received));
                }
            }
            Look::Ended => break Err(ReceiveError::Closed),
            Look::Nothing if nothing_yet => return Err(ReceiveError::Empty),
            // Something came, and went before the look.
            Look::Nothing => {}
        }
    };
    if let Some(waiter) = waiter {
        leave(sources, waiter.place);
    }
    result
}

/// Makes a place in the line of each of `count` sources.
#[must_use]
pub fn places(count: usize) -> Vec<Place> {
    std::iter::repeat_with(Place::default).take(count).collect()
}

/// Takes a waiter that has given up out of every line.
pub fn leave<T: Send>(sources: &[Source<'_, T>], places: &mut [Place]) {
    for (source, place) in sources.iter().zip(places) {
        source.leave(place);
    }
}

/// When the next of the sources is ready, unless something comes sooner:
/// the next tick, or a token's deadline. Nobody wakes a waiter for these.
pub fn due<T: Send>(sources: &[Source<'_, T>]) -> Option<Instant> {
    sources.iter().filter_map(Source::due).min()
}

/// Receives from whichever source is ready first, waiting for one. `sleep` is
/// called whenever the thread has to wait. It must call [`Rest::rest`], and
/// returns an error to end the wait.
///
/// # Errors
///
/// [`WaitError::Closed`] where [`try_select`] gives [`ReceiveError::Closed`],
/// or the error that `sleep` returned.
pub fn select_with<T: Send, E>(
    sources: &[Source<'_, T>],
    sleep: impl FnMut(Rest<'_>) -> Result<(), E>,
) -> Result<(usize, Received<T>), WaitError<E>> {
    let attempt = |waiter: Option<Waiter<'_, Vec<Place>>>| {
        let waiter = waiter.map(|Waiter { place, waker }| Waiter {
            place: place.as_mut_slice(),
            waker,
        });
        match select_or_wait(sources, waiter) {
            Ok(received) => Attempt::Done(received),
            Err(ReceiveError::Closed) => Attempt::Closed,
            Err(ReceiveError::Empty) => Attempt::Wait(due(sources)),
        }
    };
    let ready = || !matches!(look(sources), Look::Nothing);
    let stand = || {
        let has_ticks = sources.iter().any(|s| matches!(s, Source::Ticks(_)));
        let sleeper = if has_ticks {
            Sleeper::exact()
        } else {
            Sleeper::new()
        };
        (sleeper, places(sources.len()))
    };
    wait::wait(attempt, &ready, stand, sleep, |places| {
        leave(sources, places)
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::thread;
    use std::time::Duration;

    use super::*;
    use crate::channel::Overflow;

    const LONG: Duration = Duration::from_secs(20);

    fn channel() -> Channel<u32> {
        Channel::new(None, Overflow::Wait)
    }

    fn within(limit: Duration) -> impl FnMut(Rest<'_>) -> Result<(), &'static str> {
        let until = Some(Instant::now() + limit);
        move |rest| match rest.rest(until, || Ok(false))? {
            true => Ok(()),
            false => Err("too late"),
        }
    }

    #[test]
    fn a_wait_ends_with_whatever_comes_first() {
        let (first, second) = (channel(), channel());
        let hourly = Ticks::new(Instant::now(), 3600.0);
        let token = Token::new(None);
        let sources = [
            Source::Channel(&first),
            Source::Ticks(&hourly),
            Source::Channel(&second),
            Source::Token(&token),
        ];
        let soon = Duration::from_millis(5);
        assert_eq!(
            select_with(&sources, within(soon)),
            Err(WaitError::GaveUp("too late"))
        );
        thread::scope(|scope| {
            scope.spawn(|| {
                thread::sleep(soon);
                second.try_send(7).unwrap();
            });
            let received = select_with(&sources, within(LONG));
            assert_eq!(received, Ok((2, Received::Value(7))));
            scope.spawn(|| {
                thread::sleep(soon);
                token.set();
            });
            let received = select_with(&sources, within(LONG));
            assert_eq!(received, Ok((3, Received::Set)));
        });
        first.try_send(8).unwrap();
        // A set token comes first from now on.
        assert_eq!(try_select(&sources), Ok((3, Received::Set)));
    }

    #[test]
    fn a_tick_and_a_deadline_end_a_wait_that_nobody_wakes() {
        let quiet = channel();
        let start = Instant::now();
        let ticks = Ticks::new(start, 0.02);
        let token = Token::new(Some(start + Duration::from_millis(50)));
        let sources = [
            Source::Token(&token),
            Source::Channel(&quiet),
            Source::Ticks(&ticks),
        ];
        let mut last = 0;
        loop {
            match select_with(&sources, within(LONG)).unwrap() {
                (2, Received::Tick(tick)) => {
                    assert!(tick > last && ticks.due(tick) <= Instant::now());
                    last = tick;
                }
                (0, Received::Set) => break,
                other => panic!("{other:?}"),
            }
        }
        assert!(start.elapsed() >= Duration::from_millis(50));
    }

    #[test]
    fn it_ends_once_no_channel_can_give_more() {
        let (open, closed) = (channel(), channel());
        let ticks = Ticks::new(Instant::now() - LONG, 1.0);
        let token = Token::new(None);
        closed.try_send(1).unwrap();
        closed.close();
        let sources = [
            Source::Channel(&closed),
            Source::Token(&token),
            Source::Channel(&open),
        ];
        assert_eq!(try_select(&sources), Ok((0, Received::Value(1))));
        assert_eq!(try_select(&sources), Err(ReceiveError::Empty));
        thread::scope(|scope| {
            scope.spawn(|| {
                thread::sleep(Duration::from_millis(5));
                open.close();
            });
            assert_eq!(select_with(&sources, within(LONG)), Err(WaitError::Closed));
        });
        // A tick that is due does not keep it going.
        let with_ticks = [Source::Channel(&open), Source::Ticks(&ticks)];
        assert_eq!(try_select(&with_ticks), Err(ReceiveError::Closed));
        // With no channel, it goes on for as long as anything can come.
        let timers: [Source<'_, u32>; 1] = [Source::Ticks(&ticks)];
        assert!(matches!(try_select(&timers), Ok((0, Received::Tick(20..)))));
        ticks.close();
        assert_eq!(try_select(&timers), Err(ReceiveError::Closed));
        let stop: [Source<'_, u32>; 2] = [Source::Ticks(&ticks), Source::Token(&token)];
        assert_eq!(try_select(&stop), Err(ReceiveError::Empty));
    }

    #[test]
    fn a_channel_that_was_cleared_is_empty() {
        let (cleared, closed) = (channel(), channel());
        for channel in [&cleared, &closed] {
            channel.try_send(1).unwrap();
        }
        closed.close();
        for channel in [&cleared, &closed] {
            assert!(channel.clear().eq([1]));
        }
        let select = |channel| try_select(&[Source::Channel(channel)]);
        assert_eq!(select(&cleared), Err(ReceiveError::Empty));
        assert_eq!(select(&closed), Err(ReceiveError::Closed));
    }

    /// A value can be there as a waiter joins the lines, so that it does not
    /// stand in that one, and be gone once it looks. If it slept then, it would
    /// not hear of the end.
    #[test]
    fn a_value_that_comes_and_goes_leaves_no_waiter_asleep() {
        const VALUES: usize = 50_000;
        // On a busy machine, each value can take a millisecond.
        let end = Instant::now() + Duration::from_secs(2);
        let contested = channel();
        thread::scope(|scope| {
            scope.spawn(|| {
                while !contested.is_closed() {
                    // It gives way now and then, for machines with few processors.
                    for _ in 0..200 {
                        let _ = contested.try_receive();
                    }
                    thread::yield_now();
                }
            });
            scope.spawn(|| {
                let sources = [Source::Channel(&contested)];
                let mut result = Ok(());
                while result.is_ok() {
                    result = select_with(&sources, within(LONG)).map(drop);
                }
                assert_eq!(result, Err(WaitError::Closed));
            });
            for _ in (0..VALUES).take_while(|_| Instant::now() < end) {
                contested.try_send(0).unwrap();
                while !contested.is_empty() {
                    for _ in 0..200 {
                        std::hint::spin_loop();
                    }
                    thread::yield_now();
                }
            }
            contested.close();
        });
    }

    #[test]
    fn threads_that_select_and_receive_take_every_value_once() {
        const EACH: u32 = 10_000;
        let bounded = |capacity| Channel::new(NonZeroUsize::new(capacity), Overflow::Wait);
        let channels = [channel(), bounded(1), bounded(10)];
        let sources: Vec<_> = channels.iter().map(Source::Channel).collect();
        let mut all = thread::scope(|scope| {
            let mut receivers = Vec::new();
            for receiver in 0..4 {
                let (sources, channels) = (&sources, &channels);
                receivers.push(scope.spawn(move || {
                    let mut taken = Vec::new();
                    // Some of these waits are cut short.
                    let mut limit = Duration::from_micros(5);
                    loop {
                        let result = if receiver == 3 {
                            channels[1].receive_with(within(limit)).map(Received::Value)
                        } else {
                            select_with(sources, within(limit)).map(|(_, received)| received)
                        };
                        match result {
                            Ok(Received::Value(value)) => taken.push(value),
                            Ok(other) => panic!("{other:?}"),
                            Err(WaitError::Closed) => return taken,
                            Err(WaitError::GaveUp(_)) => limit = limit.mul_f32(1.1).min(LONG),
                        }
                    }
                }));
            }
            let senders: Vec<_> = (0..6)
                .map(|sender| {
                    let channel = &channels[sender as usize % 3];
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
            for channel in &channels {
                channel.close();
            }
            let taken = receivers
                .into_iter()
                .map(|receiver| receiver.join().unwrap());
            taken.collect::<Vec<_>>().concat()
        });
        all.sort_unstable();
        assert!(all.into_iter().eq(0..6 * EACH));
    }
}
