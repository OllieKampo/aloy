//! `Channel` against a queue written plainly, and with waiters that proptest
//! moves one step at a time, so that every order of events can come up. It
//! generates the steps from a fixed seed, so every run is the same.

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use aloy_concurrency_core::channel::{Channel, Overflow, ReceiveError, SendError};
use aloy_concurrency_core::wait::{Place, Waiter, Wake};
use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed};

const WAITERS: usize = 5;

#[derive(Clone, Debug)]
enum Call {
    Send,
    Receive,
    ReceiveMany(usize),
    Close,
}

fn call() -> impl Strategy<Value = Call> {
    prop_oneof![
        20 => Just(Call::Send),
        12 => Just(Call::Receive),
        6 => (1..5usize).prop_map(Call::ReceiveMany),
        1 => Just(Call::Close),
    ]
}

fn config() -> Config {
    Config {
        cases: 2000,
        rng_seed: RngSeed::Fixed(0),
        failure_persistence: None,
        ..Config::default()
    }
}

fn kinds() -> impl Strategy<Value = (Option<usize>, Overflow)> {
    let overflow = prop_oneof![Just(Overflow::Wait), Just(Overflow::DropOldest)];
    (proptest::option::weighted(0.8, 1..4usize), overflow)
}

fn channel((capacity, overflow): (Option<usize>, Overflow)) -> Channel<u32> {
    Channel::new(capacity.and_then(NonZeroUsize::new), overflow)
}

/// Stands for a thread or a task. The test decides when it runs.
struct Bell {
    woken: AtomicBool,
    /// A task whose event loop has closed.
    gone: bool,
}

impl Wake for Bell {
    fn wake(&self) -> bool {
        !self.gone && !self.woken.swap(true, Ordering::Relaxed)
    }
}

struct Waiting {
    bell: Arc<Bell>,
    place: Place,
    sends: Option<u32>,
}

#[derive(Clone, Debug)]
enum Step {
    /// A waiter arrives. It sends or receives, and may be out of reach.
    Arrive { sends: bool, gone: bool },
    /// A waiter that has been woken looks again.
    Run(usize),
    /// A waiter gives up, whether or not it has been woken.
    GiveUp(usize),
    /// A call that does not wait gets in first.
    Barge(Call),
    /// A receiver takes values, and is interrupted before it can keep them.
    Take(usize),
    /// It gives them back.
    GiveBack,
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        10 => (any::<bool>(), proptest::bool::weighted(0.1))
            .prop_map(|(sends, gone)| Step::Arrive { sends, gone }),
        10 => (0..WAITERS).prop_map(Step::Run),
        4 => (0..WAITERS).prop_map(Step::GiveUp),
        10 => call().prop_map(Step::Barge),
        2 => (1..4usize).prop_map(Step::Take),
        4 => Just(Step::GiveBack),
    ]
}

/// What was sent and what came out, to compare at the end.
#[derive(Default)]
struct Record {
    sent: Vec<u32>,
    received: Vec<u32>,
}

/// One try of a waiter's call. Returns whether it is over.
fn attempt(channel: &Channel<u32>, waiting: &mut Waiting, record: &mut Record) -> bool {
    waiting.bell.woken.store(false, Ordering::Relaxed);
    let bell = waiting.bell.clone();
    let waiter = Some(Waiter {
        place: &mut waiting.place,
        waker: &|| bell.clone(),
    });
    if let Some(value) = waiting.sends {
        match channel.send_or_wait(value, waiter) {
            Ok(dropped) => {
                record.sent.push(value);
                record.received.extend(dropped);
                true
            }
            Err(error) => matches!(error, SendError::Closed(_)),
        }
    } else {
        match channel.receive_or_wait(waiter) {
            Ok(value) => {
                record.received.push(value);
                true
            }
            Err(error) => error == ReceiveError::Closed,
        }
    }
}

proptest! {
    #![proptest_config(config())]

    #[test]
    fn calls_that_do_not_wait_match_a_plain_queue(
        kind in kinds(),
        calls in proptest::collection::vec(call(), 1..60),
    ) {
        let channel = channel(kind);
        let (capacity, overflow) = kind;
        let mut model = VecDeque::new();
        let mut closed = false;
        let nothing = |closed| if closed { ReceiveError::Closed } else { ReceiveError::Empty };
        for (value, call) in (0u32..).zip(calls) {
            match call {
                Call::Send => {
                    let full = capacity.is_some_and(|capacity| model.len() == capacity);
                    let expected = if closed {
                        Err(SendError::Closed(value))
                    } else if full && overflow == Overflow::Wait {
                        Err(SendError::Full(value))
                    } else {
                        let dropped = if full { model.pop_front() } else { None };
                        model.push_back(value);
                        Ok(dropped)
                    };
                    prop_assert_eq!(channel.try_send(value), expected);
                }
                Call::Receive => {
                    let expected = model.pop_front().ok_or(nothing(closed));
                    prop_assert_eq!(channel.try_receive(), expected);
                }
                Call::ReceiveMany(limit) => {
                    let taken: Vec<u32> = model.drain(..limit.min(model.len())).collect();
                    let expected = if taken.is_empty() { Err(nothing(closed)) } else { Ok(taken) };
                    let limit = NonZeroUsize::new(limit).unwrap();
                    prop_assert_eq!(channel.try_receive_many(limit), expected);
                }
                Call::Close => {
                    channel.close();
                    closed = true;
                }
            }
            prop_assert_eq!((channel.len(), channel.is_closed()), (model.len(), closed));
            let has_value = (!closed || !model.is_empty()).then_some(!model.is_empty());
            prop_assert_eq!(channel.has_value(), has_value);
            let full = !closed && overflow == Overflow::Wait && capacity == Some(model.len());
            prop_assert_eq!(channel.has_room(), !full);
        }
    }

    /// Nothing that a waiter could have is left while it sleeps, and every
    /// value comes out once and in order, whoever gives up and when.
    #[test]
    fn no_waiter_sleeps_through_what_it_waits_for(
        kind in kinds(),
        steps in proptest::collection::vec(step(), 1..80),
    ) {
        let channel = channel(kind);
        let mut waiting: Vec<Waiting> = Vec::new();
        let mut record = Record::default();
        let mut held = Vec::new();
        let mut overtaken = false;
        for (value, step) in (0u32..).zip(steps) {
            let before = record.received.len();
            match step {
                Step::Arrive { sends, gone } => {
                    let bell = Arc::new(Bell { woken: AtomicBool::new(false), gone });
                    let mut arrived = Waiting {
                        place: Place::default(),
                        bell,
                        sends: sends.then_some(value),
                    };
                    if waiting.len() < WAITERS && !attempt(&channel, &mut arrived, &mut record) {
                        waiting.push(arrived);
                    }
                }
                Step::Run(index) => {
                    let ready = waiting.get(index).is_some_and(|w| w.bell.woken.load(Ordering::Relaxed));
                    if ready && attempt(&channel, &mut waiting[index], &mut record) {
                        waiting.remove(index);
                    }
                }
                Step::GiveUp(index) if index < waiting.len() => {
                    let mut leaver = waiting.remove(index);
                    if leaver.sends.is_some() {
                        channel.leave_senders(&mut leaver.place);
                    } else {
                        channel.leave_receivers(&mut leaver.place);
                    }
                }
                Step::GiveUp(_) => {}
                Step::Barge(Call::Send) => {
                    if let Ok(dropped) = channel.try_send(value) {
                        record.sent.push(value);
                        record.received.extend(dropped);
                    }
                }
                Step::Barge(Call::Receive) => record.received.extend(channel.try_receive()),
                Step::Barge(Call::ReceiveMany(limit)) => {
                    let taken = channel.try_receive_many(NonZeroUsize::new(limit).unwrap());
                    record.received.extend(taken.into_iter().flatten());
                }
                Step::Barge(Call::Close) => channel.close(),
                Step::Take(limit) if held.is_empty() => {
                    let taken = channel.try_receive_many(NonZeroUsize::new(limit).unwrap());
                    held = taken.unwrap_or_default();
                }
                Step::Take(_) => {}
                Step::GiveBack => channel.give_back(held.drain(..)),
            }
            overtaken |= !held.is_empty() && record.received.len() > before;
            // Each waiter still asleep has nothing to wake for, unless
            // enough others are awake to take it all.
            let of = |sends: bool| {
                let side = waiting.iter().filter(move |w| w.sends.is_some() == sends && !w.bell.gone);
                let (awake, asleep): (Vec<_>, Vec<_>) =
                    side.partition(|w| w.bell.woken.load(Ordering::Relaxed));
                (awake.len(), asleep.len())
            };
            let (awake, asleep) = of(false);
            prop_assert!(asleep == 0 || channel.len() <= awake && !channel.is_closed());
            let (awake, asleep) = of(true);
            let room = kind.0.map_or(usize::MAX, |capacity| capacity.saturating_sub(channel.len()));
            prop_assert!(asleep == 0 || room <= awake && !channel.is_closed());
        }
        channel.give_back(held.drain(..));
        while let Ok(value) = channel.try_receive() {
            record.received.push(value);
        }
        if overtaken {
            // Later values came out before those that were given back.
            record.received.sort_unstable();
            record.sent.sort_unstable();
        }
        prop_assert_eq!(record.received, record.sent);
    }
}
