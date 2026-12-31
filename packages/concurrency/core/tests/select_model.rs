//! `select` against a plain model, and with waiters that proptest moves one
//! step at a time, so that every order of events can come up. It generates
//! the steps from a fixed seed, so every run is the same.

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use aloy_concurrency_core::channel::{Channel, Overflow, ReceiveError, SendError};
use aloy_concurrency_core::select::{Received, Source, leave, places, select_or_wait, try_select};
use aloy_concurrency_core::token::Token;
use aloy_concurrency_core::wait::{Place, Waiter, Wake};
use proptest::prelude::*;
use proptest::sample::subsequence;
use proptest::test_runner::{Config, RngSeed};

const CHANNELS: usize = 3;
const WAITERS: usize = 6;

fn config() -> Config {
    Config {
        cases: 2000,
        rng_seed: RngSeed::Fixed(0),
        failure_persistence: None,
        ..Config::default()
    }
}

fn channels(capacity: Option<usize>) -> Vec<Channel<u32>> {
    let capacity = capacity.and_then(NonZeroUsize::new);
    (0..CHANNELS)
        .map(|_| Channel::new(capacity, Overflow::Wait))
        .collect()
}

#[derive(Clone, Debug)]
enum Call {
    Send(usize),
    Close(usize),
    Receive(usize),
    Set,
    Select,
}

fn call() -> impl Strategy<Value = Call> {
    prop_oneof![
        20 => (0..CHANNELS).prop_map(Call::Send),
        2 => (0..CHANNELS).prop_map(Call::Close),
        2 => (0..CHANNELS).prop_map(Call::Receive),
        1 => Just(Call::Set),
        20 => Just(Call::Select),
    ]
}

/// Some of the channels, in any order.
fn group() -> impl Strategy<Value = Vec<usize>> {
    subsequence((0..CHANNELS).collect::<Vec<_>>(), 1..=CHANNELS).prop_shuffle()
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

/// What a waiter waits for.
#[derive(Clone, Debug)]
enum Wants {
    /// To receive from one of these channels, or to be told to stop.
    Any { group: Vec<usize>, token: bool },
    /// To send to this one.
    Room(usize),
}

struct Waiting {
    bell: Arc<Bell>,
    wants: Wants,
    places: Vec<Place>,
    value: u32,
}

impl Waiting {
    fn is_awake(&self) -> bool {
        self.bell.woken.load(Ordering::Relaxed)
    }

    fn receives_from(&self, channel: usize) -> bool {
        matches!(&self.wants, Wants::Any { group, .. } if group.contains(&channel))
    }

    fn sends_to(&self, channel: usize) -> bool {
        matches!(self.wants, Wants::Room(wanted) if wanted == channel)
    }
}

#[derive(Clone, Debug)]
enum Step {
    /// A waiter arrives. It may be out of reach.
    Arrive { wants: Wants, gone: bool },
    /// A waiter that has been woken looks again.
    Run(usize),
    /// A waiter gives up, whether or not it has been woken.
    GiveUp(usize),
    /// A call that does not wait gets in first.
    Barge(Call),
}

fn wants() -> impl Strategy<Value = Wants> {
    prop_oneof![
        3 => (group(), any::<bool>()).prop_map(|(group, token)| Wants::Any { group, token }),
        2 => (0..CHANNELS).prop_map(Wants::Room),
    ]
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        10 => (wants(), proptest::bool::weighted(0.1))
            .prop_map(|(wants, gone)| Step::Arrive { wants, gone }),
        12 => (0..WAITERS).prop_map(Step::Run),
        4 => (0..WAITERS).prop_map(Step::GiveUp),
        10 => call().prop_map(Step::Barge),
    ]
}

/// The channels and the token under test, and what went through each channel.
struct World {
    channels: Vec<Channel<u32>>,
    token: Token,
    sent: Vec<Vec<u32>>,
    received: Vec<Vec<u32>>,
}

impl World {
    fn new(capacity: Option<usize>) -> Self {
        Self {
            channels: channels(capacity),
            token: Token::new(None),
            sent: vec![Vec::new(); CHANNELS],
            received: vec![Vec::new(); CHANNELS],
        }
    }

    fn sources(&self, group: &[usize], token: bool) -> Vec<Source<'_, u32>> {
        let channels = group
            .iter()
            .map(|&index| Source::Channel(&self.channels[index]));
        channels
            .chain(token.then_some(Source::Token(&self.token)))
            .collect()
    }

    /// One try of a waiter's call. Returns whether it is over.
    fn attempt(&mut self, waiting: &mut Waiting) -> bool {
        waiting.bell.woken.store(false, Ordering::Relaxed);
        let bell = waiting.bell.clone();
        let waker: &dyn Fn() -> Arc<dyn Wake> = &|| bell.clone();
        match &waiting.wants {
            Wants::Any { group, token } => {
                let sources = self.sources(group, *token);
                let waiter = Waiter {
                    place: waiting.places.as_mut_slice(),
                    waker,
                };
                match select_or_wait(&sources, Some(waiter)) {
                    Ok((index, Received::Value(value))) => {
                        self.received[group[index]].push(value);
                        true
                    }
                    Ok((_, received)) => received == Received::Set,
                    Err(error) => error == ReceiveError::Closed,
                }
            }
            &Wants::Room(index) => {
                let waiter = Waiter {
                    place: &mut waiting.places[0],
                    waker,
                };
                match self.channels[index].send_or_wait(waiting.value, Some(waiter)) {
                    Ok(_) => {
                        self.sent[index].push(waiting.value);
                        true
                    }
                    Err(error) => matches!(error, SendError::Closed(_)),
                }
            }
        }
    }

    fn give_up(&self, waiting: &mut Waiting) {
        match &waiting.wants {
            Wants::Any { group, token } => {
                leave(&self.sources(group, *token), &mut waiting.places);
            }
            &Wants::Room(index) => self.channels[index].leave_senders(&mut waiting.places[0]),
        }
    }

    fn barge(&mut self, call: &Call, value: u32) {
        match *call {
            Call::Send(index) => {
                if self.channels[index].try_send(value).is_ok() {
                    self.sent[index].push(value);
                }
            }
            Call::Close(index) => self.channels[index].close(),
            Call::Receive(index) => {
                self.received[index].extend(self.channels[index].try_receive());
            }
            Call::Set => self.token.set(),
            Call::Select => {
                let found = try_select(&self.sources(&[0, 1, 2], false));
                if let Ok((index, Received::Value(value))) = found {
                    self.received[index].push(value);
                }
            }
        }
    }
}

proptest! {
    #![proptest_config(config())]

    /// A set token comes first, then the channel that has gone longest
    /// without being chosen, and the end only once every channel has ended.
    #[test]
    fn calls_that_do_not_wait_match_a_plain_model(
        order in Just((0..CHANNELS).collect::<Vec<_>>()).prop_shuffle(),
        token_at in 0..=CHANNELS,
        calls in proptest::collection::vec(call(), 1..80),
    ) {
        let world = World::new(None);
        let mut sources = world.sources(&order, false);
        sources.insert(token_at, Source::Token(&world.token));
        let mut values = vec![VecDeque::new(); CHANNELS];
        let mut closed = [false; CHANNELS];
        let mut chosen = [0; CHANNELS];
        let mut is_set = false;
        for (value, call) in (0u32..).zip(calls) {
            match call {
                Call::Send(index) => {
                    if world.channels[index].try_send(value).is_ok() {
                        values[index].push_back(value);
                    }
                }
                Call::Close(index) => {
                    world.channels[index].close();
                    closed[index] = true;
                }
                Call::Receive(index) => {
                    let taken = world.channels[index].try_receive().ok();
                    prop_assert_eq!(taken, values[index].pop_front());
                }
                Call::Set => {
                    world.token.set();
                    is_set = true;
                }
                Call::Select => {
                    let ready = order.iter().copied().filter(|&index| !values[index].is_empty());
                    let expected = if is_set {
                        Ok((token_at, Received::Set))
                    } else if let Some(index) = ready.min_by_key(|&index| chosen[index]) {
                        chosen[index] = value + 1;
                        let at = order.iter().position(|&other| other == index).unwrap();
                        let value = values[index].pop_front().unwrap();
                        Ok((at + usize::from(at >= token_at), Received::Value(value)))
                    } else if closed == [true; CHANNELS] {
                        Err(ReceiveError::Closed)
                    } else {
                        Err(ReceiveError::Empty)
                    };
                    prop_assert_eq!(try_select(&sources), expected);
                }
            }
        }
    }

    /// Even when calls differ in what they wait on, no channel that has a
    /// value is passed over twice for the same other one.
    #[test]
    fn no_channel_is_starved(
        groups in proptest::collection::vec(group(), 1..60),
        counts in proptest::collection::vec(0..20usize, CHANNELS),
    ) {
        let world = World::new(None);
        for (channel, count) in world.channels.iter().zip(counts) {
            for _ in 0..count {
                channel.try_send(0).unwrap();
            }
        }
        let mut passed_over_for = vec![Vec::new(); CHANNELS];
        for group in groups {
            let had: Vec<usize> = group.iter().copied()
                .filter(|&index| !world.channels[index].is_empty()).collect();
            let Ok((at, _)) = try_select(&world.sources(&group, false)) else { continue };
            let winner = group[at];
            passed_over_for[winner].clear();
            for loser in had.into_iter().filter(|&loser| loser != winner) {
                prop_assert!(!passed_over_for[loser].contains(&winner));
                passed_over_for[loser].push(winner);
            }
        }
    }

    /// Nothing that a waiter could have is left while it sleeps, and every
    /// value comes out once and in order, whoever gives up and when.
    #[test]
    fn no_waiter_sleeps_through_what_it_waits_for(
        capacity in proptest::option::weighted(0.8, 1..3usize),
        steps in proptest::collection::vec(step(), 1..100),
    ) {
        let mut world = World::new(capacity);
        let mut waiting: Vec<Waiting> = Vec::new();
        for (value, step) in (0u32..).zip(steps) {
            match step {
                Step::Arrive { wants, gone } => {
                    let bell = Arc::new(Bell { woken: AtomicBool::new(false), gone });
                    let mut arrived = Waiting { bell, wants, places: places(CHANNELS + 1), value };
                    if waiting.len() < WAITERS && !world.attempt(&mut arrived) {
                        waiting.push(arrived);
                    }
                }
                Step::Run(index) => {
                    let ready = waiting.get(index).is_some_and(Waiting::is_awake);
                    if ready && world.attempt(&mut waiting[index]) {
                        waiting.remove(index);
                    }
                }
                Step::GiveUp(index) if index < waiting.len() => {
                    world.give_up(&mut waiting.remove(index));
                }
                Step::GiveUp(_) => {}
                Step::Barge(call) => world.barge(&call, value),
            }
            // Each waiter still asleep has nothing to wake for, unless
            // enough others are awake to take it all.
            let reachable = || waiting.iter().filter(|waiting| !waiting.bell.gone);
            for (index, channel) in world.channels.iter().enumerate() {
                let count = |of: &dyn Fn(&Waiting) -> bool| {
                    let (awake, asleep): (Vec<_>, Vec<_>) =
                        reachable().filter(|waiting| of(waiting)).partition(|w| w.is_awake());
                    (awake.len(), asleep.len())
                };
                let (awake, asleep) = count(&|waiting| waiting.receives_from(index));
                prop_assert!(asleep == 0 || channel.len() <= awake);
                let (awake, asleep) = count(&|waiting| waiting.sends_to(index));
                let room = capacity.map_or(usize::MAX, |capacity| capacity - channel.len());
                prop_assert!(asleep == 0 || room <= awake && !channel.is_closed());
            }
            for asleep in reachable().filter(|waiting| !waiting.is_awake()) {
                if let Wants::Any { group, token } = &asleep.wants {
                    prop_assert!(!(*token && world.token.is_set()));
                    prop_assert!(group.iter().any(|&index| !world.channels[index].is_closed()));
                }
            }
        }
        for (index, channel) in world.channels.iter().enumerate() {
            while let Ok(value) = channel.try_receive() {
                world.received[index].push(value);
            }
        }
        prop_assert_eq!(world.received, world.sent);
    }
}
