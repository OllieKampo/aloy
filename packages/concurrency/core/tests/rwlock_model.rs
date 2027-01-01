//! The read-write lock with waiters that proptest moves one step at a time, so
//! that every order of events can come up. It generates the steps from a fixed
//! seed, so every run is the same.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use aloy_concurrency_core::rwlock::{Access, Holder, RwLock};
use aloy_concurrency_core::wait::{Place, Waiter, Wake};
use proptest::prelude::*;
use proptest::sample::Index;
use proptest::test_runner::{Config, RngSeed};

fn config() -> Config {
    Config {
        cases: 4000,
        rng_seed: RngSeed::Fixed(0),
        failure_persistence: None,
        ..Config::default()
    }
}

/// Stands for a thread or a task. The test decides when it runs.
struct Bell {
    woken: AtomicBool,
    /// A task whose event loop has stopped. It can still look of its own
    /// accord, once the loop runs again.
    out_of_reach: bool,
}

impl Wake for Bell {
    fn wake(&self) -> bool {
        !self.out_of_reach && !self.woken.swap(true, Ordering::Relaxed)
    }
}

struct Waiting {
    access: Access,
    bell: Arc<Bell>,
    place: Place,
    /// How many writers that came later have gone ahead of it.
    passed: usize,
    /// How many times it has been its turn.
    turns: usize,
}

impl Waiting {
    fn is_awake(&self) -> bool {
        self.bell.woken.load(Ordering::Relaxed)
    }
}

#[derive(Clone, Debug)]
enum Step {
    /// Somebody asks, and waits if the lock is not free.
    Arrive { access: Access, out_of_reach: bool },
    /// Somebody asks and does not wait.
    Try(Access),
    /// A waiter that has been woken, or is out of reach, looks again.
    Look(Index),
    /// A waiter gives up, whether or not it has been woken.
    GiveUp(Index),
    /// One that holds the lock lets go of it.
    Exit(Index),
}

fn access() -> impl Strategy<Value = Access> {
    prop_oneof![Just(Access::Read), Just(Access::Write)]
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        5 => (access(), prop::bool::weighted(0.1))
            .prop_map(|(access, out_of_reach)| Step::Arrive { access, out_of_reach }),
        2 => access().prop_map(Step::Try),
        6 => any::<Index>().prop_map(Step::Look),
        1 => any::<Index>().prop_map(Step::GiveUp),
        5 => any::<Index>().prop_map(Step::Exit),
    ]
}

/// The lock, and everybody who has asked for it, each a task with a number.
#[derive(Default)]
struct World {
    lock: RwLock,
    holding: BTreeMap<usize, Access>,
    waiting: BTreeMap<usize, Waiting>,
    arrived: usize,
}

impl World {
    fn next_number(&mut self) -> usize {
        self.arrived += 1;
        self.arrived
    }

    /// Whether a writer waits that has not been passed over as out of reach.
    fn waits_to_write(&self) -> bool {
        self.waiting
            .values()
            .any(|waiter| waiter.access == Access::Write && !waiter.bell.out_of_reach)
    }

    fn enters(&mut self, number: usize, access: Access) {
        // One alone to write, or any number to read.
        assert!(
            self.holding
                .values()
                .all(|other| (*other, access) == (Access::Read, Access::Read)),
            "{access:?} beside {:?}",
            self.holding
        );
        if access == Access::Write {
            for (other, waiter) in &mut self.waiting {
                if waiter.access == Access::Write && *other < number {
                    waiter.passed += usize::from(waiter.turns > 0);
                    assert!(waiter.passed <= 1, "a writer was passed over twice");
                }
            }
        }
        self.holding.insert(number, access);
    }

    /// One that waits, or has just arrived, looks once.
    fn look(&mut self, number: usize, mut waiter: Waiting) {
        let was_woken = waiter.bell.woken.swap(false, Ordering::Relaxed);
        waiter.turns += usize::from(was_woken);
        let bell = waiter.bell.clone();
        let waker = || -> Arc<dyn Wake> { bell.clone() };
        let entered = self.lock.enter_or_wait(
            waiter.access,
            Holder::task(number),
            Some(Waiter {
                place: &mut waiter.place,
                waker: &waker,
            }),
        );
        if entered == Ok(true) {
            self.enters(number, waiter.access);
        } else {
            assert_eq!(entered, Ok(false));
            assert!(
                !(was_woken && waiter.access == Access::Read),
                "a reader was woken for nothing"
            );
            self.waiting.insert(number, waiter);
        }
    }

    /// Those on one side that have been woken and have not looked yet.
    fn awake(&self, access: Access) -> Vec<usize> {
        let waiters = self.waiting.iter();
        waiters
            .filter(|(_, waiter)| waiter.access == access && waiter.is_awake())
            .map(|(number, _)| *number)
            .collect()
    }

    /// Whether anybody on one side waits and has not been woken, of those that
    /// can be.
    fn sleeps(&self, access: Access) -> bool {
        self.waiting.values().any(|waiter| {
            waiter.access == access && !waiter.is_awake() && !waiter.bell.out_of_reach
        })
    }

    fn step(&mut self, step: &Step) {
        let writers_awake = self.awake(Access::Write);
        let pick = |index: &Index, numbers: Vec<usize>| {
            (!numbers.is_empty()).then(|| *index.get(&numbers))
        };
        match step {
            Step::Arrive {
                access,
                out_of_reach,
            } => {
                let number = self.next_number();
                let writer_waits = self.waits_to_write();
                let waiter = Waiting {
                    access: *access,
                    bell: Arc::new(Bell {
                        woken: AtomicBool::new(false),
                        out_of_reach: *out_of_reach,
                    }),
                    place: Place::default(),
                    passed: 0,
                    turns: 0,
                };
                self.look(number, waiter);
                if writer_waits && *access == Access::Read {
                    assert!(!self.holding.contains_key(&number), "a reader got ahead");
                }
            }
            Step::Try(access) => {
                let number = self.next_number();
                let holder = Holder::task(number);
                if self.lock.enter_or_wait(*access, holder, None) == Ok(true) {
                    self.enters(number, *access);
                }
            }
            Step::Look(index) => {
                let able = |waiter: &Waiting| waiter.is_awake() || waiter.bell.out_of_reach;
                let numbers = self.waiting.iter().filter(|(_, waiter)| able(waiter));
                if let Some(number) = pick(index, numbers.map(|(number, _)| *number).collect()) {
                    let waiter = self.waiting.remove(&number).unwrap();
                    self.look(number, waiter);
                }
            }
            Step::GiveUp(index) => {
                if let Some(number) = pick(index, self.waiting.keys().copied().collect()) {
                    let mut waiter = self.waiting.remove(&number).unwrap();
                    self.lock.leave(waiter.access, &mut waiter.place);
                }
            }
            Step::Exit(index) => {
                if let Some(number) = pick(index, self.holding.keys().copied().collect()) {
                    let access = self.holding.remove(&number).unwrap();
                    self.lock.exit(access, Holder::task(number));
                    // It is the readers' turn, whoever else waits.
                    assert!(access == Access::Read || !self.sleeps(Access::Read));
                }
            }
        }
        // Nobody is woken in vain, save a writer that a newer one passes.
        let woken = self.awake(Access::Write);
        assert!(woken.len() <= 1, "two writers were woken");
        if woken != writers_awake && !woken.is_empty() {
            assert!(self.holding.is_empty() && self.awake(Access::Read).is_empty());
        }
        self.check();
    }

    fn check(&self) {
        let writes = self.holding.values().any(|held| *held == Access::Write);
        let readers = self.holding.len() - usize::from(writes);
        assert_eq!(self.lock.holders(), (readers, writes));
        // One that is out of reach is not counted once it has been passed over.
        let out_of_reach = |waiter: &&Waiting| waiter.bell.out_of_reach;
        let gone = self.waiting.values().filter(out_of_reach).count();
        let waiting = self.waiting.len();
        assert!((waiting - gone..=waiting).contains(&self.lock.waiting()));
        let sleeps = self.sleeps(Access::Read) || self.sleeps(Access::Write);
        if self.holding.is_empty() && sleeps {
            let awake = self.waiting.values().any(Waiting::is_awake);
            assert!(awake, "the lock is free, and all who wait for it sleep");
        }
        // Nothing holds readers back but a writer. One that is out of reach does
        // too, until its turn comes.
        let mut waiters = self.waiting.values();
        if !writes && waiters.all(|waiter| waiter.access == Access::Read) {
            assert!(!self.sleeps(Access::Read), "readers wait for nobody");
        }
    }

    /// Lets everybody finish. Each that waits gets the lock.
    fn finish(&mut self) {
        self.waiting.retain(|_, waiter| {
            let stays = !waiter.bell.out_of_reach;
            if !stays {
                self.lock.leave(waiter.access, &mut waiter.place);
            }
            stays
        });
        self.check();
        while !self.waiting.is_empty() || !self.holding.is_empty() {
            let held: Vec<_> = self.holding.keys().copied().collect();
            for number in held {
                let access = self.holding.remove(&number).unwrap();
                self.lock.exit(access, Holder::task(number));
                self.check();
            }
            let awake: Vec<_> = self
                .waiting
                .iter()
                .filter_map(|(number, waiter)| waiter.is_awake().then_some(*number))
                .collect();
            for number in awake {
                let waiter = self.waiting.remove(&number).unwrap();
                self.look(number, waiter);
                self.check();
            }
        }
    }
}

proptest! {
    #![proptest_config(config())]

    #[test]
    fn it_admits_many_or_one_and_loses_no_wake_up(steps in prop::collection::vec(step(), 1..60)) {
        let mut world = World::default();
        for step in &steps {
            world.step(step);
        }
        world.finish();
    }
}
