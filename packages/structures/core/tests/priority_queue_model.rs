//! `PriorityQueue` against a model that finds the next item by scanning a
//! list. proptest generates the operations from a fixed seed, so every run
//! is the same, and shrinks any failure to the shortest sequence that fails.

use std::cmp::Ordering;

use aloy_structures_core::number::Number;
use aloy_structures_core::priority::{Kind, Priority};
use aloy_structures_core::priority_queue::{KindError, PriorityQueue, Ties};
use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed};

const IDS: usize = 12;

#[derive(Clone, Debug)]
enum Op {
    Push(usize, Priority),
    PushMany(Vec<(usize, Priority)>),
    Pop,
    Remove(usize),
    PopMany(usize),
    PopThrough(Priority),
    Clear,
    /// Rebuild the queue from its push order and compare.
    Rebuild,
}

/// Few distinct values, mixing ints and floats, so ties and int-float
/// equalities are common.
fn number() -> impl Strategy<Value = Number> {
    prop_oneof![
        (-1_i64..=2).prop_map(Number::from),
        prop::sample::select(vec![0.0, 0.5, 1.0, -1.5])
            .prop_map(|f| Number::try_from(f).expect("not NaN")),
    ]
}

fn priority_of(kind: Kind) -> BoxedStrategy<Priority> {
    match kind {
        Kind::Number => number().prop_map(Priority::Number).boxed(),
        Kind::Tuple => prop::collection::vec(number(), 0..3)
            .prop_map(|numbers| Priority::Tuple(numbers.into()))
            .boxed(),
    }
}

fn other(kind: Kind) -> Kind {
    match kind {
        Kind::Number => Kind::Tuple,
        Kind::Tuple => Kind::Number,
    }
}

/// Mostly the run's kind. Sometimes the other, which the queue must refuse
/// unless it is empty.
fn priority(kind: Kind) -> impl Strategy<Value = Priority> {
    prop_oneof![19 => priority_of(kind), 1 => priority_of(other(kind))]
}

fn op(kind: Kind) -> impl Strategy<Value = Op> {
    prop_oneof![
        40 => (0..IDS, priority(kind)).prop_map(|(id, p)| Op::Push(id, p)),
        10 => prop::collection::vec((0..IDS, priority(kind)), 0..4).prop_map(Op::PushMany),
        15 => Just(Op::Pop),
        10 => (0..IDS).prop_map(Op::Remove),
        8 => (0_usize..4).prop_map(Op::PopMany),
        8 => priority(kind).prop_map(Op::PopThrough),
        2 => Just(Op::Clear),
        7 => Just(Op::Rebuild),
    ]
}

fn case() -> impl Strategy<Value = (bool, Ties, Vec<Op>)> {
    let ties = prop_oneof![Just(Ties::Fifo), Just(Ties::Lifo)];
    let kind = prop_oneof![Just(Kind::Number), Just(Kind::Tuple)];
    (any::<bool>(), ties, kind).prop_flat_map(|(reverse, ties, kind)| {
        (
            Just(reverse),
            Just(ties),
            prop::collection::vec(op(kind), 0..400),
        )
    })
}

/// The reference: a list scanned in full for every pop.
struct Model {
    entries: Vec<(usize, Priority, u64)>,
    next_seq: u64,
    reverse: bool,
    ties: Ties,
}

impl Model {
    fn kind(&self) -> Option<Kind> {
        self.entries.first().map(|(_, p, _)| p.kind())
    }

    fn check(&self, kind: Kind) -> Result<(), KindError> {
        match self.kind() {
            Some(queued) if queued != kind => Err(KindError {
                queued,
                offered: kind,
            }),
            _ => Ok(()),
        }
    }

    fn comes_first(&self, a: &(usize, Priority, u64), b: &(usize, Priority, u64)) -> bool {
        let by_priority = if self.reverse {
            b.1.cmp(&a.1)
        } else {
            a.1.cmp(&b.1)
        };
        match by_priority {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => match self.ties {
                Ties::Fifo => a.2 < b.2,
                Ties::Lifo => a.2 > b.2,
            },
        }
    }

    fn first(&self) -> Option<usize> {
        let mut best = None;
        for index in 0..self.entries.len() {
            if best.is_none_or(|b: usize| self.comes_first(&self.entries[index], &self.entries[b]))
            {
                best = Some(index);
            }
        }
        best
    }

    fn get(&self, id: usize) -> Option<&Priority> {
        self.entries.iter().find(|e| e.0 == id).map(|e| &e.1)
    }

    fn push_unchecked(&mut self, id: usize, priority: Priority) {
        let seq = self.next_seq;
        match self.entries.iter_mut().find(|e| e.0 == id) {
            Some(entry) if entry.1 == priority => {}
            Some(entry) => {
                entry.1 = priority;
                entry.2 = seq;
                self.next_seq += 1;
            }
            None => {
                self.entries.push((id, priority, seq));
                self.next_seq += 1;
            }
        }
    }

    fn push(&mut self, id: usize, priority: Priority) -> Result<(), KindError> {
        self.check(priority.kind())?;
        self.push_unchecked(id, priority);
        Ok(())
    }

    fn push_many(&mut self, pairs: Vec<(usize, Priority)>) -> Result<(), KindError> {
        if let Some((_, first)) = pairs.first() {
            let kind = self.kind().unwrap_or(first.kind());
            if let Some((_, wrong)) = pairs.iter().find(|(_, p)| p.kind() != kind) {
                return Err(KindError {
                    queued: kind,
                    offered: wrong.kind(),
                });
            }
        }
        for (id, priority) in pairs {
            self.push_unchecked(id, priority);
        }
        Ok(())
    }

    fn pop(&mut self) -> Option<(usize, Priority)> {
        let index = self.first()?;
        let (id, priority, _) = self.entries.remove(index);
        Some((id, priority))
    }

    fn pop_through(&mut self, limit: &Priority) -> Result<Vec<(usize, Priority)>, KindError> {
        self.check(limit.kind())?;
        let mut popped = Vec::new();
        while let Some(index) = self.first() {
            let ordering = self.entries[index].1.cmp(limit);
            let ordering = if self.reverse {
                ordering.reverse()
            } else {
                ordering
            };
            if ordering == Ordering::Greater {
                break;
            }
            popped.extend(self.pop());
        }
        Ok(popped)
    }

    fn remove(&mut self, id: usize) -> Option<Priority> {
        let index = self.entries.iter().position(|e| e.0 == id)?;
        Some(self.entries.remove(index).1)
    }
}

fn run(reverse: bool, ties: Ties, ops: &[Op]) {
    let mut queue = PriorityQueue::new(reverse, ties);
    let mut model = Model {
        entries: Vec::new(),
        next_seq: 0,
        reverse,
        ties,
    };
    for (step, op) in ops.iter().enumerate() {
        match op.clone() {
            Op::Push(id, p) => {
                assert_eq!(queue.push(id, p.clone()), model.push(id, p), "step {step}");
            }
            Op::PushMany(pairs) => {
                assert_eq!(
                    queue.push_many(pairs.clone()),
                    model.push_many(pairs),
                    "step {step}"
                );
            }
            Op::Pop => assert_eq!(queue.pop(), model.pop(), "step {step}"),
            Op::Remove(id) => assert_eq!(queue.remove(id), model.remove(id), "step {step}"),
            Op::PopMany(count) => {
                let expected: Vec<_> = (0..count).map_while(|_| model.pop()).collect();
                assert_eq!(queue.pop_many(count), expected, "step {step}");
            }
            Op::PopThrough(limit) => {
                assert_eq!(
                    queue.pop_through(&limit),
                    model.pop_through(&limit),
                    "step {step}"
                );
            }
            Op::Clear => {
                queue.clear();
                model.entries.clear();
            }
            Op::Rebuild => {
                let pairs = queue
                    .in_push_order()
                    .into_iter()
                    .map(|(id, p)| (id, p.clone()))
                    .collect();
                let mut rebuilt = PriorityQueue::new(reverse, ties);
                rebuilt.push_many(pairs).expect("one kind, as queued");
                assert!(
                    rebuilt == queue,
                    "step {step}: the push order did not rebuild the queue"
                );
            }
        }
        assert_eq!(queue.len(), model.entries.len(), "step {step}");
        assert_eq!(queue.kind(), model.kind(), "step {step}");
        let expected_peek = model
            .first()
            .map(|i| (model.entries[i].0, &model.entries[i].1));
        assert_eq!(queue.peek(), expected_peek, "step {step}");
        for id in 0..IDS {
            assert_eq!(queue.get(id), model.get(id), "step {step}, id {id}");
        }
    }
    // What is left pops in the model's order.
    let expected: Vec<_> = std::iter::from_fn(|| model.pop()).collect();
    let sorted: Vec<_> = queue
        .sorted()
        .into_iter()
        .map(|(id, p)| (id, p.clone()))
        .collect();
    assert_eq!(sorted, expected, "sorted");
    assert_eq!(queue.pop_many(usize::MAX), expected, "final pops");
}

proptest! {
    #![proptest_config(Config {
        cases: 300,
        rng_seed: RngSeed::Fixed(0x5EED_A10F),
        // A fixed seed finds the same failures every run, so there is
        // nothing to persist between runs.
        failure_persistence: None,
        ..Config::default()
    })]

    #[test]
    fn matches_the_model((reverse, ties, ops) in case()) {
        run(reverse, ties, &ops);
    }
}
