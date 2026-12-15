//! `PriorityQueue` against a model that finds the next item by scanning a
//! list. Random operations from fixed seeds, so every run is the same.

use std::cmp::Ordering;

use aloy_structures_core::priority::{Kind, Number, Priority};
use aloy_structures_core::priority_queue::{KindError, PriorityQueue, Ties};

/// xorshift64: enough randomness for test cases, with no dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }
}

/// Few distinct values, mixing ints and floats, so ties and int-float
/// equalities are common.
fn number(rng: &mut Rng) -> Number {
    match rng.below(8) {
        0 => Number::from(-1),
        1 => Number::from(0),
        2 => Number::from(1),
        3 => Number::from(2),
        4 => Number::try_from(0.0).unwrap(),
        5 => Number::try_from(0.5).unwrap(),
        6 => Number::try_from(1.0).unwrap(),
        _ => Number::try_from(-1.5).unwrap(),
    }
}

fn priority(rng: &mut Rng, kind: Kind) -> Priority {
    match kind {
        Kind::Number => Priority::Number(number(rng)),
        Kind::Tuple => {
            let len = rng.below(3);
            Priority::Tuple((0..len).map(|_| number(rng)).collect())
        }
    }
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

const IDS: usize = 12;

fn run(seed: u64) {
    let mut rng = Rng(seed);
    let reverse = rng.chance(50);
    let ties = if rng.chance(50) {
        Ties::Fifo
    } else {
        Ties::Lifo
    };
    let mut kind = if rng.chance(50) {
        Kind::Number
    } else {
        Kind::Tuple
    };
    let mut queue = PriorityQueue::new(reverse, ties);
    let mut model = Model {
        entries: Vec::new(),
        next_seq: 0,
        reverse,
        ties,
    };

    for step in 0..400 {
        let context = format!("seed {seed}, step {step}");
        // Now and then offer the other kind, which must fail unless empty.
        let offered = if rng.chance(5) {
            match kind {
                Kind::Number => Kind::Tuple,
                Kind::Tuple => Kind::Number,
            }
        } else {
            kind
        };
        match rng.below(100) {
            0..=39 => {
                let id = rng.below(IDS);
                let p = priority(&mut rng, offered);
                assert_eq!(queue.push(id, p.clone()), model.push(id, p), "{context}");
            }
            40..=54 => assert_eq!(queue.pop(), model.pop(), "{context}"),
            55..=64 => {
                let id = rng.below(IDS);
                assert_eq!(queue.remove(id), model.remove(id), "{context}");
            }
            65..=74 => {
                let count = rng.below(4);
                let pairs: Vec<_> = (0..count)
                    .map(|_| {
                        let offered = if rng.chance(10) { offered } else { kind };
                        (rng.below(IDS), priority(&mut rng, offered))
                    })
                    .collect();
                assert_eq!(
                    queue.push_many(pairs.clone()),
                    model.push_many(pairs),
                    "{context}"
                );
            }
            75..=82 => {
                let limit = priority(&mut rng, offered);
                assert_eq!(
                    queue.pop_through(&limit),
                    model.pop_through(&limit),
                    "{context}"
                );
            }
            83..=90 => {
                let count = rng.below(4);
                let expected: Vec<_> = (0..count).map_while(|_| model.pop()).collect();
                assert_eq!(queue.pop_many(count), expected, "{context}");
            }
            91..=92 => {
                queue.clear();
                model.entries.clear();
                // An empty queue takes either kind, so switch sometimes.
                if rng.chance(50) {
                    kind = match kind {
                        Kind::Number => Kind::Tuple,
                        Kind::Tuple => Kind::Number,
                    };
                }
            }
            _ => {
                let rebuilt_pairs = queue
                    .in_push_order()
                    .into_iter()
                    .map(|(id, p)| (id, p.clone()))
                    .collect();
                let mut rebuilt = PriorityQueue::new(reverse, ties);
                rebuilt.push_many(rebuilt_pairs).unwrap();
                assert!(
                    rebuilt == queue,
                    "{context}: the push order did not rebuild the queue"
                );
            }
        }

        assert_eq!(queue.len(), model.entries.len(), "{context}");
        assert_eq!(queue.kind(), model.kind(), "{context}");
        let expected_peek = model
            .first()
            .map(|i| (model.entries[i].0, &model.entries[i].1));
        assert_eq!(queue.peek(), expected_peek, "{context}");
        for id in 0..IDS {
            assert_eq!(queue.get(id), model.get(id), "{context}, id {id}");
        }
    }

    // What is left pops in the model's order.
    let mut expected = Vec::new();
    while let Some(pair) = model.pop() {
        expected.push(pair);
    }
    let sorted: Vec<_> = queue
        .sorted()
        .into_iter()
        .map(|(id, p)| (id, p.clone()))
        .collect();
    assert_eq!(sorted, expected, "seed {seed}: sorted");
    assert_eq!(
        queue.pop_many(usize::MAX),
        expected,
        "seed {seed}: final pops"
    );
}

#[test]
fn matches_the_model() {
    for seed in 1_u64..=300 {
        run(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    }
}
