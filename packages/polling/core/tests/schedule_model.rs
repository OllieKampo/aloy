//! `Schedule` against a model that walks every source's polls one by one.
//! proptest generates the operations from a fixed seed, so every run is the
//! same, and shrinks any failure to the shortest sequence that fails.

use std::time::Duration;

use aloy_polling_core::schedule::{Poll, Schedule, SourceId};
use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed};

/// Small, so that polls often fall due together.
const TIMES: u32 = 12;
const SOURCES: SourceId = 6;

#[derive(Clone, Debug)]
enum Op {
    /// An interval, and how long until the first poll.
    Add(u32, u32),
    Remove(SourceId),
    Start(SourceId),
    Finish(SourceId),
    Advance(u32),
    Take,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        10 => (1..TIMES, 0..TIMES).prop_map(|(every, wait)| Op::Add(every, wait)),
        4 => (0..SOURCES).prop_map(Op::Remove),
        10 => (0..SOURCES).prop_map(Op::Start),
        20 => (0..SOURCES).prop_map(Op::Finish),
        20 => (0..TIMES * 2).prop_map(Op::Advance),
        30 => Just(Op::Take),
    ]
}

/// The reference: each source's next poll, moved on one interval at a time.
struct Source {
    id: SourceId,
    interval: u32,
    due: u32,
    fetching: bool,
}

#[derive(Default)]
struct Model {
    sources: Vec<Source>,
    added: SourceId,
}

impl Model {
    fn find(&mut self, id: SourceId) -> Option<&mut Source> {
        self.sources.iter_mut().find(|source| source.id == id)
    }

    fn next(&mut self) -> Option<&mut Source> {
        let waiting = self.sources.iter_mut().filter(|source| !source.fetching);
        waiting.min_by_key(|source| (source.due, source.id))
    }

    fn take(&mut self, now: u32) -> Option<(SourceId, u32)> {
        let source = self.next().filter(|source| source.due <= now)?;
        source.fetching = true;
        Some((source.id, source.due))
    }

    fn start(&mut self, id: SourceId, now: u32) -> bool {
        let Some(source) = self.find(id).filter(|source| !source.fetching) else {
            return false;
        };
        source.fetching = true;
        source.due = now;
        true
    }

    fn finish(&mut self, id: SourceId, now: u32) {
        if let Some(source) = self.find(id).filter(|source| source.fetching) {
            source.fetching = false;
            source.due += source.interval;
            while source.due < now {
                source.due += source.interval;
            }
        }
    }
}

fn run(ops: &[Op]) {
    let at = |time: u32| Duration::from_millis(time.into());
    let mut schedule = Schedule::new();
    let mut model = Model::default();
    let mut now = 0;
    for (step, op) in ops.iter().enumerate() {
        match *op {
            Op::Add(interval, wait) => {
                let id = model.added;
                model.added += 1;
                let due = now + wait;
                model.sources.push(Source {
                    id,
                    interval,
                    due,
                    fetching: false,
                });
                assert_eq!(schedule.add(at(interval), at(due)), id, "step {step}");
            }
            Op::Remove(id) => {
                let known = model.find(id).is_some();
                model.sources.retain(|source| source.id != id);
                assert_eq!(schedule.remove(id), known, "step {step}");
            }
            Op::Start(id) => {
                let started = model.start(id, now);
                assert_eq!(schedule.start(id, at(now)), started, "step {step}");
            }
            Op::Finish(id) => {
                model.finish(id, now);
                schedule.finish(id, at(now));
            }
            Op::Advance(by) => now += by,
            Op::Take => {
                let poll = model.take(now);
                let poll = poll.map(|(source, due)| Poll {
                    source,
                    due: at(due),
                });
                assert_eq!(schedule.take_due(at(now)), poll, "step {step}");
            }
        }
        let waiting = model.sources.iter().filter(|source| !source.fetching);
        let mut due: Vec<u32> = waiting.map(|source| source.due).collect();
        due.sort_unstable();
        assert_eq!(
            schedule.next_due(),
            due.first().map(|&due| at(due)),
            "step {step}"
        );
        for n in 0..=due.len() {
            let nth = due.get(n).map(|&due| at(due));
            assert_eq!(schedule.nth_due(n), nth, "step {step}");
        }
    }
}

proptest! {
    #![proptest_config(Config {
        cases: 2000,
        rng_seed: RngSeed::Fixed(0),
        failure_persistence: None,
        ..Config::default()
    })]

    #[test]
    fn matches_the_model(ops in prop::collection::vec(op(), 0..80)) {
        run(&ops);
    }
}
