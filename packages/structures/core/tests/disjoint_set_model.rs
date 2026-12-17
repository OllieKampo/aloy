//! `DisjointSet` against a model that labels each id with its group and
//! relabels a whole group on every merge. proptest generates the
//! operations from a fixed seed, so every run is the same, and shrinks any
//! failure to the shortest sequence that fails.

use aloy_structures_core::disjoint_set::DisjointSet;
use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed};

const IDS: usize = 16;

#[derive(Clone, Debug)]
enum Op {
    Add,
    /// Adds ids up to and including either end first, as the binding does
    /// for an item it has not seen.
    Merge(usize, usize),
    MergeMany(Vec<(usize, usize)>),
    /// The reads skip an id not yet added, which the binding refuses.
    Connected(usize, usize),
    Find(usize),
    Size(usize),
    Group(usize),
    Groups,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        8 => Just(Op::Add),
        30 => (0..IDS, 0..IDS).prop_map(|(a, b)| Op::Merge(a, b)),
        8 => prop::collection::vec((0..IDS, 0..IDS), 0..5).prop_map(Op::MergeMany),
        15 => (0..IDS, 0..IDS).prop_map(|(a, b)| Op::Connected(a, b)),
        10 => (0..IDS).prop_map(Op::Find),
        10 => (0..IDS).prop_map(Op::Size),
        10 => (0..IDS).prop_map(Op::Group),
        5 => Just(Op::Groups),
    ]
}

/// The reference: a group label per id.
#[derive(Default)]
struct Model {
    label: Vec<usize>,
}

impl Model {
    fn ensure(&mut self, id: usize) {
        while self.label.len() <= id {
            self.label.push(self.label.len());
        }
    }

    fn merge(&mut self, a: usize, b: usize) -> bool {
        let (keep, join) = (self.label[a], self.label[b]);
        if keep == join {
            return false;
        }
        for label in &mut self.label {
            if *label == join {
                *label = keep;
            }
        }
        true
    }

    fn members(&self, id: usize) -> Vec<usize> {
        (0..self.label.len())
            .filter(|&other| self.label[other] == self.label[id])
            .collect()
    }

    fn groups(&self) -> Vec<Vec<usize>> {
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for id in 0..self.label.len() {
            if self.members(id)[0] == id {
                groups.push(self.members(id));
            }
        }
        groups
    }
}

fn ensure(set: &mut DisjointSet, id: usize) {
    if id >= set.len() {
        set.extend(id + 1 - set.len());
    }
}

fn run(ops: &[Op]) {
    let mut set = DisjointSet::new();
    let mut model = Model::default();
    for (step, op) in ops.iter().enumerate() {
        let known = |id: usize| id < model.label.len();
        match op.clone() {
            Op::Add => {
                let id = model.label.len();
                model.ensure(id);
                assert_eq!(set.add(), id, "step {step}");
            }
            Op::Merge(a, b) => {
                for id in [a, b] {
                    ensure(&mut set, id);
                    model.ensure(id);
                }
                assert_eq!(set.merge(a, b), model.merge(a, b), "step {step}");
            }
            Op::MergeMany(pairs) => {
                for &(a, b) in &pairs {
                    ensure(&mut set, a.max(b));
                    model.ensure(a.max(b));
                }
                let expected = pairs.iter().filter(|&&(a, b)| model.merge(a, b)).count();
                assert_eq!(set.merge_many(pairs), expected, "step {step}");
            }
            Op::Connected(a, b) if known(a) && known(b) => {
                let expected = model.label[a] == model.label[b];
                assert_eq!(set.connected(a, b), expected, "step {step}");
            }
            Op::Find(id) if known(id) => {
                let root = set.find(id);
                assert_eq!(model.label[root], model.label[id], "step {step}");
                assert_eq!(set.find(root), root, "step {step}: a root finds itself");
            }
            Op::Size(id) if known(id) => {
                assert_eq!(set.size(id), model.members(id).len(), "step {step}");
            }
            Op::Group(id) if known(id) => {
                let mut group = set.group(id);
                assert_eq!(group[0], id, "step {step}: a group starts with its id");
                group.sort_unstable();
                assert_eq!(group, model.members(id), "step {step}");
            }
            Op::Groups => assert_eq!(set.groups(), model.groups(), "step {step}"),
            _ => {}
        }
        assert_eq!(set.len(), model.label.len(), "step {step}");
        assert_eq!(set.group_count(), model.groups().len(), "step {step}");
    }
    let roots = set.roots();
    for id in 0..model.label.len() {
        for other in 0..model.label.len() {
            let together = model.label[id] == model.label[other];
            assert_eq!(
                roots[id] == roots[other],
                together,
                "roots of {id} and {other}"
            );
        }
    }
    // A set rebuilt with its ids reversed holds the same groups, and stops
    // holding them once two of its groups merge.
    let count = set.len();
    let mut reversed = DisjointSet::new();
    reversed.extend(count);
    reversed.merge_many((0..count).map(|id| (count - 1 - id, count - 1 - roots[id])));
    let ids: Vec<usize> = (0..count).map(|id| count - 1 - id).collect();
    assert!(reversed.same_groups(&roots, &ids), "the reversed rebuild");
    if let Some(other) = (0..count).find(|&id| roots[id] != roots[0]) {
        reversed.merge(ids[0], ids[other]);
        assert!(!reversed.same_groups(&roots, &ids), "after an extra merge");
    }
}

proptest! {
    #![proptest_config(Config {
        cases: 300,
        rng_seed: RngSeed::Fixed(0x5EED_D15C),
        // A fixed seed finds the same failures every run, so there is
        // nothing to persist between runs.
        failure_persistence: None,
        ..Config::default()
    })]

    #[test]
    fn matches_the_model(ops in prop::collection::vec(op(), 0..300)) {
        run(&ops);
    }
}
