//! `IntervalTree` against a model that keeps its entries in a list, in the
//! order they were added, and answers every question by scanning it.
//! proptest generates the operations from a fixed seed, so every run is the
//! same, and shrinks any failure to the shortest sequence that fails.

use aloy_structures_core::interval_tree::{Entry, IntervalTree, Span};
use aloy_structures_core::number::Number;
use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed};

fn float(value: f64) -> Number {
    Number::try_from(value).expect("not NaN")
}

/// A small pool, so that ranges often share ends. Ints, floats equal to
/// them, floats between them and infinities all mix in one tree.
fn coordinate() -> impl Strategy<Value = Number> {
    prop_oneof![
        4 => (-2_i64..=8).prop_map(Number::from),
        2 => (-2_i64..=8).prop_map(|i| float(i as f64)),
        2 => (-2_i64..=8).prop_map(|i| float(i as f64 + 0.5)),
        1 => Just(float(f64::INFINITY)),
        1 => Just(float(f64::NEG_INFINITY)),
    ]
}

fn span() -> impl Strategy<Value = Span<Number>> {
    (coordinate(), coordinate()).prop_filter_map("a range needs two different ends", |(a, b)| {
        Span::new(a.min(b), a.max(b)).ok()
    })
}

#[derive(Clone, Debug)]
enum Op {
    Insert(Span<Number>, u8),
    /// Removes the earliest added entry with this range and value, as the
    /// binding does, or nothing if there is none.
    Remove(Span<Number>, u8),
    /// Removes an entry that is there, picked by its place in the model.
    RemoveHeld(prop::sample::Index),
    Overlapping(Span<Number>),
    At(Number),
    Overlaps(Span<Number>),
    Gaps(Span<Number>),
    Exactly(Span<Number>),
    Clear,
}

fn op() -> impl Strategy<Value = Op> {
    // Three values, so that one range often holds equal values.
    prop_oneof![
        30 => (span(), 0_u8..3).prop_map(|(s, v)| Op::Insert(s, v)),
        5 => (span(), 0_u8..3).prop_map(|(s, v)| Op::Remove(s, v)),
        12 => any::<prop::sample::Index>().prop_map(Op::RemoveHeld),
        10 => span().prop_map(Op::Overlapping),
        10 => coordinate().prop_map(Op::At),
        8 => span().prop_map(Op::Overlaps),
        8 => span().prop_map(Op::Gaps),
        5 => span().prop_map(Op::Exactly),
        1 => Just(Op::Clear),
    ]
}

/// The reference: entries in the order they were added.
#[derive(Default)]
struct Model {
    entries: Vec<(Span<Number>, u8)>,
}

impl Model {
    /// The entries in the tree's order. The sort is stable, so entries on
    /// equal ranges stay in the order they were added.
    fn sorted(&self) -> Vec<(Span<Number>, u8)> {
        let mut sorted = self.entries.clone();
        sorted.sort_by(|(a, _), (b, _)| {
            a.start()
                .cmp(&b.start())
                .then_with(|| a.end().cmp(&b.end()))
        });
        sorted
    }

    fn remove(&mut self, span: Span<Number>, value: u8) -> bool {
        let found = self
            .entries
            .iter()
            .position(|&(s, v)| s == span && v == value);
        if let Some(index) = found {
            self.entries.remove(index);
        }
        found.is_some()
    }

    /// Clips the entries to the window, merges what touches, and returns
    /// what is left.
    fn gaps(&self, window: Span<Number>) -> Vec<Span<Number>> {
        let mut covered: Vec<(Number, Number)> = self
            .entries
            .iter()
            .filter(|(s, _)| s.overlaps(window))
            .map(|(s, _)| (s.start().max(window.start()), s.end().min(window.end())))
            .collect();
        covered.sort();
        let mut merged: Vec<(Number, Number)> = Vec::new();
        for (start, end) in covered {
            match merged.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        let mut gaps = Vec::new();
        let mut free_from = window.start();
        for (start, end) in merged {
            if start > free_from {
                gaps.push(Span::new(free_from, start).unwrap());
            }
            free_from = end;
        }
        if free_from < window.end() {
            gaps.push(Span::new(free_from, window.end()).unwrap());
        }
        gaps
    }
}

fn pairs<'a>(entries: impl Iterator<Item = Entry<'a, Number, u8>>) -> Vec<(Span<Number>, u8)> {
    entries.map(|entry| (entry.span, *entry.value)).collect()
}

fn remove(
    tree: &mut IntervalTree<Number, u8>,
    model: &mut Model,
    span: Span<Number>,
    value: u8,
    step: usize,
) {
    let id = tree
        .exactly(span)
        .find(|entry| *entry.value == value)
        .map(|entry| entry.id);
    assert_eq!(id.is_some(), model.remove(span, value), "step {step}");
    if let Some(id) = id {
        assert_eq!(tree.remove(id), value, "step {step}");
    }
}

fn run(ops: &[Op]) {
    let mut tree = IntervalTree::new();
    let mut model = Model::default();
    for (step, op) in ops.iter().enumerate() {
        let sorted = model.sorted();
        let matching = |keep: &dyn Fn(Span<Number>) -> bool| -> Vec<(Span<Number>, u8)> {
            sorted.iter().copied().filter(|&(s, _)| keep(s)).collect()
        };
        match op.clone() {
            Op::Insert(span, value) => {
                tree.insert(span, value);
                model.entries.push((span, value));
            }
            Op::Remove(span, value) => remove(&mut tree, &mut model, span, value, step),
            Op::RemoveHeld(pick) => {
                if !model.entries.is_empty() {
                    let (span, value) = model.entries[pick.index(model.entries.len())];
                    remove(&mut tree, &mut model, span, value, step);
                }
            }
            Op::Overlapping(span) => {
                let expected = matching(&|s| s.overlaps(span));
                assert_eq!(pairs(tree.overlapping(span)), expected, "step {step}");
            }
            Op::At(point) => {
                let expected = matching(&|s| s.contains(point));
                assert_eq!(pairs(tree.at(point)), expected, "step {step}");
            }
            Op::Overlaps(span) => {
                let expected = model.entries.iter().any(|(s, _)| s.overlaps(span));
                assert_eq!(tree.overlaps(span), expected, "step {step}");
            }
            Op::Gaps(window) => assert_eq!(tree.gaps(window), model.gaps(window), "step {step}"),
            Op::Exactly(span) => {
                let expected: Vec<_> = model
                    .entries
                    .iter()
                    .copied()
                    .filter(|&(s, _)| s == span)
                    .collect();
                assert_eq!(pairs(tree.exactly(span)), expected, "step {step}");
            }
            Op::Clear => {
                tree.clear();
                model.entries.clear();
            }
        }
        assert_eq!(tree.len(), model.entries.len(), "step {step}");
        assert_eq!(pairs(tree.iter()), model.sorted(), "step {step}");
    }
}

proptest! {
    #![proptest_config(Config {
        cases: 300,
        rng_seed: RngSeed::Fixed(0x1A7E_7EEE),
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
