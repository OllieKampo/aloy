//! `Trie` against a `BTreeMap`, which keeps byte strings in the same order
//! and answers every prefix question by scanning its keys. proptest
//! generates the operations from a fixed seed, so every run is the same, and
//! shrinks any failure to the shortest sequence that fails.

use std::collections::BTreeMap;

use aloy_structures_core::trie::Trie;
use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed};

/// Short keys over a few bytes, so that keys often prefix one another. The
/// bytes include a two-byte UTF-8 character and 0xFF, which no UTF-8 holds.
fn key() -> impl Strategy<Value = Vec<u8>> {
    prop::collection::vec(
        prop::sample::select(vec![b'a', b'b', 0xC3, 0xA9, 0xFF]),
        0..5,
    )
}

/// Texts to look up, longer than the keys, so that several keys start them.
fn text() -> impl Strategy<Value = Vec<u8>> {
    prop::collection::vec(
        prop::sample::select(vec![b'a', b'b', 0xC3, 0xA9, 0xFF]),
        0..8,
    )
}

#[derive(Clone, Debug)]
enum Op {
    Insert(Vec<u8>, u8),
    GetOrInsert(Vec<u8>, u8),
    Remove(Vec<u8>),
    Get(Vec<u8>),
    WithPrefix(Vec<u8>),
    CountPrefix(Vec<u8>),
    LongestPrefix(Vec<u8>),
    PrefixesOf(Vec<u8>),
    PopLast,
    Clear,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        30 => (key(), any::<u8>()).prop_map(|(k, v)| Op::Insert(k, v)),
        5 => (key(), any::<u8>()).prop_map(|(k, v)| Op::GetOrInsert(k, v)),
        15 => key().prop_map(Op::Remove),
        8 => key().prop_map(Op::Get),
        10 => key().prop_map(Op::WithPrefix),
        8 => key().prop_map(Op::CountPrefix),
        8 => text().prop_map(Op::LongestPrefix),
        8 => text().prop_map(Op::PrefixesOf),
        2 => Just(Op::PopLast),
        1 => Just(Op::Clear),
    ]
}

fn under(model: &BTreeMap<Vec<u8>, u8>, prefix: &[u8]) -> Vec<(Vec<u8>, u8)> {
    model
        .iter()
        .filter(|(key, _)| key.starts_with(prefix))
        .map(|(key, &value)| (key.clone(), value))
        .collect()
}

fn starting(model: &BTreeMap<Vec<u8>, u8>, text: &[u8]) -> Vec<(usize, u8)> {
    // The model's keys are in order, and a key's prefixes sort before it.
    model
        .iter()
        .filter(|(key, _)| text.starts_with(key))
        .map(|(key, &value)| (key.len(), value))
        .collect()
}

proptest! {
    #![proptest_config(Config {
        cases: 300,
        rng_seed: RngSeed::Fixed(0x7121_e001),
        failure_persistence: None,
        ..Config::default()
    })]

    #[test]
    fn matches_a_btreemap(ops in prop::collection::vec(op(), 0..80)) {
        let mut trie = Trie::new();
        let mut model = BTreeMap::new();
        for op in ops {
            match op {
                Op::Insert(key, value) => {
                    prop_assert_eq!(trie.insert(&key, value), model.insert(key, value));
                }
                Op::GetOrInsert(key, value) => {
                    let expected = !model.contains_key(&key);
                    let stored = *model.entry(key.clone()).or_insert(value);
                    let (got, inserted) = trie.get_or_insert_with(&key, || value);
                    prop_assert_eq!((*got, inserted), (stored, expected));
                }
                Op::Remove(key) => {
                    prop_assert_eq!(trie.remove(&key), model.remove(&key));
                }
                Op::Get(key) => {
                    prop_assert_eq!(trie.get(&key), model.get(&key));
                    prop_assert_eq!(trie.contains_key(&key), model.contains_key(&key));
                }
                Op::WithPrefix(prefix) => {
                    let expected = under(&model, &prefix);
                    let listed: Vec<(Vec<u8>, u8)> =
                        trie.with_prefix(&prefix).map(|(k, &v)| (k, v)).collect();
                    prop_assert_eq!(&listed, &expected);
                    let values: Vec<u8> = trie.values_with_prefix(&prefix).copied().collect();
                    let expected_values: Vec<u8> = expected.iter().map(|&(_, v)| v).collect();
                    prop_assert_eq!(values, expected_values);
                }
                Op::CountPrefix(prefix) => {
                    let count = under(&model, &prefix).len();
                    prop_assert_eq!(trie.count_prefix(&prefix), count);
                    prop_assert_eq!(trie.has_prefix(&prefix), count > 0);
                }
                Op::LongestPrefix(text) => {
                    let expected = starting(&model, &text).last().copied();
                    let got = trie.longest_prefix(&text).map(|(n, &v)| (n, v));
                    prop_assert_eq!(got, expected);
                }
                Op::PrefixesOf(text) => {
                    let got: Vec<(usize, u8)> =
                        trie.prefixes_of(&text).map(|(n, &v)| (n, v)).collect();
                    prop_assert_eq!(got, starting(&model, &text));
                }
                Op::PopLast => {
                    prop_assert_eq!(trie.pop_last(), model.pop_last());
                }
                Op::Clear => {
                    let mut values = trie.clear();
                    values.sort_unstable();
                    let mut expected: Vec<u8> = model.values().copied().collect();
                    expected.sort_unstable();
                    prop_assert_eq!(values, expected);
                    model.clear();
                }
            }
            prop_assert_eq!(trie.len(), model.len());
        }
        let listed: Vec<(Vec<u8>, u8)> = trie.iter().map(|(k, &v)| (k, v)).collect();
        prop_assert_eq!(listed, under(&model, b""));
        let values: Vec<u8> = trie.values().copied().collect();
        prop_assert_eq!(values, model.values().copied().collect::<Vec<_>>());
    }
}
