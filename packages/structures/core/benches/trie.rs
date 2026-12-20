//! The trie on the Python benchmark's three workloads, with byte keys.
//!
//! ```sh
//! cargo bench -p aloy-structures-core --bench trie
//! ```
//!
//! - autocomplete: words made of syllables are loaded, then typed one
//!   character at a time, and each keystroke asks for the first ten keys
//!   under what is typed. One typed word in twenty is new: it is added once
//!   typed, and an old word is removed.
//! - routing: digit codes of two to seven digits, many inside one another,
//!   then the longest code that starts each of four twelve-digit numbers per
//!   code.
//! - splitting: texts of two or three words run together, and the number of
//!   ways each splits into known words, from the keys that start each
//!   suffix.
//!
//! This measures the core alone: the Python benchmark races the rivals.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hint::black_box;

use aloy_structures_core::trie::Trie;
use criterion::{BenchmarkId, Criterion, SamplingMode, criterion_group, criterion_main};

/// SplitMix64, so the benchmark needs no `rand` crate.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

/// `count` distinct words of one to four syllables.
fn words(random: &mut Random, count: usize) -> Vec<Vec<u8>> {
    const ONSETS: &[&[u8]] = &[
        b"b", b"c", b"d", b"f", b"g", b"h", b"k", b"l", b"m", b"n", b"p", b"r", b"s", b"t", b"v",
        b"w", b"br", b"ch", b"pl", b"st", b"tr", b"sh",
    ];
    const VOWELS: &[&[u8]] = &[b"a", b"e", b"i", b"o", b"u", b"ai", b"ou"];
    const CODAS: &[&[u8]] = &[b"", b"", b"", b"n", b"r", b"s", b"t", b"ng"];
    let mut seen = HashSet::with_capacity(count);
    let mut words = Vec::with_capacity(count);
    while words.len() < count {
        let mut word = Vec::new();
        for _ in 0..=random.below(4) {
            word.extend_from_slice(random.pick(ONSETS));
            word.extend_from_slice(random.pick(VOWELS));
            word.extend_from_slice(random.pick(CODAS));
        }
        if seen.insert(word.clone()) {
            words.push(word);
        }
    }
    words
}

struct Autocomplete {
    words: Vec<Vec<u8>>,
    /// Words typed, with whether each is new.
    typed: Vec<(Vec<u8>, bool)>,
}

fn autocomplete_workload(size: usize) -> Autocomplete {
    let mut random = Random(size as u64);
    let mut all = words(&mut random, size + size / 20);
    let new = all.split_off(size);
    let mut new = new.into_iter();
    let typed = (0..size / 4)
        .map(|i| match new.next().filter(|_| i % 20 == 0) {
            Some(word) => (word, true),
            None => (random.pick(&all).clone(), false),
        })
        .collect();
    Autocomplete { words: all, typed }
}

/// The number of suggestions shown, so the answer can be checked.
fn autocomplete(work: &Autocomplete) -> usize {
    let mut trie = Trie::new();
    for (index, word) in work.words.iter().enumerate() {
        trie.insert(word, index);
    }
    let mut shown = 0;
    let mut oldest = 0;
    for (word, new) in &work.typed {
        for end in 1..=word.len() {
            shown += trie.values_with_prefix(&word[..end]).take(10).count();
        }
        if *new {
            trie.insert(word, usize::MAX);
            trie.remove(&work.words[oldest]);
            oldest += 1;
        }
    }
    shown
}

struct Routing {
    codes: Vec<Vec<u8>>,
    numbers: Vec<Vec<u8>>,
}

fn digits(random: &mut Random, count: usize) -> Vec<u8> {
    (0..count).map(|_| b'0' + random.below(10) as u8).collect()
}

fn routing_workload(size: usize) -> Routing {
    let mut random = Random(size as u64 + 1);
    let mut seen = HashSet::with_capacity(size);
    let mut codes: Vec<Vec<u8>> = Vec::with_capacity(size);
    while codes.len() < size {
        // Half extend a code already made, as area codes extend countries'.
        let code = if codes.is_empty() || random.below(2) == 0 {
            let length = 2 + random.below(3);
            digits(&mut random, length)
        } else {
            let mut code = random.pick(&codes).clone();
            let extra = 1 + random.below(3);
            code.extend(digits(&mut random, extra));
            code.truncate(7);
            code
        };
        if seen.insert(code.clone()) {
            codes.push(code);
        }
    }
    let numbers = (0..4 * size)
        .map(|_| {
            let mut number = random.pick(&codes).clone();
            let extra = 12 - number.len();
            number.extend(digits(&mut random, extra));
            number
        })
        .collect();
    Routing { codes, numbers }
}

/// The sum of the codes' indices found, so the answer can be checked.
fn routing(work: &Routing) -> usize {
    let mut trie = Trie::new();
    for (index, code) in work.codes.iter().enumerate() {
        trie.insert(code, index);
    }
    work.numbers
        .iter()
        .map(|number| trie.longest_prefix(number).map_or(0, |(_, &index)| index))
        .sum()
}

struct Splitting {
    words: Vec<Vec<u8>>,
    texts: Vec<Vec<u8>>,
}

fn splitting_workload(size: usize) -> Splitting {
    let mut random = Random(size as u64 + 2);
    let words = words(&mut random, size);
    let texts = (0..size / 2)
        .map(|_| {
            let mut text = Vec::new();
            for _ in 0..2 + random.below(2) {
                text.extend_from_slice(random.pick(&words));
            }
            text
        })
        .collect();
    Splitting { words, texts }
}

/// The total number of ways the texts split, so the answer can be checked.
fn splitting(work: &Splitting) -> usize {
    let mut trie = Trie::new();
    for word in &work.words {
        trie.insert(word, ());
    }
    let mut total = 0;
    for text in &work.texts {
        // ways[i] is the number of ways text[i..] splits into words.
        let mut ways = vec![0_usize; text.len() + 1];
        ways[text.len()] = 1;
        for start in (0..text.len()).rev() {
            ways[start] = trie
                .prefixes_of(&text[start..])
                .map(|(length, ())| ways[start + length])
                .sum();
        }
        total += ways[0];
    }
    total
}

/// Autocomplete's answer from a `BTreeMap`, which finds the keys under a
/// prefix by range.
fn autocomplete_by_btree(work: &Autocomplete) -> usize {
    let mut map: BTreeMap<Vec<u8>, usize> = work.words.iter().cloned().zip(0..).collect();
    let mut shown = 0;
    let mut oldest = 0;
    for (word, new) in &work.typed {
        for end in 1..=word.len() {
            let prefix = &word[..end];
            shown += map
                .range(prefix.to_vec()..)
                .take_while(|(key, _)| key.starts_with(prefix))
                .take(10)
                .count();
        }
        if *new {
            map.insert(word.clone(), usize::MAX);
            map.remove(&work.words[oldest]);
            oldest += 1;
        }
    }
    shown
}

/// Routing's answer from a `HashMap`, asked about each prefix in turn.
fn routing_by_hash(work: &Routing) -> usize {
    let map: HashMap<&[u8], usize> = work.codes.iter().map(Vec::as_slice).zip(0..).collect();
    work.numbers
        .iter()
        .map(|number| {
            (1..=number.len())
                .rev()
                .find_map(|end| map.get(&number[..end]).copied())
                .unwrap_or(0)
        })
        .sum()
}

/// Splitting's answer from a `HashSet`, asked about each prefix in turn.
fn splitting_by_hash(work: &Splitting) -> usize {
    let set: HashSet<&[u8]> = work.words.iter().map(Vec::as_slice).collect();
    let mut total = 0;
    for text in &work.texts {
        let mut ways = vec![0_usize; text.len() + 1];
        ways[text.len()] = 1;
        for start in (0..text.len()).rev() {
            ways[start] = (start + 1..=text.len())
                .filter(|&end| set.contains(&text[start..end]))
                .map(|end| ways[end])
                .sum();
        }
        total += ways[0];
    }
    total
}

fn race(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("trie");
    for size in [1_000, 100_000] {
        // A replay at 100,000 keys takes tens of milliseconds: flat sampling
        // runs each sample once, where the default would take far longer.
        if size > 10_000 {
            group.sampling_mode(SamplingMode::Flat).sample_size(20);
        }
        let work = autocomplete_workload(size);
        assert_eq!(
            autocomplete(&work),
            autocomplete_by_btree(&work),
            "a keystroke showed the wrong number of suggestions"
        );
        group.bench_with_input(
            BenchmarkId::new("autocomplete", size),
            &work,
            |bencher, work| bencher.iter(|| autocomplete(black_box(work))),
        );
        let work = routing_workload(size);
        assert_eq!(
            routing(&work),
            routing_by_hash(&work),
            "a number found the wrong code"
        );
        group.bench_with_input(BenchmarkId::new("routing", size), &work, |bencher, work| {
            bencher.iter(|| routing(black_box(work)))
        });
        let work = splitting_workload(size);
        assert_eq!(
            splitting(&work),
            splitting_by_hash(&work),
            "a text split the wrong number of ways"
        );
        group.bench_with_input(
            BenchmarkId::new("splitting", size),
            &work,
            |bencher, work| bencher.iter(|| splitting(black_box(work))),
        );
    }
    group.finish();
}

criterion_group!(benches, race);
criterion_main!(benches);
