//! The interval tree on two of the Python benchmark's workloads, with the
//! `Number` coordinates the binding stores.
//!
//! ```sh
//! cargo bench -p aloy-structures-core --bench interval_tree
//! ```
//!
//! - bands: contiguous bands of random widths, then four lookups per band
//!   of which band holds a number.
//! - annotations: notes over a text, 70% a word long, 25% a sentence and 5%
//!   a section; the notes on one screen per 2,000 characters; a tenth of the
//!   notes removed; the same screens asked again.
//!
//! The standard library has no interval tree, so this measures the core
//! alone: the Python benchmark races the rivals.

use std::hint::black_box;

use aloy_structures_core::interval_tree::{IntervalTree, Span};
use aloy_structures_core::number::Number;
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

    fn below(&mut self, bound: i64) -> i64 {
        (self.next() % bound as u64) as i64
    }

    fn between(&mut self, low: i64, high: i64) -> i64 {
        low + self.below(high - low + 1)
    }
}

fn span(start: i64, end: i64) -> Span<Number> {
    Span::new(Number::from(start), Number::from(end)).expect("every range is non-empty")
}

struct Bands {
    entries: Vec<Span<Number>>,
    points: Vec<Number>,
}

fn bands_workload(size: usize) -> Bands {
    let mut random = Random(size as u64);
    let mut edge = 0;
    let mut entries = Vec::with_capacity(size);
    for _ in 0..size {
        let next = edge + random.between(1, 20_000);
        entries.push(span(edge, next));
        edge = next;
    }
    let points = (0..4 * size)
        .map(|_| Number::from(random.below(edge)))
        .collect();
    Bands { entries, points }
}

/// The sum of the band numbers found, so the answer can be checked.
fn bands(work: &Bands) -> usize {
    let mut table = IntervalTree::new();
    for (band, &range) in work.entries.iter().enumerate() {
        table.insert(range, band);
    }
    work.points
        .iter()
        .map(|&point| *table.at(point).next().expect("bands leave no gap").value)
        .sum()
}

struct Annotations {
    entries: Vec<Span<Number>>,
    screens: Vec<Span<Number>>,
    removals: Vec<usize>,
}

fn annotations_workload(size: usize) -> Annotations {
    let mut random = Random(size as u64 + 2);
    let length = size as i64 * 20;
    let entries = (0..size)
        .map(|_| {
            let kind = random.below(100);
            let width = if kind < 70 {
                random.between(3, 12)
            } else if kind < 95 {
                random.between(20, 200)
            } else {
                random.between(1_000, 20_000).min(length / 2)
            };
            let start = random.below(length - width);
            span(start, start + width)
        })
        .collect();
    let screens = (0..length / 2_000)
        .map(|_| {
            let start = random.below(length - 2_000);
            span(start, start + 2_000)
        })
        .collect();
    // Every tenth note, so no note is removed twice.
    let removals = (0..size).step_by(10).collect();
    Annotations {
        entries,
        screens,
        removals,
    }
}

/// The number of notes found on every screen, before and after removals.
fn annotations(work: &Annotations) -> (usize, usize) {
    let mut notes = IntervalTree::new();
    let ids: Vec<_> = work
        .entries
        .iter()
        .enumerate()
        .map(|(note, &range)| notes.insert(range, note))
        .collect();
    let count = |notes: &IntervalTree<Number, usize>| {
        work.screens
            .iter()
            .map(|&screen| notes.overlapping(screen).count())
            .sum::<usize>()
    };
    let before = count(&notes);
    for &note in &work.removals {
        notes.remove(ids[note]);
    }
    (before, count(&notes))
}

fn race(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("interval_tree");
    for size in [1_000, 100_000] {
        // A replay at 100,000 entries takes tens of milliseconds: flat
        // sampling runs each sample once, where the default would take far
        // longer.
        if size > 10_000 {
            group.sampling_mode(SamplingMode::Flat).sample_size(20);
        }
        let work = bands_workload(size);
        assert_eq!(
            bands(&work),
            work.points
                .iter()
                .map(|&point| work.entries.partition_point(|range| range.end() <= point))
                .sum::<usize>(),
            "a lookup found the wrong band"
        );
        group.bench_with_input(BenchmarkId::new("bands", size), &work, |bencher, work| {
            bencher.iter(|| bands(black_box(work)))
        });
        let work = annotations_workload(size);
        let found = |kept: &dyn Fn(usize) -> bool| {
            work.screens
                .iter()
                .map(|&screen| {
                    (0..size)
                        .filter(|&note| kept(note) && work.entries[note].overlaps(screen))
                        .count()
                })
                .sum::<usize>()
        };
        assert_eq!(
            annotations(&work),
            (found(&|_| true), found(&|note| note % 10 != 0)),
            "a screen found the wrong notes"
        );
        group.bench_with_input(
            BenchmarkId::new("annotations", size),
            &work,
            |bencher, work| bencher.iter(|| annotations(black_box(work))),
        );
    }
    group.finish();
}

criterion_group!(benches, race);
criterion_main!(benches);
