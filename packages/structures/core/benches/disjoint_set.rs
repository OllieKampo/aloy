//! The disjoint set on the merges Kruskal's algorithm makes on a random
//! graph with four edges per node, one `merge` per edge in weight order,
//! and the same edges in one `merge_many`.
//!
//! ```sh
//! cargo bench -p aloy-structures-core
//! ```
//!
//! The standard library has no disjoint set, so this measures the core
//! alone: the Python benchmark races the rivals.

use std::hint::black_box;

use aloy_structures_core::disjoint_set::DisjointSet;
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
}

/// A random graph's edges, in the order Kruskal's algorithm takes them.
fn edges(size: usize) -> Vec<(usize, usize)> {
    let mut random = Random(size as u64);
    let mut weighted: Vec<(u64, usize, usize)> = (0..size * 4)
        .map(|_| (random.next(), random.below(size), random.below(size)))
        .collect();
    weighted.sort_unstable();
    weighted.into_iter().map(|(_, a, b)| (a, b)).collect()
}

fn kruskal_one_by_one(edges: &[(usize, usize)], size: usize) -> usize {
    let mut set = DisjointSet::new();
    set.extend(size);
    let mut tree = 0;
    for &(a, b) in edges {
        if set.merge(a, b) {
            tree += 1;
        }
    }
    tree
}

fn kruskal_in_one_call(edges: &[(usize, usize)], size: usize) -> usize {
    let mut set = DisjointSet::new();
    set.extend(size);
    set.merge_many(edges.iter().copied())
}

fn kruskal(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("kruskal");
    for size in [1_000, 100_000] {
        let edges = edges(size);
        assert_eq!(
            kruskal_one_by_one(&edges, size),
            kruskal_in_one_call(&edges, size),
            "the two replays disagree"
        );
        // A replay at 100,000 nodes takes milliseconds: flat sampling runs
        // each sample once, where the default would take far longer.
        if size > 10_000 {
            group.sampling_mode(SamplingMode::Flat).sample_size(20);
        }
        group.bench_with_input(BenchmarkId::new("merge", size), &edges, |bencher, edges| {
            bencher.iter(|| kruskal_one_by_one(black_box(edges), size))
        });
        group.bench_with_input(
            BenchmarkId::new("merge_many", size),
            &edges,
            |bencher, edges| bencher.iter(|| kruskal_in_one_call(black_box(edges), size)),
        );
    }
    group.finish();
}

criterion_group!(benches, kruskal);
criterion_main!(benches);
