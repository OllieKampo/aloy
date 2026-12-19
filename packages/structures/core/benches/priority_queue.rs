//! The priority queue against the standard library's `BinaryHeap`, replaying
//! the calls Dijkstra's algorithm makes on a random graph with eight edges
//! per node.
//!
//! ```sh
//! cargo bench -p aloy-structures-core
//! ```
//!
//! `BinaryHeap` cannot change a priority, so its replay pushes a duplicate
//! instead and skips stale entries as they pop, as Rust code without an
//! indexed heap does. Both replays must pop the nodes in the order the trace
//! recorded, which holds because no two pushes share a priority.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
use std::hint::black_box;

use aloy_structures_core::number::Number;
use aloy_structures_core::priority::Priority;
use aloy_structures_core::priority_queue::{PriorityQueue, Ties};
use criterion::{BenchmarkId, Criterion, SamplingMode, criterion_group, criterion_main};

#[derive(Clone, Copy)]
enum Call {
    Push(usize, f64),
    Pop,
}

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

    /// A weight in [1, 2), from the top 53 bits.
    fn weight(&mut self) -> f64 {
        1.0 + (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Records Dijkstra's algorithm from node 0: its calls, and the nodes it settles in order.
fn search_trace(size: usize) -> (Vec<Call>, Vec<usize>) {
    let mut random = Random(size as u64);
    let graph: Vec<Vec<(usize, f64)>> = (0..size)
        .map(|_| {
            (0..8)
                .map(|_| (random.below(size), random.weight()))
                .collect()
        })
        .collect();
    let mut best = vec![f64::INFINITY; size];
    let mut settled = vec![false; size];
    best[0] = 0.0;
    // The bits of a non-negative float order as the float does.
    let mut heap = BinaryHeap::from([Reverse((0.0f64.to_bits(), 0))]);
    let mut calls = vec![Call::Push(0, 0.0)];
    let mut pops = Vec::with_capacity(size);
    while let Some(Reverse((bits, node))) = heap.pop() {
        let distance = f64::from_bits(bits);
        if settled[node] || best[node] != distance {
            continue;
        }
        settled[node] = true;
        calls.push(Call::Pop);
        pops.push(node);
        for &(next, weight) in &graph[node] {
            let found = distance + weight;
            if !settled[next] && found < best[next] {
                best[next] = found;
                heap.push(Reverse((found.to_bits(), next)));
                calls.push(Call::Push(next, found));
            }
        }
    }
    let pushed: Vec<u64> = calls
        .iter()
        .filter_map(|call| match call {
            Call::Push(_, distance) => Some(distance.to_bits()),
            Call::Pop => None,
        })
        .collect();
    let distinct: HashSet<u64> = pushed.iter().copied().collect();
    assert_eq!(
        distinct.len(),
        pushed.len(),
        "a priority repeats: change the seed"
    );
    (calls, pops)
}

fn replay_queue(calls: &[Call], size: usize) -> Vec<usize> {
    let mut queue = PriorityQueue::new(false, Ties::Fifo);
    let mut pops = Vec::with_capacity(size);
    for &call in calls {
        match call {
            Call::Push(node, distance) => {
                let number = Number::try_from(distance).expect("a distance is never nan");
                queue
                    .push(node, Priority::from(number))
                    .expect("every priority is a number");
            }
            Call::Pop => pops.push(queue.pop().expect("the trace never pops an empty queue").0),
        }
    }
    pops
}

fn replay_binary_heap(calls: &[Call], size: usize) -> Vec<usize> {
    let mut heap = BinaryHeap::new();
    // A node's queued distance. NaN marks a node already popped, since NaN equals nothing.
    let mut current = vec![f64::NAN; size];
    let mut pops = Vec::with_capacity(size);
    for &call in calls {
        match call {
            Call::Push(node, distance) => {
                current[node] = distance;
                heap.push(Reverse((distance.to_bits(), node)));
            }
            Call::Pop => loop {
                let Reverse((bits, node)) =
                    heap.pop().expect("the trace never pops an empty queue");
                if current[node] == f64::from_bits(bits) {
                    current[node] = f64::NAN;
                    pops.push(node);
                    break;
                }
            },
        }
    }
    pops
}

fn search(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("search");
    for size in [1_000, 100_000] {
        let (calls, pops) = search_trace(size);
        assert!(
            replay_queue(&calls, size) == pops,
            "aloy pops differ from the trace"
        );
        assert!(
            replay_binary_heap(&calls, size) == pops,
            "BinaryHeap pops differ from the trace"
        );
        // A replay at 100,000 nodes takes tens of milliseconds: flat sampling
        // runs each sample once, where the default would need minutes.
        if size > 10_000 {
            group.sampling_mode(SamplingMode::Flat).sample_size(20);
        }
        group.bench_with_input(BenchmarkId::new("aloy", size), &calls, |bencher, calls| {
            bencher.iter(|| replay_queue(black_box(calls), size))
        });
        group.bench_with_input(
            BenchmarkId::new("BinaryHeap", size),
            &calls,
            |bencher, calls| bencher.iter(|| replay_binary_heap(black_box(calls), size)),
        );
    }
    group.finish();
}

criterion_group!(benches, search);
criterion_main!(benches);
