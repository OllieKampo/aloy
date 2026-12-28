//! `RwLock` against the standard library's, in Rust alone.
//!
//! The standard library's cannot wake an asyncio task, knows nothing of who
//! holds it, and promises no turns, so this only shows what those cost. The
//! race that decides anything is the Python one. The atomics have none here:
//! the counter is the standard library's, and the reference is Python's.

use std::convert::Infallible;
use std::hint::black_box;
use std::sync;
use std::thread;

use aloy_concurrency_core::rwlock::{Access, Holder, RwLock};
use aloy_concurrency_core::wait::Rest;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};

const TURNS: u32 = 2_000;

fn forever(rest: Rest<'_>) -> Result<(), Infallible> {
    rest.rest(None, || Ok(false)).map(drop)
}

fn alone(criterion: &mut Criterion) {
    for (name, access) in [("read", Access::Read), ("write", Access::Write)] {
        let mut group = criterion.benchmark_group(format!("{name} alone"));
        let ours = RwLock::new();
        group.bench_function("aloy", |bencher| {
            bencher.iter(|| {
                let holder = Holder::thread();
                ours.enter_with(access, holder, forever).unwrap();
                ours.exit(access, holder);
            });
        });
        let theirs = sync::RwLock::new(1);
        group.bench_function("std", |bencher| {
            bencher.iter(|| match access {
                Access::Read => *black_box(theirs.read().unwrap()),
                Access::Write => *black_box(theirs.write().unwrap()),
            });
        });
        group.finish();
    }
}

/// Four threads, of which each writes once in 20 turns.
fn shared(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("four threads that read and seldom write");
    group
        .throughput(Throughput::Elements(4 * u64::from(TURNS)))
        .sample_size(20);
    let side = |turn: u32| {
        if turn.is_multiple_of(20) {
            Access::Write
        } else {
            Access::Read
        }
    };
    let ours = RwLock::new();
    group.bench_function("aloy", |bencher| {
        bencher.iter(|| {
            four(|| {
                let holder = Holder::thread();
                for turn in 0..TURNS {
                    ours.enter_with(side(turn), holder, forever).unwrap();
                    ours.exit(side(turn), holder);
                }
            });
        });
    });
    let theirs = sync::RwLock::new(1);
    group.bench_function("std", |bencher| {
        bencher.iter(|| {
            four(|| {
                for turn in 0..TURNS {
                    match side(turn) {
                        Access::Read => *black_box(theirs.read().unwrap()),
                        Access::Write => *black_box(theirs.write().unwrap()),
                    };
                }
            });
        });
    });
    group.finish();
}

fn four(work: impl Fn() + Sync) {
    thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(&work);
        }
    });
}

criterion_group!(benches, alone, shared);
criterion_main!(benches);
