//! `Channel` against the standard library's channels, in Rust alone.
//!
//! The standard library's cannot wake an asyncio task, wait on several at
//! once or drop their oldest value, so this only shows what the lock and the
//! line of waiters cost. The race that decides anything is the Python one.

use std::convert::Infallible;
use std::hint::black_box;
use std::num::NonZeroUsize;
use std::sync::mpsc;
use std::thread;

use aloy_concurrency_core::channel::{Channel, Overflow};
use aloy_concurrency_core::wait::Rest;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};

const VALUES: u32 = 10_000;

fn channel(capacity: usize) -> Channel<u32> {
    Channel::new(NonZeroUsize::new(capacity), Overflow::Wait)
}

fn forever(rest: Rest<'_>) -> Result<(), Infallible> {
    rest.rest(None, || Ok(false)).map(drop)
}

fn one_thread(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("send and receive on one thread");
    let ours = channel(0);
    group.bench_function("aloy", |bencher| {
        bencher.iter(|| {
            ours.try_send(black_box(1)).unwrap();
            ours.try_receive().unwrap()
        });
    });
    let (sender, receiver) = mpsc::channel();
    group.bench_function("std", |bencher| {
        bencher.iter(|| {
            sender.send(black_box(1)).unwrap();
            receiver.try_recv().unwrap()
        });
    });
    group.finish();
}

fn two_threads(criterion: &mut Criterion) {
    // A capacity of 0 stands for none.
    for capacity in [0, 100, 1] {
        let name = format!("stream between two threads, capacity {capacity}");
        let mut group = criterion.benchmark_group(name);
        group
            .throughput(Throughput::Elements(VALUES.into()))
            .sample_size(20);
        group.bench_function("aloy", |bencher| {
            bencher.iter(|| {
                let ours = channel(capacity);
                thread::scope(|scope| {
                    scope.spawn(|| {
                        for value in 0..VALUES {
                            ours.send_with(value, forever).unwrap();
                        }
                        ours.close();
                    });
                    let mut count = 0;
                    while ours.receive_with(forever).is_ok() {
                        count += 1;
                    }
                    assert_eq!(count, VALUES);
                });
            });
        });
        group.bench_function("std", |bencher| {
            bencher.iter(|| {
                thread::scope(|scope| {
                    let receiver = if capacity == 0 {
                        let (sender, receiver) = mpsc::channel();
                        scope.spawn(move || (0..VALUES).try_for_each(|value| sender.send(value)));
                        receiver
                    } else {
                        let (sender, receiver) = mpsc::sync_channel(capacity);
                        scope.spawn(move || (0..VALUES).try_for_each(|value| sender.send(value)));
                        receiver
                    };
                    assert_eq!(receiver.iter().count(), VALUES as usize);
                });
            });
        });
        group.finish();
    }
}

criterion_group!(benches, one_thread, two_threads);
criterion_main!(benches);
