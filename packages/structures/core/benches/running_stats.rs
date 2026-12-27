//! Summaries fed a stream of readings, one `push` per value and in one
//! `push_slice`, at two lengths: a whole stream, and windows of 200 and
//! 100,000 values, which are also read after every push as a monitor
//! would read them.
//!
//! ```sh
//! cargo bench -p aloy-structures-core
//! ```
//!
//! This measures the core alone: the Python benchmark races the rivals.

use std::hint::black_box;

use std::num::NonZeroUsize;

use aloy_structures_core::running_stats::{Mode, RunningStats};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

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

    /// A reading near 50, as a sensor or a latency gives.
    fn reading(&mut self) -> f64 {
        let unit = (self.next() >> 11) as f64 / (1_u64 << 53) as f64;
        50.0 + 20.0 * (unit - 0.5)
    }
}

fn readings(length: usize) -> Vec<f64> {
    let mut random = Random(length as u64);
    (0..length).map(|_| random.reading()).collect()
}

fn whole_stream(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("whole_stream");
    for length in [1_000, 1_000_000] {
        let values = readings(length);
        group.throughput(Throughput::Elements(length as u64));
        group.bench_with_input(
            BenchmarkId::new("push", length),
            &values,
            |bencher, values| {
                bencher.iter(|| {
                    let mut stats = RunningStats::whole();
                    for &value in black_box(values) {
                        stats.push(value).unwrap();
                    }
                    stats.mean()
                })
            },
        );
        group.bench_with_input(
            BenchmarkId::new("push_slice", length),
            &values,
            |bencher, values| {
                bencher.iter(|| {
                    let mut stats = RunningStats::whole();
                    stats.push_slice(black_box(values)).unwrap();
                    stats.mean()
                })
            },
        );
    }
    group.finish();
}

fn windows(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("window");
    let values = readings(1_000_000);
    group.throughput(Throughput::Elements(values.len() as u64));
    for size in [200, 100_000] {
        let mode = Mode::Window(NonZeroUsize::new(size).unwrap());
        group.bench_with_input(
            BenchmarkId::new("push", size),
            &values,
            |bencher, values| {
                bencher.iter(|| {
                    let mut stats = RunningStats::new(mode);
                    for &value in black_box(values) {
                        stats.push(value).unwrap();
                    }
                    stats.mean()
                })
            },
        );
        group.bench_with_input(
            BenchmarkId::new("push_and_read", size),
            &values,
            |bencher, values| {
                bencher.iter(|| {
                    let mut stats = RunningStats::new(mode);
                    let mut outliers = 0;
                    for &value in black_box(values) {
                        if stats.zscore(value).abs() > 3.0 {
                            outliers += 1;
                        }
                        stats.push(value).unwrap();
                    }
                    (outliers, stats.max())
                })
            },
        );
        group.bench_with_input(
            BenchmarkId::new("push_slice", size),
            &values,
            |bencher, values| {
                bencher.iter(|| {
                    let mut stats = RunningStats::new(mode);
                    stats.push_slice(black_box(values)).unwrap();
                    stats.mean()
                })
            },
        );
    }
    group.finish();
}

/// A value every 5 ms through windows of 1 and of 500 seconds, which hold
/// the 200 and 100,000 values the count windows do.
fn time_windows(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("time_window");
    let values = readings(1_000_000);
    let times: Vec<f64> = (0..values.len()).map(|i| i as f64 * 0.005).collect();
    group.throughput(Throughput::Elements(values.len() as u64));
    for (held, duration) in [(200, 1.0), (100_000, 500.0)] {
        let mode = Mode::Duration(duration);
        let stream = (&values, &times);
        group.bench_with_input(
            BenchmarkId::new("push_at", held),
            &stream,
            |bencher, (values, times)| {
                bencher.iter(|| {
                    let mut stats = RunningStats::new(mode);
                    for (&value, &time) in black_box(values).iter().zip(black_box(*times)) {
                        stats.push_at(value, time).unwrap();
                    }
                    stats.mean()
                })
            },
        );
        group.bench_with_input(
            BenchmarkId::new("push_at_and_read", held),
            &stream,
            |bencher, (values, times)| {
                bencher.iter(|| {
                    let mut stats = RunningStats::new(mode);
                    let mut outliers = 0;
                    for (&value, &time) in black_box(values).iter().zip(black_box(*times)) {
                        stats.expire(time);
                        if stats.zscore(value).abs() > 3.0 {
                            outliers += 1;
                        }
                        stats.push_at(value, time).unwrap();
                    }
                    (outliers, stats.max())
                })
            },
        );
        group.bench_with_input(
            BenchmarkId::new("push_slice_at", held),
            &stream,
            |bencher, (values, times)| {
                bencher.iter(|| {
                    let mut stats = RunningStats::new(mode);
                    for (values, times) in black_box(values)
                        .chunks(100)
                        .zip(black_box(*times).chunks(100))
                    {
                        stats.push_slice_at(values, times).unwrap();
                    }
                    stats.mean()
                })
            },
        );
    }
    group.finish();
}

criterion_group!(benches, whole_stream, windows, time_windows);
criterion_main!(benches);
