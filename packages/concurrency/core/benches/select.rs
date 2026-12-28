//! `select`, ticks and tokens, in Rust alone.
//!
//! crossbeam-channel has the select and the ticks that threads use in Rust. It
//! cannot wake an asyncio task, and picks at random among what is ready. It
//! has no token, so that is beside a flag under a lock. The race that decides
//! anything is the Python one.

use std::convert::Infallible;
use std::hint::black_box;
use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use aloy_concurrency_core::channel::{Channel, Overflow};
use aloy_concurrency_core::select::{Source, try_select};
use aloy_concurrency_core::tick::Ticks;
use aloy_concurrency_core::token::Token;
use aloy_concurrency_core::wait::Rest;
use criterion::{Criterion, criterion_group, criterion_main};
use crossbeam_channel::{Select, unbounded};

fn forever(rest: Rest<'_>) -> Result<(), Infallible> {
    rest.rest(None, || Ok(false)).map(drop)
}

fn one_ready(criterion: &mut Criterion) {
    for count in [1, 3, 10] {
        let mut group = criterion.benchmark_group(format!("send, then select from {count}"));
        let channels: Vec<Channel<u32>> = (0..count)
            .map(|_| Channel::new(None, Overflow::Wait))
            .collect();
        let sources: Vec<_> = channels.iter().map(Source::Channel).collect();
        group.bench_function("aloy", |bencher| {
            bencher.iter(|| {
                channels[count / 2].try_send(black_box(1)).unwrap();
                try_select(&sources).unwrap()
            });
        });
        let ends: Vec<_> = (0..count).map(|_| unbounded::<u32>()).collect();
        group.bench_function("crossbeam", |bencher| {
            bencher.iter(|| {
                ends[count / 2].0.send(black_box(1)).unwrap();
                let mut select = Select::new();
                for (_, receiver) in &ends {
                    select.recv(receiver);
                }
                let chosen = select.try_select().unwrap();
                let index = chosen.index();
                (index, chosen.recv(&ends[index].1).unwrap())
            });
        });
        group.finish();
    }
}

fn quiet_ticks(criterion: &mut Criterion) {
    let hour = Duration::from_secs(3600);
    let mut group = criterion.benchmark_group("a look at a tick that is not due");
    let ours = Ticks::new(Instant::now(), hour.as_secs_f64());
    group.bench_function("aloy", |bencher| {
        bencher.iter(|| ours.try_receive(Instant::now()).unwrap_err());
    });
    let theirs = crossbeam_channel::tick(hour);
    group.bench_function("crossbeam", |bencher| {
        bencher.iter(|| theirs.try_recv().unwrap_err());
    });
    group.finish();
}

#[derive(Default)]
struct Flag(Mutex<bool>, Condvar);

impl Flag {
    fn set(&self) {
        *self.0.lock().unwrap() = true;
        self.1.notify_all();
    }

    fn wait(&self) {
        drop(self.1.wait_while(self.0.lock().unwrap(), |set| !*set));
    }
}

/// Has two threads answer each other `pairs` times.
fn answers<S: Sync>(pairs: &[(S, S)], set: fn(&S), wait: fn(&S)) -> Duration {
    let start = Instant::now();
    thread::scope(|scope| {
        scope.spawn(|| {
            for (question, answer) in pairs {
                wait(question);
                set(answer);
            }
        });
        for (question, answer) in pairs {
            set(question);
            wait(answer);
        }
    });
    start.elapsed()
}

fn tokens(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("set, and wait for the answer");
    group.sample_size(20);
    group.bench_function("aloy", |bencher| {
        bencher.iter_custom(|count| {
            let token = || Token::new(None);
            let pairs: Vec<_> = (0..count).map(|_| (token(), token())).collect();
            let wait = |token: &Token| match token.wait_with(forever) {
                Ok(()) => {}
                Err(never) => match never {},
            };
            answers(&pairs, Token::set, wait)
        });
    });
    group.bench_function("std", |bencher| {
        bencher.iter_custom(|count| {
            let flag = Flag::default;
            let pairs: Vec<_> = (0..count).map(|_| (flag(), flag())).collect();
            answers(&pairs, Flag::set, Flag::wait)
        });
    });
    group.finish();
}

criterion_group!(benches, one_ready, quiet_ticks, tokens);
criterion_main!(benches);
