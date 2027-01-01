# aloy-concurrency-core

Channels, ticks, stop signals and a fair wait on several of them at once, with
no unsafe code. It is the core of the [aloy-concurrency] Python package, and
the [`aloy`](https://crates.io/crates/aloy) crate re-exports it as
`aloy::concurrency`.

| Type | Does |
| --- | --- |
| `Channel` | Passes each value to one receiver. A full one has its sender wait, or drops its oldest value |
| `Ticks` | Is ready at a steady rate, and never builds up a backlog |
| `Token` | Tells everybody to stop, once and for good, by hand or at a deadline |
| `RwLock` | Lets many read or one write, in turns, so that neither side starves the other |

`select_with` waits on any number of channels, ticks and tokens. A set token
comes first, and then the source that has gone longest without being chosen.

## When to use another crate

[crossbeam-channel] and [tokio] are the better choice for most programs in Rust
alone. They are mature, and a stream of values through a channel with no limit
takes several times as long here as in the standard library. Use this crate if
you need what it was written for:

- a wait that your own code can interrupt, as a language binding must;
- one channel that wakes threads and the tasks of a runtime of your own;
- a `select` that starves no source, and in which a stop signal comes first.

`RwLock` guards no data and hands out no guard, so Rust code mostly wants the
standard library's.

## Example

```rust
use std::time::{Duration, Instant};

use aloy_concurrency_core::select::{Received, Source, select_with};
use aloy_concurrency_core::wait::{WaitError, forever, within};
use aloy_concurrency_core::{Channel, Overflow, Ticks, Token};

// It holds the newest picture alone, and no sender waits.
let pictures = Channel::new(std::num::NonZeroUsize::new(1), Overflow::DropOldest);
pictures.send_with("first", forever).unwrap();
pictures.send_with("second", forever).unwrap();

let heartbeat = Ticks::new(Instant::now(), 0.01);
let stop = Token::new(None);
let sources = [
    Source::Channel(&pictures),
    Source::Ticks(&heartbeat),
    Source::Token(&stop),
];
assert_eq!(select_with(&sources, forever), Ok((0, Received::Value("second"))));
assert!(matches!(select_with(&sources, forever), Ok((1, Received::Tick(_)))));
stop.set();
assert_eq!(select_with(&sources, forever), Ok((2, Received::Set)));

// A wait can have a limit, and ends once the channel is closed and empty.
pictures.close();
let limit = within(Duration::from_secs(1));
assert_eq!(pictures.receive_with(limit), Err(WaitError::Closed));
```

To wait in another way, such as with a check for signals or in a task, see
[the crate's documentation](https://docs.rs/aloy-concurrency-core).

## Versions

The crate is versioned on its own, apart from the Python package. While it
is 0.x, a release that can break a caller is a minor bump. Rust 1.88 or
later. It depends on nothing, but for `nix` on macOS, whose timers it uses.

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT licence](LICENSE-MIT), at your option.

[aloy-concurrency]: https://github.com/OllieKampo/aloy/tree/main/packages/concurrency
[crossbeam-channel]: https://crates.io/crates/crossbeam-channel
[tokio]: https://crates.io/crates/tokio
