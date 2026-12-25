# aloy-structures-core

Five data structures in pure Rust, with no dependencies and no unsafe code.
It is the core of the [aloy-structures] Python package, and the
[`aloy`](https://crates.io/crates/aloy) crate re-exports it as
`aloy::structures`.

| Type | Answers |
| --- | --- |
| `PriorityQueue` | What comes next, when a queued item can change priority or leave early |
| `DisjointSet` | Whether two items share a group, as groups merge |
| `IntervalTree` | What overlaps a range or covers a point, and where the gaps are |
| `Trie` | Which keys start with a prefix, and the longest key that starts a string |
| `RunningStats` | The mean, spread, shape, trend and quantiles of a stream, whole, over the last n values or s seconds, or by half-life |

## Example

```rust
use aloy_structures_core::interval_tree::Span;
use aloy_structures_core::{IntervalTree, Trie};

let span = |start, end| Span::new(start, end).unwrap();
let mut bookings = IntervalTree::new();
bookings.insert(span(540, 630), "planning");
bookings.insert(span(780, 840), "review");
assert_eq!(bookings.gaps(span(630, 900)), [span(630, 780), span(840, 900)]);

let mut codes = Trie::new();
codes.insert("+44", "UK");
codes.insert("+441481", "Guernsey");
assert_eq!(codes.longest_prefix("+441481720000"), Some((7, &"Guernsey")));
```

The types work on what the Python binding hands them: dense integer ids,
numbers and byte strings. A queue holds `usize` ids whose priorities are
numbers or tuples of numbers, and a disjoint set's items are the ids `0`
to `len() - 1`. Each type's reasons, rivals and benchmarks are in the
[design notes].

## Versions

The crate is versioned on its own, apart from the Python package. While it
is 0.x, a release that can break a caller is a minor bump. Rust 1.88 or
later.

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT licence](LICENSE-MIT), at your option.

[aloy-structures]: https://github.com/OllieKampo/aloy/tree/main/packages/structures
[design notes]: https://github.com/OllieKampo/aloy/blob/main/docs/structures.md
