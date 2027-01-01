# aloy

Data structures, algorithms and channels from aloy, in pure Rust. Aloy is a family
of small Python packages with Rust cores; this crate re-exports each core
as a module named after its Python package, behind a feature of the same
name.

| Feature | Module | Holds |
| --- | --- | --- |
| `structures` (default) | `aloy::structures` | A priority queue whose items change priority, a disjoint set, an interval tree, a trie and running statistics |
| `concurrency` | `aloy::concurrency` | Channels, ticks and stop signals with a fair select over them all, and a lock for readers and writers |

```toml
[dependencies]
aloy = { version = "0.3", features = ["concurrency"] }
```

```rust
use aloy::structures::{DisjointSet, Trie};

let mut network = DisjointSet::new();
network.extend(3);
network.merge(0, 1);
assert!(network.connected(0, 1));

let mut codes = Trie::new();
codes.insert("+44", "UK");
codes.insert("+441481", "Guernsey");
assert_eq!(codes.longest_prefix("+441481720000"), Some((7, &"Guernsey")));
```

With that feature, a thread can wait for a job and a stop signal at once:

```rust
use aloy::concurrency::select::{Received, Source, select_with};
use aloy::concurrency::wait::forever;
use aloy::concurrency::{Channel, Overflow, Token};

let (jobs, stop) = (Channel::new(None, Overflow::Wait), Token::new(None));
let sources = [Source::Channel(&jobs), Source::Token(&stop)];
jobs.send_with("sweep", forever).unwrap();
assert_eq!(select_with(&sources, forever), Ok((0, Received::Value("sweep"))));
stop.set(); // on any thread
assert_eq!(select_with(&sources, forever), Ok((1, Received::Set)));
```

More areas join as their cores are released: geometry, graphs and polling. A
minor release of a core is a minor release here. Rust 1.88 or later.

The Python packages, their design and the source are at
<https://github.com/OllieKampo/aloy>.

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT licence](LICENSE-MIT), at your option.
