# aloy

Data structures and algorithms from aloy, in pure Rust. Aloy is a family
of small Python packages, with Rust where a benchmark earns it; this crate
re-exports each Rust core as a module named after its Python package,
behind a feature of the same name.

| Feature | Module | Holds |
| --- | --- | --- |
| `structures` (default) | `aloy::structures` | A priority queue whose items change priority, a disjoint set, an interval tree, a trie and running statistics |

```toml
[dependencies]
aloy = "0.1"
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

More areas join as their cores are released: geometry, graphs and
concurrency. A minor release of a core is a minor release here. Rust 1.88
or later.

The Python packages, their design and the source are at
<https://github.com/OllieKampo/aloy>.

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT licence](LICENSE-MIT), at your option.
