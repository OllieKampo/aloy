# aloy

Aloy is a family of small Python packages with Rust cores. Each installs
alone: `pip install aloy-structures` gives `import aloy.structures`.

This crate holds the `aloy` name on crates.io for the project's Rust side.
Version 0.0.1 has no API. The pure-Rust cores behind the Python packages,
such as `aloy-structures-core`, will be released as Rust crates later, and
this crate will then re-export them.

The Python packages, their design and the source are at
<https://github.com/OllieKampo/aloy>.

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT licence](LICENSE-MIT), at your option.
