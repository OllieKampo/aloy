//! The Rust home of aloy.
//!
//! Aloy is a family of small Python packages with Rust cores: data
//! structures, geometry, polling, graphs and concurrency tools that the
//! Python standard library lacks. Each package installs alone, so
//! `pip install aloy-structures` gives `import aloy.structures`.
//!
//! Every algorithm and data structure lives in a pure-Rust core crate with
//! no Python dependency, such as `aloy-structures-core`. Those cores will be
//! released on crates.io later, and this crate will then re-export them
//! behind one feature per area.
//!
//! Version 0.0.1 has no API. It reserves the name for that release.
//!
//! The Python packages, their design and the source are at
//! <https://github.com/OllieKampo/aloy>.

#![no_std]
