//! Python bindings for `aloy-structures-core`, imported as `aloy.structures._core`.
//!
//! This crate only translates: it converts arguments, maps Rust errors to
//! Python exceptions and releases the interpreter around long calls.
//! Algorithms belong in the core crate.

use pyo3::prelude::*;

mod disjoint_set;
mod interval_tree;
mod priority_queue;
mod running_stats;
mod shared;
mod trie;

/// The private extension module behind `aloy.structures`.
#[pymodule(name = "_core")]
fn core_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("__core_version__", aloy_structures_core::VERSION)?;
    module.add_class::<disjoint_set::DisjointSet>()?;
    module.add_class::<interval_tree::IntervalTree>()?;
    module.add_class::<priority_queue::PriorityQueue>()?;
    module.add_class::<running_stats::RunningStats>()?;
    module.add_class::<trie::Trie>()?;
    Ok(())
}
