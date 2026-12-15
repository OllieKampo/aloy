//! Python bindings for `aloy-graphs-core`, imported as `aloy.graphs._core`.
//!
//! This crate only translates: it converts arguments, maps Rust errors to
//! Python exceptions and releases the interpreter around long calls.
//! Algorithms belong in the core crate.

use pyo3::prelude::*;

/// The private extension module behind `aloy.graphs`.
#[pymodule(name = "_core")]
fn core_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("__core_version__", aloy_graphs_core::VERSION)?;
    Ok(())
}
