//! Python bindings for `aloy-__area__-core`, imported as `aloy.__area__._core`.
//!
//! This crate only translates: it converts arguments, maps Rust errors to
//! Python exceptions and releases the interpreter around long calls.
//! Algorithms belong in the core crate.

use pyo3::prelude::*;

/// The private extension module behind `aloy.__area__`.
#[pymodule(name = "_core")]
fn core_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("__core_version__", aloy___area___core::VERSION)?;
    Ok(())
}
