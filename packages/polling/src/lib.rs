//! Python bindings for `aloy-polling-core`, imported as `aloy.polling._core`.
//!
//! This crate only translates: it converts arguments, maps Rust errors to
//! Python exceptions and releases the interpreter around long calls.
//! Algorithms belong in the core crate.

mod schedule;
mod socket;

use pyo3::prelude::*;

/// The private extension module behind `aloy.polling`.
#[pymodule(name = "_core")]
fn core_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<schedule::Schedule>()?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("__core_version__", aloy_polling_core::VERSION)?;
    Ok(())
}
