//! Python bindings for `aloy-concurrency-core`, imported as `aloy.concurrency._core`.
//!
//! This crate only translates: it converts arguments, maps Rust errors to
//! Python exceptions and releases the interpreter around long calls.
//! Algorithms belong in the core crate.

mod atomic;
mod cancel_token;
mod channel;
mod exit;
mod rwlock;
mod select;
mod task;
mod tick;
mod waiting;

use pyo3::prelude::*;

/// The private extension module behind `aloy.concurrency`.
#[pymodule(name = "_core")]
fn core_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<atomic::AtomicInt>()?;
    module.add_class::<atomic::AtomicRef>()?;
    module.add_class::<cancel_token::CancelToken>()?;
    module.add_class::<channel::Channel>()?;
    module.add_class::<rwlock::AsyncGuard>()?;
    module.add_class::<rwlock::Guard>()?;
    module.add_class::<rwlock::RWLock>()?;
    module.add_class::<tick::Ticks>()?;
    module.add_class::<task::Pending>()?;
    module.add_function(wrap_pyfunction!(select::select, module)?)?;
    module.add_function(wrap_pyfunction!(select::begin_select, module)?)?;
    module.add(
        "ChannelClosed",
        module.py().get_type::<channel::ChannelClosed>(),
    )?;
    atomic::quicken_add(module.py())?;
    exit::prepare(module)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("__core_version__", aloy_concurrency_core::VERSION)?;
    Ok(())
}
