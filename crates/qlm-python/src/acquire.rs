//! Acquiring capabilities and merging libraries in-process: `acquire(request)` runs a `qlm-synth`
//! request ([`qlm_synth::json::run_request`], the binary's own path) and `merge(documents)` merges
//! libraries of acquired programs ([`qlm_synth::json::merge`], `qlm-synth merge FILE...`).
//!
//! Requests and results are the JSON forms of `qlm_synth::json`, as dicts. A request carries its own
//! budgets (`plan`, `terms`, `budget`, and `time_limit_secs` for wall-clock cancellation): nothing is
//! defaulted here. The GIL is released while the engine searches.

use crate::{from_py_json, to_py_json};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Acquires a program from the examples of `request` (a dict in the `qlm-synth` request form) and
/// returns the result as the binary prints it (a dict). Raises ValueError for a request that is
/// refused or an acquisition that fails; a spent budget or the time limit is a result that says so.
#[pyfunction]
fn acquire(py: Python<'_>, request: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let v = from_py_json(py, request)?;
    let cancel = Arc::new(AtomicBool::new(false));
    let out = py.detach(|| qlm_synth::json::run_request(&v, cancel));
    to_py_json(py, &out.map_err(PyValueError::new_err)?)
}

/// Merges libraries (a list of dicts, each with `capabilities`, `library` and/or `ids`, as
/// `qlm-synth merge` reads them) into one store: `{"capabilities": {...}, "ids": [...]}`, the ids
/// of the `library` entries in order. Raises ValueError for a malformed or inconsistent document.
#[pyfunction]
fn merge(py: Python<'_>, documents: Vec<Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
    let docs = (documents.iter())
        .map(|d| from_py_json(py, d))
        .collect::<PyResult<Vec<_>>>()?;
    let out = py.detach(|| qlm_synth::json::merge(&docs));
    to_py_json(py, &out.map_err(PyValueError::new_err)?)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(acquire, m)?)?;
    m.add_function(wrap_pyfunction!(merge, m)?)?;
    Ok(())
}
