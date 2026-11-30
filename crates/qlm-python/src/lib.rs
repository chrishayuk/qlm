//! Python bindings for the Q-LM engine: `import qlm`.
//!
//! One module per engine crate:
//! - [`graph`]: the working graph and lift counting (`q-lm/v4/wgraph.py` semantics, `TIE = "node"`);
//! - [`train`]: the HMM of contextual roles;
//! - [`decode`]: the signed log-linear decoder;
//! - [`metrics`]: metrics and watchable run directories;
//! - [`block`]: the embedding-native block (checkpoints, traced execution, counterfactual
//!   replay) and the linear-softmax objective;
//! - [`learn_attn`]: the attention step's forward pass and parameter gradient (`AttentionStep`,
//!   `attn_queries`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod block;
mod decode;
mod graph;
mod learn_attn;
mod metrics;
mod train;

fn to_py_json(py: Python<'_>, v: &serde_json::Value) -> PyResult<Py<PyAny>> {
    let json = py.import("json")?;
    Ok(json
        .call_method1("loads", (serde_json::to_string(v).expect("serialisable"),))?
        .unbind())
}

fn from_py_json(py: Python<'_>, o: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    let s: String = py.import("json")?.call_method1("dumps", (o,))?.extract()?;
    serde_json::from_str(&s).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pymodule]
fn qlm(m: &Bound<'_, PyModule>) -> PyResult<()> {
    graph::register(m)?;
    train::register(m)?;
    metrics::register(m)?;
    decode::register(m)?;
    block::register(m)?;
    learn_attn::register(m)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
