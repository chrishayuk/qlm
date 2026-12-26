//! Bindings for the common addressing contract (`qlm_wgraph::address`): `Lift`, `Same`, `HasValue`,
//! `Follow`, `Back` (each `address(graph, from_node) -> [(node, score)]`, highest first, ties by
//! node id) and the shared normalisation `normalise`.
//!
//! Types are named as in the graph's typed state (`graph_state`); a name the graph never used
//! addresses nothing.

use crate::graph::{PyGraph, PyLiftTable};
use crate::graph_state::exact;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_alu::Value;
use qlm_wgraph as g;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Address;

type Scored = Vec<(NodeId, f64)>;

/// Statistical addressing: the query node's `q`-features meet earlier nodes' `k`-features through a
/// lift table (the working graph's own pass when `from_node` is the current position).
#[pyclass(name = "Lift", module = "qlm", frozen, skip_from_py_object)]
struct PyLift {
    q: String,
    k: String,
    table: g::LiftTable,
}

#[pymethods]
impl PyLift {
    #[new]
    fn new(q: String, k: String, table: &PyLiftTable) -> Self {
        PyLift {
            q,
            k,
            table: table.inner.clone(),
        }
    }
    fn address(&self, graph: &mut PyGraph, from_node: NodeId) -> PyResult<Scored> {
        let (q, k) = graph
            .inner
            .types
            .try_pair(&self.q, &self.k)
            .map_err(crate::graph_state::state_err)?;
        let a = g::Lift {
            q,
            k,
            table: &self.table,
        };
        a.address(&mut graph.inner, from_node)
            .map_err(crate::graph_state::state_err)
    }
}

/// Statistical addressing of typed nodes: the query node's `q`-features meet the `k`-features written on typed
/// nodes (`Graph.set_features`) through a lift table, scored as `Lift` scores token nodes. Token prediction never
/// reads typed features.
#[pyclass(name = "LiftTyped", module = "qlm", frozen, skip_from_py_object)]
struct PyLiftTyped {
    q: String,
    k: String,
    table: g::LiftTable,
}

#[pymethods]
impl PyLiftTyped {
    #[new]
    fn new(q: String, k: String, table: &PyLiftTable) -> Self {
        PyLiftTyped {
            q,
            k,
            table: table.inner.clone(),
        }
    }
    fn address(&self, graph: &mut PyGraph, from_node: NodeId) -> PyResult<Scored> {
        let (q, k) = graph
            .inner
            .types
            .try_pair(&self.q, &self.k)
            .map_err(crate::graph_state::state_err)?;
        let a = g::LiftTyped {
            q,
            k,
            table: &self.table,
        };
        a.address(&mut graph.inner, from_node)
            .map_err(crate::graph_state::state_err)
    }
}

/// Exact identity: every other node whose attribute `k` equals the query node's attribute `q`
/// (score 1).
#[pyclass(name = "Same", module = "qlm", frozen, skip_from_py_object)]
struct PySame {
    q: String,
    k: String,
}

#[pymethods]
impl PySame {
    #[new]
    fn new(q: String, k: String) -> Self {
        PySame { q, k }
    }
    fn address(&self, graph: &mut PyGraph, from_node: NodeId) -> PyResult<Scored> {
        match (graph.known(&self.q), graph.known(&self.k)) {
            (Some(q), Some(k)) => g::Same { q, k }
                .address(&mut graph.inner, from_node)
                .map_err(crate::graph_state::state_err),
            _ => Ok(Vec::new()),
        }
    }
}

/// Exact value: every node whose attribute `k` equals `value` (score 1); the query node is not used.
#[pyclass(name = "HasValue", module = "qlm", frozen, skip_from_py_object)]
struct PyHasValue {
    k: String,
    value: Value,
}

#[pymethods]
impl PyHasValue {
    #[new]
    fn new(k: String, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(PyHasValue {
            k,
            value: exact(value)?,
        })
    }
    fn address(&self, graph: &mut PyGraph, from_node: NodeId) -> PyResult<Scored> {
        match graph.known(&self.k) {
            Some(k) => g::HasValue {
                k,
                value: self.value.clone(),
            }
            .address(&mut graph.inner, from_node)
            .map_err(crate::graph_state::state_err),
            None => Ok(Vec::new()),
        }
    }
}

/// A relation, forwards: the targets of the query node's `rel` edges, scored by edge weight.
#[pyclass(name = "Follow", module = "qlm", frozen, skip_from_py_object)]
struct PyFollow {
    rel: String,
}

#[pymethods]
impl PyFollow {
    #[new]
    fn new(rel: String) -> Self {
        PyFollow { rel }
    }
    fn address(&self, graph: &mut PyGraph, from_node: NodeId) -> PyResult<Scored> {
        match graph.known(&self.rel) {
            Some(rel) => g::Follow { rel }
                .address(&mut graph.inner, from_node)
                .map_err(crate::graph_state::state_err),
            None => Ok(Vec::new()),
        }
    }
}

/// A relation, backwards: the sources of `rel` edges into the query node (score 1).
#[pyclass(name = "Back", module = "qlm", frozen, skip_from_py_object)]
struct PyBack {
    rel: String,
}

#[pymethods]
impl PyBack {
    #[new]
    fn new(rel: String) -> Self {
        PyBack { rel }
    }
    fn address(&self, graph: &mut PyGraph, from_node: NodeId) -> PyResult<Scored> {
        match graph.known(&self.rel) {
            Some(rel) => g::Back { rel }
                .address(&mut graph.inner, from_node)
                .map_err(crate::graph_state::state_err),
            None => Ok(Vec::new()),
        }
    }
}

/// Scored nodes as read weights: `norm` "raw" (unchanged), "sum" (positive scores over their sum),
/// "softmax" (needs `temperature` > 0) or "top_k" (needs `k`: the first k, unchanged).
#[pyfunction]
#[pyo3(signature = (scored, norm, *, temperature=None, k=None))]
fn normalise(
    scored: Scored,
    norm: &str,
    temperature: Option<f64>,
    k: Option<usize>,
) -> PyResult<Scored> {
    let n = match (norm, temperature, k) {
        ("raw", None, None) => g::Norm::Raw,
        ("sum", None, None) => g::Norm::Sum,
        ("softmax", Some(t), None) if t > 0.0 && t.is_finite() => {
            g::Norm::Softmax { temperature: t }
        }
        ("softmax", _, None) => {
            return Err(PyValueError::new_err(
                "softmax needs a finite temperature > 0",
            ))
        }
        ("top_k", None, Some(k)) => g::Norm::TopK(k),
        ("top_k", None, None) => return Err(PyValueError::new_err("top_k needs k")),
        ("raw" | "sum" | "softmax" | "top_k", _, _) => {
            return Err(PyValueError::new_err(format!(
                "{norm}: temperature is for softmax and k for top_k only"
            )))
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown normalisation {norm:?} (raw, sum, softmax, top_k)"
            )))
        }
    };
    g::normalise(&scored, n).map_err(PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLift>()?;
    m.add_class::<PyLiftTyped>()?;
    m.add_class::<PySame>()?;
    m.add_class::<PyHasValue>()?;
    m.add_class::<PyFollow>()?;
    m.add_class::<PyBack>()?;
    m.add_function(wrap_pyfunction!(normalise, m)?)?;
    Ok(())
}
