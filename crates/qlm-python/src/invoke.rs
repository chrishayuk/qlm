//! Bindings for `qlm_block::invoke`: capabilities addressed, bound, executed and written over the
//! working graph. `Invocable`, `CountedKeys`, `BindTable`, `operands`, `state_features`,
//! `write_constant`, `is_constant`, `invoke_step`.

use crate::call::{id_of, operation};
use crate::graph::PyGraph;
use crate::graph_state::{exact, to_py, write_err};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_alu::{Alu, Limits};
use qlm_block::invoke as iv;
use qlm_block::quantity::graph::QuantityTypes;
use qlm_block::Domain;
use qlm_wgraph::basics::NodeId;
use std::collections::HashMap;

pub(crate) fn parse_domain(d: &str) -> PyResult<Domain> {
    match d {
        "non_negative_integers" => Ok(Domain::NonNegativeIntegers),
        "any" => Ok(Domain::Any),
        d => Err(PyValueError::new_err(format!(
            "unknown domain {d:?} (non_negative_integers, any)"
        ))),
    }
}

pub(crate) fn parse_bindings(b: &str) -> PyResult<iv::Bindings> {
    match b {
        "distinct" => Ok(iv::Bindings::Distinct),
        "with_repetition" => Ok(iv::Bindings::WithRepetition),
        b => Err(PyValueError::new_err(format!(
            "unknown bindings {b:?} (distinct, with_repetition)"
        ))),
    }
}

/// A capability offered to the cycle: a library entry (JSON; one output, no memory), applied only
/// inside `domain`, each execution bounded by `work` steps and `store_bits`.
#[pyclass(name = "Invocable", module = "qlm", frozen, skip_from_py_object)]
pub(crate) struct PyInvocable {
    pub(crate) inner: iv::Invocable,
}

#[pymethods]
impl PyInvocable {
    #[new]
    #[pyo3(signature = (entry, *, name, domain, work, store_bits))]
    fn new(entry: &str, name: String, domain: &str, work: u64, store_bits: u64) -> PyResult<Self> {
        let op = operation(entry)?;
        let inner = iv::Invocable {
            id: id_of(&op)?,
            name,
            op,
            domain: parse_domain(domain)?,
            work,
            store_bits,
            contract: None,
        };
        inner
            .check()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyInvocable { inner })
    }
    #[getter]
    fn id(&self) -> String {
        self.inner.id.to_string()
    }
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }
    #[getter]
    fn arity(&self) -> usize {
        self.inner.arity()
    }
}

/// Counted naive Bayes keys over `n` classes (add-`alpha`).
#[pyclass(name = "CountedKeys", module = "qlm")]
pub(crate) struct PyCountedKeys {
    inner: iv::CountedKeys,
}

#[pymethods]
impl PyCountedKeys {
    #[new]
    fn new(n: usize, alpha: f64) -> PyResult<Self> {
        Ok(PyCountedKeys {
            inner: iv::CountedKeys::new(n, alpha).map_err(PyValueError::new_err)?,
        })
    }
    fn count(&mut self, c: usize, features: Vec<String>) -> PyResult<()> {
        self.inner
            .count(c, &features)
            .map_err(PyValueError::new_err)
    }
    fn log_posterior(&self, features: Vec<String>) -> Vec<f64> {
        self.inner.log_posterior(&features)
    }
}

/// Counted binding of operands to a capability's input slots.
#[pyclass(name = "BindTable", module = "qlm")]
pub(crate) struct PyBindTable {
    pub(crate) inner: iv::BindTable,
}

#[pymethods]
impl PyBindTable {
    #[new]
    fn new(alpha: f64) -> PyResult<Self> {
        Ok(PyBindTable {
            inner: iv::BindTable::new(alpha).map_err(PyValueError::new_err)?,
        })
    }
    fn count(
        &mut self,
        cap: usize,
        arity: usize,
        slot: usize,
        features: Vec<String>,
    ) -> PyResult<()> {
        (self.inner.count(cap, arity, slot, &features)).map_err(PyValueError::new_err)
    }
    fn score(&self, cap: usize, per_slot: Vec<Vec<String>>) -> f64 {
        let v: Vec<&[String]> = per_slot.iter().map(|x| x.as_slice()).collect();
        self.inner.score(cap, &v)
    }
}

/// The graph's operand nodes (Quantity, then Result nodes with a value) and their binding
/// features; `extra` maps a node to more features.
#[pyfunction]
#[pyo3(signature = (graph, extra = None))]
fn operands(
    graph: &mut PyGraph,
    extra: Option<HashMap<NodeId, Vec<String>>>,
) -> PyResult<Vec<(NodeId, Vec<String>)>> {
    let t = crate::graph_state::declare(&mut graph.inner, QuantityTypes::declare_in)?;
    let ex = extra.unwrap_or_default();
    Ok(iv::operands(&graph.inner, &t, &|n| {
        ex.get(&n).cloned().unwrap_or_default()
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))?
    .into_iter()
    .map(|o| (o.node, o.feats))
    .collect())
}

/// Writes a caller-declared constant operand (a Quantity node marked `constant`, provenance supplied) holding
/// `value` (int, Fraction or bool) and returns its node; `operands` offers it with features `kind:constant`,
/// `constant:<value>`. The engine declares no constant itself.
#[pyfunction]
fn write_constant(graph: &mut PyGraph, value: &Bound<'_, PyAny>) -> PyResult<NodeId> {
    let t = crate::graph_state::declare(&mut graph.inner, QuantityTypes::declare_in)?;
    let v = exact(value)?;
    iv::write_constant(&mut graph.inner, &t, v).map_err(write_err)
}

/// Whether `node` is a caller-declared constant.
#[pyfunction]
fn is_constant(graph: &PyGraph, node: NodeId) -> bool {
    iv::is_constant(&graph.inner, node)
}

/// Features of the graph's typed state.
#[pyfunction]
fn state_features(graph: &mut PyGraph) -> PyResult<Vec<String>> {
    let t = crate::graph_state::declare(&mut graph.inner, QuantityTypes::declare_in)?;
    iv::state_features(&graph.inner, &t).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// One step of the cycle (see `qlm_block::invoke::invoke_step`): `address` holds the log-scores of
/// `caps` from any scorer (e.g. `CountedKeys.log_posterior` over graph features). Returns the candidates, most
/// probable first, as dicts: cap (index into `caps`), operands (nodes, slot order), value, prob,
/// node (the Result node, or None with write=False). `result_bits` and `work_bits` bound the ALU
/// (each capability's own `work` and `store_bits` bound its execution). `bindings` is `"distinct"` (each operand
/// in at most one slot: the step's behaviour before R11a) or `"with_repetition"` (`square = multiply(x, x)`);
/// `max_bindings` bounds the enumeration per capability in both, refused beyond.
#[pyfunction]
#[pyo3(signature = (graph, goal, caps, address, bind, operands, *, top_caps, max_operands, max_bindings, result_bits, work_bits, require = None, write = true, bindings = "distinct"))]
#[allow(clippy::too_many_arguments)]
fn invoke_step<'py>(
    py: Python<'py>,
    graph: &mut PyGraph,
    goal: NodeId,
    caps: Vec<PyRef<'py, PyInvocable>>,
    address: Vec<f64>,
    bind: &PyBindTable,
    operands: Vec<(NodeId, Vec<String>)>,
    top_caps: usize,
    max_operands: usize,
    max_bindings: usize,
    result_bits: u64,
    work_bits: u64,
    require: Option<NodeId>,
    write: bool,
    bindings: &str,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let t = crate::graph_state::declare(&mut graph.inner, QuantityTypes::declare_in)?;
    let caps: Vec<iv::Invocable> = caps.iter().map(|c| c.inner.clone()).collect();
    let ops: Vec<iv::Operand> = (operands.into_iter())
        .map(|(node, feats)| iv::Operand { node, feats })
        .collect();
    let cfg = iv::InvokeConfig {
        top_caps,
        max_operands,
        max_bindings,
        bindings: parse_bindings(bindings)?,
        require,
        write,
    };
    let alu = Alu::new(Limits::bounded(result_bits, work_bits));
    let out = iv::invoke_step(
        &mut graph.inner,
        &t,
        goal,
        &caps,
        &address,
        &bind.inner,
        &ops,
        &cfg,
        &alu,
    )
    .map_err(PyValueError::new_err)?;
    out.iter()
        .map(|c| {
            let d = PyDict::new(py);
            d.set_item("cap", c.cap)?;
            d.set_item("operands", c.operands.clone())?;
            d.set_item("value", to_py(py, &c.value)?)?;
            d.set_item("prob", c.prob)?;
            d.set_item("node", c.node)?;
            Ok(d)
        })
        .collect()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyInvocable>()?;
    m.add_class::<PyCountedKeys>()?;
    m.add_class::<PyBindTable>()?;
    m.add_function(wrap_pyfunction!(operands, m)?)?;
    m.add_function(wrap_pyfunction!(state_features, m)?)?;
    m.add_function(wrap_pyfunction!(write_constant, m)?)?;
    m.add_function(wrap_pyfunction!(is_constant, m)?)?;
    m.add_function(wrap_pyfunction!(invoke_step, m)?)?;
    Ok(())
}
