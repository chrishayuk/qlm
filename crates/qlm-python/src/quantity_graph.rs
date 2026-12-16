//! Bindings for transformations on the working graph (`qlm_block::quantity::{transform, graph}`):
//! `Capability` (an acquired capability offered to `derive`, every bound stated by the caller),
//! `write_quantities` (records, the goal and the derivations as typed nodes of a `Graph`) and
//! `answer_values` (the goal's answer distribution read from the graph).

use crate::call::{id_of, operation};
use crate::graph::PyGraph;
use crate::graph_state::state_err;
use crate::quantity::{value_f64, PyDerivations, PyQuantityState};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block::invoke::Invocable;
use qlm_block::quantity::graph::{self as qg, QuantityTypes};
use qlm_block::Domain;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Mode, NodeKind, Provenance};

/// An acquired capability offered to `derive`: a library entry (JSON text; two inputs, one output)
/// applied only inside its `domain` ("non_negative_integers" or "any"), each application bounded by
/// `work` steps and `store_bits` of callee store. `id` is its content identity.
#[pyclass(name = "Capability", module = "qlm", frozen, skip_from_py_object)]
pub(crate) struct PyCapability {
    pub(crate) inner: Invocable,
}

#[pymethods]
impl PyCapability {
    #[new]
    #[pyo3(signature = (entry, *, name, domain, work, store_bits))]
    fn new(entry: &str, name: String, domain: &str, work: u64, store_bits: u64) -> PyResult<Self> {
        let op = operation(entry)?;
        let domain = match domain {
            "non_negative_integers" => Domain::NonNegativeIntegers,
            "any" => Domain::Any,
            d => {
                return Err(PyValueError::new_err(format!(
                    "unknown domain {d:?} (non_negative_integers, any)"
                )))
            }
        };
        if op.inputs.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "capability {name} is not binary with one output"
            )));
        }
        let inner = Invocable {
            id: id_of(&op)?,
            name,
            op,
            domain,
            work,
            store_bits,
            contract: None,
        };
        inner.check().map_err(PyValueError::new_err)?;
        Ok(PyCapability { inner })
    }
    #[getter]
    fn id(&self) -> String {
        self.inner.id.to_string()
    }
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }
}

/// Writes a quantity state and its derivations onto `graph` (whose state budgets must be set): one
/// Quantity node per record, a Goal node for the question, one Result node per derivation beyond
/// level 0 (provenance "supplied" with the supplied operation's entry id for an ALU operation,
/// "acquired" with the capability's id for a capability), `derived_from` edges to its operands and the goal's `candidate` edges weighted by
/// each derivation's probability. Returns (record nodes, goal node, one node per derivation).
#[pyfunction]
fn write_quantities(
    graph: &mut PyGraph,
    state: &PyQuantityState,
    derivations: &PyDerivations,
) -> PyResult<(Vec<NodeId>, NodeId, Vec<NodeId>)> {
    let g = &mut graph.inner;
    let t = QuantityTypes::intern(g);
    let recs = qg::write_records(&state.inner, g, &t).map_err(state_err)?;
    let goal = g
        .add_node(
            NodeKind::Goal,
            Provenance {
                mode: Mode::Observed,
                by: None,
                op: "question".into(),
            },
        )
        .map_err(state_err)?;
    let nodes = qg::write_derivations(&derivations.inner, &recs, goal, g, &t).map_err(state_err)?;
    Ok((recs, goal, nodes))
}

/// The goal's answer distribution read from the graph: [(value text, value float, p)], candidate
/// weights summed by value in link order (equal to `Derivations.values()` of what was written).
#[pyfunction]
fn answer_values(graph: &mut PyGraph, goal: NodeId) -> Vec<(String, f64, f64)> {
    let t = QuantityTypes::intern(&mut graph.inner);
    qg::answer_values(&graph.inner, goal, &t)
        .iter()
        .map(|(v, p)| (v.to_string(), value_f64(v), *p))
        .collect()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCapability>()?;
    m.add_function(wrap_pyfunction!(write_quantities, m)?)?;
    m.add_function(wrap_pyfunction!(answer_values, m)?)?;
    Ok(())
}
