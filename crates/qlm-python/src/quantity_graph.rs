//! Bindings for transformations on the working graph (`qlm_block::quantity::{transform, graph}`):
//! `Capability` (an acquired capability offered to `derive`, every bound stated by the caller),
//! `derive_on_graph` (records, the goal and every derivation computed on a `Graph` itself) and
//! `answer_values` (the goal's answer distribution read from the graph).

use crate::call::{id_of, operation};
use crate::graph::PyGraph;
use crate::graph_state::{state_err, write_err};
use crate::quantity::{alu, derive_config, value_f64, PyDerivations, PyPolicy, PyQuantityState};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block::cycle::{apply_writes, GraphWrite};
use qlm_block::invoke::Invocable;
use qlm_block::quantity::graph::QuantityOp;
use qlm_block::quantity::graph::{self as qg, QuantityTypes};
use qlm_block::state::NodeId;
use qlm_block::state::NodeKind;
use qlm_block::Domain;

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
        inner
            .check()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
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

/// Derives on `graph` itself: the state's records are written as Quantity nodes (provenance "observed"), a Goal is
/// written for the question, and every transformation reads its operands from the graph and writes its Result there
/// before the next level reads it (`qlm_block::quantity::graph::derive_on_graph`, the one derivation path; Result
/// nodes carry provenance "supplied" with the supplied operation's entry id, or "acquired" with the capability's id).
/// The goal's `candidate` edges carry each derivation's probability. Arguments as `derive`. Returns (record nodes,
/// goal node, the derivations, one node per derivation). On error the call releases
/// all its nodes and links. As with any discarded region, type names can stay
/// interned and the graph's mutation revision can advance.
#[pyfunction]
#[pyo3(signature = (graph, state, policy, *, ops, depth, beam, max_abs, bound_from, result_bits, work_bits, max_expansions, max_work, capabilities=Vec::new()))]
#[allow(clippy::too_many_arguments)]
fn derive_on_graph(
    graph: &mut PyGraph,
    state: &PyQuantityState,
    policy: Bound<'_, PyAny>,
    ops: Vec<String>,
    depth: usize,
    beam: usize,
    max_abs: Option<String>,
    bound_from: usize,
    result_bits: u64,
    work_bits: u64,
    max_expansions: u64,
    max_work: u64,
    capabilities: Vec<PyRef<'_, PyCapability>>,
) -> PyResult<(Vec<NodeId>, NodeId, PyDerivations, Vec<NodeId>)> {
    let cfg = derive_config(
        ops,
        depth,
        beam,
        max_abs,
        bound_from,
        max_expansions,
        max_work,
        &capabilities,
    )?;
    let g = &mut graph.inner;
    let region = g.open_remaining_region().map_err(state_err)?;
    let result = (|| {
        let t = crate::graph_state::declare(g, |w| {
            if cfg.depth > 0 && (!cfg.ops.is_empty() || !cfg.capabilities.is_empty()) {
                Ok(qlm_block::cycle::CycleTypes::declare_in(
                    w,
                    qlm_block::compose::SESSION_EFFECT_ROLES,
                )?
                .quantity)
            } else {
                QuantityTypes::declare_in(w)
            }
        })?;
        let recs = qg::write_records(&state.inner, g, &t).map_err(write_err)?;
        let question = [GraphWrite::Node {
            kind: NodeKind::Goal,
            provenance: QuantityOp::Question.observed(),
        }];
        let goal = (apply_writes(g, None, &question).map_err(write_err)?).nodes[0].1;
        let mut p = PyPolicy::new(policy);
        let alu = alu(result_bits, work_bits);
        match qg::derive_on_graph(&state.inner, &mut p, &cfg, &alu, g, &t, &recs, goal) {
            Ok((d, nodes)) => {
                // The caller can inspect every derivation, including unselected
                // ones. Keeping the entire append preserves all returned IDs.
                let keep: Vec<_> = (region.start()..g.len()).collect();
                g.commit_region(&region, &keep).map_err(state_err)?;
                Ok((recs, goal, PyDerivations { inner: d }, nodes))
            }
            Err(e) => Err(p.error.take().unwrap_or_else(|| PyValueError::new_err(e))),
        }
    })();
    if result.is_err() {
        g.discard_region(&region).map_err(state_err)?;
    }
    result
}

/// The goal's answer distribution read from the graph: [(value text, value float, p)], candidate
/// weights summed by value in link order (equal to `Derivations.values()` of what was written).
#[pyfunction]
fn answer_values(graph: &mut PyGraph, goal: NodeId) -> PyResult<Vec<(String, f64, f64)>> {
    let t = crate::graph_state::declare(&mut graph.inner, QuantityTypes::declare_in)?;
    Ok(qg::answer_values(&graph.inner, goal, &t)
        .iter()
        .map(|(v, p)| (v.to_string(), value_f64(v), *p))
        .collect())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCapability>()?;
    m.add_function(wrap_pyfunction!(derive_on_graph, m)?)?;
    m.add_function(wrap_pyfunction!(answer_values, m)?)?;
    Ok(())
}
