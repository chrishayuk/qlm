//! Bindings for `qlm_block::capability_address`: capability selection as a read of the working graph's Capability
//! nodes, scored by a counted table P(capability | state features) fitted from execution records.
//! `CapabilityAddress`, `fit_capability_address`, `capability_records`, `capability_features`,
//! `write_capability_nodes`, `capability_candidates`, `CAPABILITY_FEATURE_FAMILIES`, `CAPABILITY_INPUT_FAMILIES`.

use crate::call::PyLibrary;
use crate::from_py_json;
use crate::graph::PyGraph;
use crate::invoke::{parse_domain, PyInvocable};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_block::capability_address as ca;
use qlm_block::quantity::graph::QuantityTypes;
use qlm_block::ModelLibrary;
use qlm_program::capability::Id;
use qlm_program::template::Template;
use qlm_wgraph::basics::NodeId;

fn err(s: impl Into<String>) -> PyErr {
    PyValueError::new_err(s.into())
}

fn id(s: &str) -> PyResult<Id> {
    s.parse()
        .map_err(|e| err(format!("capability id {s:?}: {e:?}")))
}

/// A fitted capability address (counted naive Bayes over named feature families; class A). Content-addressed:
/// `content_id`; `to_json()` / `CapabilityAddress.from_json(text)` (the id verified on load).
#[pyclass(
    name = "CapabilityAddress",
    module = "qlm",
    frozen,
    skip_from_py_object
)]
pub(crate) struct PyCapabilityAddress {
    pub(crate) inner: ca::CapabilityAddress,
}

#[pymethods]
impl PyCapabilityAddress {
    #[staticmethod]
    fn from_json(text: &str) -> PyResult<Self> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| err(e.to_string()))?;
        Ok(PyCapabilityAddress {
            inner: ca::CapabilityAddress::from_json(&v).map_err(err)?,
        })
    }
    fn to_json(&self) -> String {
        self.inner.to_json().to_string()
    }
    #[getter]
    fn content_id(&self) -> String {
        self.inner.content_hex()
    }
    #[getter]
    fn families(&self) -> Vec<String> {
        self.inner.families().to_vec()
    }
    #[getter]
    fn smoothing(&self) -> f64 {
        self.inner.smoothing()
    }
    #[getter]
    fn records(&self) -> u64 {
        self.inner.records()
    }
    #[getter]
    fn vocabulary(&self) -> usize {
        self.inner.vocabulary()
    }
    /// (capability id, records) in id order.
    fn capabilities(&self) -> Vec<(String, u64)> {
        (self.inner.capabilities())
            .map(|(i, n)| (i.to_string(), n))
            .collect()
    }
    /// Log-probabilities of `candidates` (ids) given `features`, normalised over the candidates.
    fn log_scores(&self, features: Vec<String>, candidates: Vec<String>) -> PyResult<Vec<f64>> {
        let c: Vec<Id> = candidates.iter().map(|s| id(s)).collect::<PyResult<_>>()?;
        Ok(self.inner.log_scores(&features, &c))
    }
}

/// Fits the table from `records`, a list of `(features, capability_id)`, with add-`smoothing` estimates, reading
/// `families` (names from `CAPABILITY_FEATURE_FAMILIES`).
#[pyfunction]
#[pyo3(signature = (records, smoothing, *, families))]
fn fit_capability_address(
    records: Vec<(Vec<String>, String)>,
    smoothing: f64,
    families: Vec<String>,
) -> PyResult<PyCapabilityAddress> {
    let rs: Vec<ca::CapabilityRecord> = (records.into_iter())
        .map(|(features, c)| {
            Ok(ca::CapabilityRecord {
                features,
                capability: id(&c)?,
            })
        })
        .collect::<PyResult<_>>()?;
    Ok(PyCapabilityAddress {
        inner: ca::fit_capability_address(&rs, smoothing, &families).map_err(err)?,
    })
}

/// The records of an Accepted chain of `run_cycle` (its `template`, `results` and `verdict`), run from `inputs` and
/// `constants` toward `goal`: per invoke step, `(features, capability_id)`. A chain that is not accepted is refused.
#[pyfunction]
#[pyo3(signature = (graph, chain, inputs, constants, *, families, goal = None))]
fn capability_records<'py>(
    py: Python<'py>,
    graph: &mut PyGraph,
    chain: &Bound<'py, PyDict>,
    inputs: Vec<NodeId>,
    constants: Vec<NodeId>,
    families: Vec<String>,
    goal: Option<NodeId>,
) -> PyResult<Vec<(Vec<String>, String)>> {
    let item = |k: &str| {
        chain
            .get_item(k)?
            .ok_or_else(|| err(format!("chain lacks {k:?}")))
    };
    if item("verdict")?.extract::<String>()? != "accept" {
        return Err(err("records come from Accepted chains only"));
    }
    let template = Template::from_json(&from_py_json(py, &item("template")?)?).map_err(err)?;
    let results: Vec<Vec<NodeId>> = item("results")?.extract()?;
    let families = ca::check_families(&families).map_err(err)?;
    let t = crate::graph_state::declare(&mut graph.inner, QuantityTypes::declare_in)?;
    let rs = ca::records_from_steps(
        &graph.inner,
        &t,
        &families,
        &template.steps,
        &results,
        &inputs,
        &constants,
        goal,
    )
    .map_err(err)?;
    Ok((rs.into_iter())
        .map(|r| (r.features, r.capability.to_string()))
        .collect())
}

/// The features of the whole graph's state (no derivation) in `families`, for supplied records and inspection.
#[pyfunction]
#[pyo3(signature = (graph, inputs, constants, *, families, goal = None))]
fn capability_features(
    graph: &mut PyGraph,
    inputs: Vec<NodeId>,
    constants: Vec<NodeId>,
    families: Vec<String>,
    goal: Option<NodeId>,
) -> PyResult<Vec<String>> {
    let families = ca::check_families(&families).map_err(err)?;
    let t = crate::graph_state::declare(&mut graph.inner, QuantityTypes::declare_in)?;
    let view = ca::StateView {
        inputs: &inputs,
        constants: &constants,
        steps: &[],
        results: &[],
        goal,
    };
    Ok(ca::capability_features(&graph.inner, &t, &view, &families))
}

fn model_library(l: &PyLibrary) -> PyResult<ModelLibrary> {
    ModelLibrary::new(l.inner.clone()).map_err(err)
}

/// Writes one Capability node per entry of `library` (as a composed session does from `capabilities/1`), in id
/// order; returns the nodes.
#[pyfunction]
fn write_capability_nodes(graph: &mut PyGraph, library: &PyLibrary) -> PyResult<Vec<NodeId>> {
    model_library(library)?
        .write_nodes(&mut graph.inner)
        .map_err(err)
}

/// The graph's Capability nodes resolved through `library`: `{"nodes", "caps" (Invocables, named by id),
/// "not_callable" [(node, reason)]}`. A node the library does not hold is refused.
#[pyfunction]
#[pyo3(signature = (graph, library, *, domain, work, store_bits))]
fn capability_candidates<'py>(
    py: Python<'py>,
    graph: &PyGraph,
    library: &PyLibrary,
    domain: &str,
    work: u64,
    store_bits: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let lib = model_library(library)?;
    let c = ca::capability_candidates(
        &graph.inner,
        &lib,
        None,
        parse_domain(domain)?,
        work,
        store_bits,
    )
    .map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("nodes", c.nodes)?;
    let caps: Vec<Py<PyInvocable>> = (c.caps.into_iter())
        .map(|inner| Py::new(py, PyInvocable { inner }))
        .collect::<PyResult<_>>()?;
    d.set_item("caps", caps)?;
    d.set_item("not_callable", c.not_callable)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCapabilityAddress>()?;
    m.add_function(wrap_pyfunction!(fit_capability_address, m)?)?;
    m.add_function(wrap_pyfunction!(capability_records, m)?)?;
    m.add_function(wrap_pyfunction!(capability_features, m)?)?;
    m.add_function(wrap_pyfunction!(write_capability_nodes, m)?)?;
    m.add_function(wrap_pyfunction!(capability_candidates, m)?)?;
    m.add("CAPABILITY_FEATURE_FAMILIES", ca::all_families())?;
    m.add(
        "CAPABILITY_INPUT_FAMILIES",
        ca::INPUT_FAMILIES
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>(),
    )?;
    Ok(())
}
