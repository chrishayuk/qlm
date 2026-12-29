//! Bindings for `qlm_block::capability_address`: the counted table P(capability | state features), fitted from records.
//! `CapabilityAddress`, `fit_capability_address`, `CAPABILITY_FEATURE_FAMILIES`, `CAPABILITY_INPUT_FAMILIES`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block::capability_address as ca;
use qlm_program::capability::Id;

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

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCapabilityAddress>()?;
    m.add_function(wrap_pyfunction!(fit_capability_address, m)?)?;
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
