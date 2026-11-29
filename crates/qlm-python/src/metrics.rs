//! Bindings for observability (`qlm-metrics`): `Metrics`, `Run`, `file_sha256`.

use crate::{from_py_json, to_py_json};
use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_metrics as qm;

/// Mergeable metrics with the standard capability breakdown (qlm-metrics): sums only, so
/// shards and workers merge exactly.
#[pyclass(name = "Metrics", module = "qlm", skip_from_py_object)]
#[derive(Clone)]
struct PyMetrics {
    inner: qm::Metrics,
}

#[pymethods]
impl PyMetrics {
    #[new]
    fn new() -> Self {
        PyMetrics {
            inner: qm::Metrics::new(),
        }
    }

    /// Add tokens: bits, sentence positions, target frequency ranks (-1 unseen), END flags,
    /// seen-earlier flags, and optionally a reference model's bits on the same tokens.
    #[pyo3(signature = (bits, positions, ranks, is_end, seen_before, ref_bits=None))]
    fn add_tokens(
        &mut self,
        bits: Vec<f64>,
        positions: Vec<usize>,
        ranks: Vec<i64>,
        is_end: Vec<bool>,
        seen_before: Vec<bool>,
        ref_bits: Option<Vec<f64>>,
    ) -> PyResult<()> {
        let n = bits.len();
        if [
            positions.len(),
            ranks.len(),
            is_end.len(),
            seen_before.len(),
        ]
        .iter()
        .any(|&l| l != n)
            || ref_bits.as_ref().is_some_and(|r| r.len() != n)
        {
            return Err(PyValueError::new_err(
                "all token arrays must have the same length",
            ));
        }
        for i in 0..n {
            self.inner.add_token(&qm::TokenObs {
                bits: bits[i],
                ref_bits: ref_bits.as_ref().map(|r| r[i]),
                position: positions[i],
                rank: (ranks[i] >= 0).then_some(ranks[i] as usize),
                is_end: is_end[i],
                seen_before: seen_before[i],
            });
        }
        Ok(())
    }

    /// Add role posteriors (T x K): utilisation and entropy of contextual roles. model: the
    /// snapshot the states belong to (e.g. its file hash); merges check it.
    #[pyo3(signature = (post, model=""))]
    fn add_roles(&mut self, post: PyReadonlyArray2<'_, f64>, model: &str) -> PyResult<()> {
        let a = post.as_array();
        let k = a.shape()[1];
        let r = self
            .inner
            .roles
            .get_or_insert_with(|| qm::RoleStats::for_model(k, model));
        if r.model != model || r.mass.len() != k {
            return Err(PyValueError::new_err(
                "role posteriors from a different model or state count",
            ));
        }
        for row in a.rows() {
            r.add_posterior(&row.to_vec());
        }
        Ok(())
    }

    fn op(&mut self, name: &str, calls: u64, seconds: f64, items: u64) {
        self.inner.op(name, calls, (seconds * 1e9) as u64, items);
    }

    fn merge(&mut self, other: &PyMetrics) -> PyResult<()> {
        self.inner
            .merge(&other.inner)
            .map_err(PyValueError::new_err)
    }

    fn report(&self, title: &str) -> String {
        self.inner.report(title)
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        to_py_json(py, &self.inner.to_json())
    }
}

/// A run directory watchable from outside while the run is going: events.jsonl (appended,
/// flushed per event) and status.json (replaced atomically).
#[pyclass(name = "Run", module = "qlm", unsendable)]
struct PyRun {
    inner: qm::RunDir,
}

#[pymethods]
impl PyRun {
    #[new]
    fn new(py: Python<'_>, dir: &str, info: &Bound<'_, PyAny>) -> PyResult<Self> {
        let info = from_py_json(py, info)?;
        Ok(PyRun {
            inner: qm::RunDir::create(dir, &info)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        })
    }

    fn event(&mut self, py: Python<'_>, kind: &str, fields: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = from_py_json(py, fields)?;
        self.inner
            .event(kind, v)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Write a status snapshot; with metrics, its standard breakdown is included.
    #[pyo3(signature = (fields, metrics=None))]
    fn status(
        &mut self,
        py: Python<'_>,
        fields: &Bound<'_, PyAny>,
        metrics: Option<&PyMetrics>,
    ) -> PyResult<()> {
        let mut v = from_py_json(py, fields)?;
        if let (Some(m), serde_json::Value::Object(o)) = (metrics, &mut v) {
            o.insert("metrics".into(), m.inner.to_json());
            o.insert(
                "report".into(),
                serde_json::Value::String(m.inner.report("")),
            );
        }
        self.inner
            .status(&v)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Refresh the heartbeat (call at least every heartbeat_every seconds).
    fn heartbeat(&mut self) -> PyResult<()> {
        self.inner
            .heartbeat()
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// True once RUN_DIR/cancel exists.
    fn cancelled(&self) -> bool {
        self.inner.cancelled()
    }

    /// End the run: "completed", "failed" or "cancelled". Releases the writer lock.
    #[pyo3(signature = (state="completed", fields=None))]
    fn finish(
        &mut self,
        py: Python<'_>,
        state: &str,
        fields: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let st: &'static str = match state {
            "completed" => "completed",
            "failed" => "failed",
            "cancelled" => "cancelled",
            x => return Err(PyValueError::new_err(format!("unknown state {x:?}"))),
        };
        let v = match fields {
            Some(f) => from_py_json(py, f)?,
            None => serde_json::json!({}),
        };
        self.inner
            .finish(st, v)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn run_id(&self) -> String {
        self.inner.run_id.clone()
    }
}

/// SHA-256 of a file (corpus and split identities for run records).
#[pyfunction]
fn file_sha256(path: &str) -> PyResult<String> {
    qm::file_sha256(path).map_err(|e| PyValueError::new_err(e.to_string()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMetrics>()?;
    m.add_class::<PyRun>()?;
    m.add_function(wrap_pyfunction!(file_sha256, m)?)?;
    Ok(())
}
