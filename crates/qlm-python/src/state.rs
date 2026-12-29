//! The block's execution state for Python: incremental sessions (`Session`). Python asks the
//! engine for this state instead of rebuilding it.

use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block as b;
use std::sync::Arc;

/// A route as (node, weight) pairs, START's node as -1.
pub(crate) fn route_pairs(r: &b::Route) -> Vec<(i64, f64)> {
    r.iter()
        .map(|s| {
            let n = if s.node == b::START_NODE {
                -1
            } else {
                s.node as i64
            };
            (n, s.weight)
        })
        .collect()
}

/// Incremental execution of one sentence: a growing prefix whose next position alone is
/// computed when a token is appended (`qlm_block::Session`), with predictions equal to
/// full-sentence execution. Created by `BlockModel.session(policy)`.
fn refused(e: qlm_block::state::StateError) -> PyErr {
    PyValueError::new_err(format!("the token graph refused the token: {e:?}"))
}

#[pyclass(name = "Session", module = "qlm", unsendable)]
pub struct PySession {
    inner: b::Session<Arc<b::Model>>,
}

impl PySession {
    pub(crate) fn new(
        model: Arc<b::Model>,
        policy: b::Policy,
        path: b::ReadPath,
    ) -> PyResult<Self> {
        Ok(PySession {
            inner: b::Session::on_path(model, policy, path).map_err(PyValueError::new_err)?,
        })
    }

    fn check(&self, tok: usize) -> PyResult<()> {
        let v = self.inner.model().v;
        if tok > v {
            return Err(PyValueError::new_err(format!(
                "token {tok} out of range (words 0..{v}, END {v})"
            )));
        }
        Ok(())
    }
}

#[pymethods]
impl PySession {
    /// The appended tokens.
    #[getter]
    fn tokens(&self) -> Vec<usize> {
        self.inner.tokens()
    }

    /// Summed log-probability (nats) of the appended tokens; None if any was appended unscored.
    #[getter]
    fn total_logp(&self) -> Option<f64> {
        self.inner.total_logp()
    }

    /// Positions appended unscored.
    #[getter]
    fn unscored(&self) -> usize {
        self.inner.unscored()
    }

    /// Per appended position, its route ((node, weight), START as -1) and log-probability, or
    /// None where the token was appended unscored.
    fn history(&self) -> Vec<Option<(Vec<(i64, f64)>, f64)>> {
        self.inner
            .history()
            .iter()
            .map(|h| h.as_ref().map(|(r, lp)| (route_pairs(r), *lp)))
            .collect()
    }

    /// The next position's logits (V1) and route.
    fn next_logits<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray1<f64>>, Vec<(i64, f64)>) {
        let (z, r) = self.inner.next_logits();
        (z.into_pyarray(py), route_pairs(&r))
    }

    /// The next token's log-probabilities over words and END (V1).
    fn next_log_probs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.next_log_probs().into_pyarray(py)
    }

    /// Append a token; returns its log-probability given the prefix.
    fn push(&mut self, tok: usize) -> PyResult<f64> {
        self.check(tok)?;
        self.inner.try_push(tok).map_err(refused)
    }

    /// Append a token without scoring it.
    fn push_unscored(&mut self, tok: usize) -> PyResult<()> {
        self.check(tok)?;
        self.inner.try_push_unscored(tok).map_err(refused)
    }

    /// Incremental reads always address the bounded token graph.
    #[getter]
    fn read_path(&self) -> &'static str {
        "graph"
    }

    /// Token nodes in the session's working graph.
    #[getter]
    fn graph_tokens(&self) -> Option<usize> {
        (self.inner.token_graph()).map(|g| g.graph_ref().token_nodes().len())
    }

    /// The next token drawn from the model's distribution by a uniform draw u in [0, 1).
    fn sample(&self, u: f64) -> PyResult<usize> {
        if !(0.0..1.0).contains(&u) {
            return Err(PyValueError::new_err("u must be in [0, 1)"));
        }
        Ok(self.inner.sample(u))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySession>()
}
