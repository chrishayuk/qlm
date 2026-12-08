//! The block's execution state for Python: incremental sessions (`Session`) and role-block
//! state (`BlockModel.roles`, `role_inputs`, `role_features`). Python asks the engine for this
//! state instead of rebuilding it (HMM filtering, role projection and normalisation).

use crate::args::err;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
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

pub(crate) fn matrix<'py>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    data: Vec<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    Ok(numpy::ndarray::Array2::from_shape_vec((rows, cols), data)
        .map_err(err)?
        .into_pyarray(py))
}

/// The model's role blocks, in state order: kind, dim, states (K), P (K x dim), mu (dim), scl,
/// the table T ((V + 2) x K; static and attended) and the HMM (pi, A, E; occurrence and the
/// legacy static section).
pub(crate) fn roles<'py>(py: Python<'py>, m: &b::Model) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for r in &m.roles {
        let o = PyDict::new(py);
        let k = r.states();
        o.set_item("kind", r.kind.name())?;
        o.set_item("dim", r.dim)?;
        o.set_item("states", k)?;
        o.set_item("p", matrix(py, k, r.dim, r.p.clone())?)?;
        o.set_item("mu", r.mu.clone().into_pyarray(py))?;
        o.set_item("scl", r.scl)?;
        if let Some(t) = &r.table {
            o.set_item("table", matrix(py, t.len() / k, k, t.clone())?)?;
        }
        if let Some(h) = &r.hmm {
            o.set_item("pi", h.pi.clone().into_pyarray(py))?;
            o.set_item("a", matrix(py, h.k, h.k, h.a.clone())?)?;
            o.set_item("e", matrix(py, h.k, h.v1, h.e.clone())?)?;
        }
        out.append(o)?;
    }
    Ok(out)
}

/// Per block, its inputs u at every position of `seq` (len(seq) x K).
pub(crate) fn role_inputs<'py>(
    py: Python<'py>,
    m: &b::Model,
    seq: &[usize],
    policy: &b::Policy,
) -> PyResult<Bound<'py, PyList>> {
    let n = seq.len();
    let u = py.detach(|| m.role_inputs(seq, n, policy));
    let out = PyList::empty(py);
    for (bi, r) in m.roles.iter().enumerate() {
        let k = r.states();
        let data: Vec<f64> = u.iter().flat_map(|row| row[bi].iter().copied()).collect();
        out.append(matrix(py, n, k, data)?)?;
    }
    Ok(out)
}

/// The role columns g at every position of `seq` (len(seq) x role width).
pub(crate) fn role_features<'py>(
    py: Python<'py>,
    m: &b::Model,
    seq: &[usize],
    policy: &b::Policy,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = seq.len();
    let g = py.detach(|| m.role_features(seq, n, policy));
    matrix(py, n, m.role_width(), g.into_iter().flatten().collect())
}

/// Incremental execution of one sentence: a growing prefix whose next position alone is
/// computed when a token is appended (`qlm_block::Session`), with predictions equal to
/// full-sentence execution. Created by `BlockModel.session(policy)`.
fn refused(e: qlm_wgraph::StateError) -> PyErr {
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
        self.inner.tokens().to_vec()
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

    /// The read path: "array" or "graph".
    #[getter]
    fn read_path(&self) -> &'static str {
        match self.inner.read_path() {
            b::ReadPath::Array => "array",
            b::ReadPath::Graph { .. } => "graph",
        }
    }

    /// Token nodes in the session's working graph (None on the array path).
    #[getter]
    fn graph_tokens(&self) -> Option<usize> {
        (self.inner.token_graph()).map(|g| g.graph().borrow().token_nodes().len())
    }

    /// The next token drawn from the model's distribution by a uniform draw u in [0, 1).
    fn sample(&self, u: f64) -> PyResult<usize> {
        if !(0.0..1.0).contains(&u) {
            return Err(PyValueError::new_err("u must be in [0, 1)"));
        }
        Ok(self.inner.sample(u))
    }

    /// The role blocks' filter state after the appended tokens: per block, the occurrence
    /// posterior (K; zero before any token), empty for blocks without a filter.
    fn role_state<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyArray1<f64>>> {
        self.inner
            .role_state()
            .into_iter()
            .map(|u| u.into_pyarray(py))
            .collect()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySession>()
}
