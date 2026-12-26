//! Bindings for dense node features (`qlm_wgraph::dense`, `dense_address`, `linalg`): declaration, storage, bilinear
//! addressing, the weighted read, and transformation with write-back.
//!
//! Dense types cross as names (declared with `Graph.declare_dense`). Vectors cross as lists of floats or 1-D numpy
//! arrays; matrices as 2-D numpy arrays or lists of equal-length rows. A refused operation raises `StateError` naming
//! the reason. The `Graph` methods are in `graph.rs` (one `#[pymethods]` block per class); they call these.

use crate::graph::PyGraph;
use crate::graph_state::state_err;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_wgraph as g;
use qlm_wgraph::basics::{NodeId, TypeId};

type Scored = Vec<(NodeId, f64)>;

/// A vector: a 1-D float64 array or a sequence of floats.
pub(crate) fn vector(v: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(a) = v.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(a.as_array().iter().copied().collect());
    }
    v.extract::<Vec<f64>>().map_err(|_| {
        PyValueError::new_err("a vector must be a 1-D float array or a list of floats")
    })
}

/// A matrix: a 2-D float64 array or a list of equal-length rows.
pub(crate) fn matrix(m: &Bound<'_, PyAny>) -> PyResult<g::Matrix> {
    if let Ok(a) = m.extract::<PyReadonlyArray2<'_, f64>>() {
        let (r, c) = a.as_array().dim();
        let data = a.as_array().iter().copied().collect();
        return g::Matrix::new(r, c, data).map_err(state_err);
    }
    let rows: Vec<Vec<f64>> = m.extract().map_err(|_| {
        PyValueError::new_err("a matrix must be a 2-D float array or a list of rows of floats")
    })?;
    g::Matrix::from_rows(&rows).map_err(state_err)
}

const UNDECLARED: g::StateError = g::StateError::Malformed("an undeclared dense type");

impl PyGraph {
    /// A declared dense type's id.
    fn dense_type(&self, name: &str) -> PyResult<TypeId> {
        self.known(name)
            .filter(|&t| self.inner.dense_width(t).is_some())
            .ok_or_else(|| state_err(UNDECLARED))
    }

    pub(crate) fn declare_dense_(&mut self, name: &str, width: usize) -> PyResult<()> {
        self.inner
            .declare_dense(name, width)
            .map(|_| ())
            .map_err(state_err)
    }

    pub(crate) fn set_dense_(&mut self, n: NodeId, t: &str, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let t = self.dense_type(t)?;
        let v = vector(v)?;
        self.inner.set_dense(n, t, &v).map_err(state_err)
    }

    pub(crate) fn dense_(&self, n: NodeId, t: &str) -> Option<Vec<f64>> {
        let t = self.dense_type(t).ok()?;
        self.inner.dense(n, t).map(<[f64]>::to_vec)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn address_dense_(
        &mut self,
        from_node: NodeId,
        q: &str,
        k: &str,
        qmap: &Bound<'_, PyAny>,
        kmap: &Bound<'_, PyAny>,
        bias_attr: Option<&str>,
        beta: Option<&Bound<'_, PyAny>>,
        causal: bool,
    ) -> PyResult<Scored> {
        let (q, k) = (self.dense_type(q)?, self.dense_type(k)?);
        let (qmap, kmap) = (matrix(qmap)?, matrix(kmap)?);
        let beta = beta.map(vector).transpose()?;
        let bias_attr = bias_attr.map(|a| self.tid(a)).transpose()?;
        let bias = match (bias_attr, &beta) {
            (Some(a), Some(b)) => Some((a, b.as_slice())),
            (None, None) => None,
            _ => {
                return Err(PyValueError::new_err(
                    "bias_attr and beta are given together or not at all",
                ))
            }
        };
        let a = g::DenseBilinear {
            q,
            k,
            qmap: &qmap,
            kmap: &kmap,
            bias,
            causal,
        };
        a.scores(&self.inner, from_node).map_err(state_err)
    }

    pub(crate) fn read_dense_(&self, weights: Scored, t: &str) -> PyResult<Vec<f64>> {
        let t = self.dense_type(t)?;
        self.inner.read_dense(&weights, t).map_err(state_err)
    }

    pub(crate) fn set_dense_transformed_(
        &mut self,
        n: NodeId,
        out: &str,
        m: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let out = self.dense_type(out)?;
        let (m, x) = (matrix(m)?, vector(x)?);
        self.inner
            .set_dense_transformed(n, out, &m, &x)
            .map_err(state_err)
    }
}

/// `v · M`: a vector (as long as M has rows) times a matrix.
#[pyfunction]
fn apply_matrix(m: &Bound<'_, PyAny>, v: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    matrix(m)?.apply(&vector(v)?).map_err(state_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(apply_matrix, m)?)?;
    Ok(())
}
