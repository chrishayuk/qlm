//! Bindings for dense node features: declaration and storage.
//!
//! Dense types cross as names (declared with `Graph.declare_dense`). Vectors cross as lists of floats or 1-D numpy
//! arrays; matrices as 2-D numpy arrays or lists of equal-length rows. A refused operation raises `StateError` naming
//! the reason. The `Graph` methods are in `graph.rs` (one `#[pymethods]` block per class); they call these.

use crate::graph::PyGraph;
use crate::graph_state::state_err;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block::state as g;
use qlm_block::state::{NodeId, TypeId};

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
pub(crate) fn matrix(m: &Bound<'_, PyAny>) -> PyResult<qlm_block::maths::Matrix> {
    if let Ok(a) = m.extract::<PyReadonlyArray2<'_, f64>>() {
        let (r, c) = a.as_array().dim();
        let data = a.as_array().iter().copied().collect();
        return qlm_block::maths::Matrix::new(r, c, data).map_err(state_err);
    }
    let rows: Vec<Vec<f64>> = m.extract().map_err(|_| {
        PyValueError::new_err("a matrix must be a 2-D float array or a list of rows of floats")
    })?;
    qlm_block::maths::Matrix::from_rows(&rows).map_err(state_err)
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
}
