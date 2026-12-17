//! A node id with the reconstruction epoch it was taken in (`qlm_block::compose::reconstruct::StampedNode`): the one
//! value type a composed session hands out for a node (its mentions, reads, graph copy and refusals), and what an
//! edit request names a node by. A bare int is read only while the session is at epoch 0; once a reconstruction was
//! adopted it is refused (`UnstampedId`), never read as whatever holds that number now.

use pyo3::prelude::*;
use qlm_block::compose::reconstruct::Epoch;
use qlm_wgraph::basics::NodeId;

/// A node id and the reconstruction epoch it was taken in. It is never read as a bare number (no `__index__` or
/// `__int__`: an id of an earlier epoch could name another node now): an edit request and a session's graph copy read
/// it in its epoch; `.node` is the number, for a caller that keeps the epoch itself.
#[pyclass(
    name = "StampedNode",
    module = "qlm",
    frozen,
    eq,
    hash,
    skip_from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct StampedNode {
    #[pyo3(get)]
    pub node: NodeId,
    #[pyo3(get)]
    pub epoch: u32,
}

#[pymethods]
impl StampedNode {
    #[new]
    fn new(node: NodeId, epoch: u32) -> Self {
        StampedNode { node, epoch }
    }
    fn __repr__(&self) -> String {
        format!("StampedNode(node={}, epoch={})", self.node, self.epoch)
    }
}

/// `n` stamped with `epoch`, as a Python object.
pub(crate) fn stamp(py: Python<'_>, n: NodeId, epoch: Epoch) -> PyResult<Py<PyAny>> {
    Ok(Py::new(
        py,
        StampedNode {
            node: n,
            epoch: epoch.0,
        },
    )?
    .into_any())
}

/// Stamped node `s` of the engine, as a Python object.
pub(crate) fn from_engine(
    py: Python<'_>,
    s: qlm_block::compose::reconstruct::StampedNode,
) -> PyResult<Py<PyAny>> {
    stamp(py, s.node, s.epoch)
}

/// A node argument: a [`StampedNode`] (its id and epoch) or a bare int (no epoch).
pub(crate) fn node_arg(v: &Bound<'_, PyAny>) -> PyResult<(NodeId, Option<Epoch>)> {
    match v.cast::<StampedNode>() {
        Ok(s) => {
            let s = s.get();
            Ok((s.node, Some(Epoch(s.epoch))))
        }
        Err(_) => Ok((v.extract::<NodeId>()?, None)),
    }
}

/// A node argument as it was given (for a request's getter).
pub(crate) fn node_out(py: Python<'_>, n: NodeId, e: Option<Epoch>) -> PyResult<Py<PyAny>> {
    match e {
        Some(e) => stamp(py, n, e),
        None => Ok(n.into_pyobject(py)?.into_any().unbind()),
    }
}

/// Node argument `v` read in a graph copy of epoch `epoch` (`None`: not a session's copy).
pub(crate) fn in_epoch(v: &Bound<'_, PyAny>, epoch: Option<Epoch>) -> PyResult<NodeId> {
    use crate::compose_edit::{StaleNodeId, UnstampedId};
    let (n, e) = node_arg(v)?;
    match (epoch, e) {
        (_, None) if epoch.is_none_or(|c| c == Epoch(0)) => Ok(n),
        (Some(c), None) => Err(UnstampedId::new_err(format!(
            "node {n} is a bare id and this graph copy is of epoch {}: take the id from it (a StampedNode)",
            c.0
        ))),
        (Some(c), Some(e)) if c == e => Ok(n),
        (Some(c), Some(e)) => Err(StaleNodeId::new_err(format!(
            "node {n} of epoch {} is not of this graph copy's epoch {}: take the id again from it",
            e.0, c.0
        ))),
        (None, None) => Ok(n),
        (None, Some(_)) => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "node {n} is a StampedNode; this graph is not a composed session's copy (pass its .node)"
        ))),
    }
}
