//! A node id with the reconstruction epoch it was taken in (`qlm_block::compose::reconstruct::StampedNode`): the one
//! value type a composed session hands out for a node (its mentions, reads, graph copy and refusals), and what an
//! edit request names a node by. A bare int is read only while the session is at epoch 0; once a reconstruction was
//! adopted it is refused (`UnstampedId`), never read as whatever holds that number now.

use pyo3::prelude::*;
use qlm_block::compose::reconstruct::Epoch;
use qlm_wgraph::basics::NodeId;

/// A node id and the reconstruction epoch it was taken in. It reads as its id where an index is expected (a graph
/// copy's methods), and an edit request reads it in its epoch.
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
    fn __index__(&self) -> NodeId {
        self.node
    }
    fn __int__(&self) -> NodeId {
        self.node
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

/// Each of `ns` stamped with `epoch`.
pub(crate) fn stamp_all(py: Python<'_>, ns: &[NodeId], epoch: Epoch) -> PyResult<Vec<Py<PyAny>>> {
    ns.iter().map(|&n| stamp(py, n, epoch)).collect()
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
