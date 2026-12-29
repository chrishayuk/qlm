//! `Graph`: what Python reads of a composed session's working graph (`qlm_block::state`). Conversions are in
//! [`crate::graph_state`].

use crate::graph_state::{exact, kind, kind_name, mode_name, model_ref_text, to_py, PyNodeRef};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_block::state as g;
use qlm_block::state::{NodeId, TypeId};

impl PyGraph {
    /// Node `n` as this graph hands it out: stamped with a session copy's epoch, else bare.
    fn id(&self, py: Python<'_>, n: NodeId) -> PyResult<Py<PyAny>> {
        crate::stamped::node_out(py, n, self.epoch)
    }

    /// The id of a type name if it was ever used (an unknown name holds nothing).
    fn known(&self, name: &str) -> Option<TypeId> {
        self.inner.types.get(name)
    }

    fn ids(&self, py: Python<'_>, ns: &[NodeId]) -> PyResult<Vec<Py<PyAny>>> {
        ns.iter().map(|&n| self.id(py, n)).collect()
    }

    /// A node argument read in this graph: a session copy reads a `StampedNode` of its own epoch as its node, and
    /// refuses one of another epoch (`StaleNodeId`: take the id again from this copy) and a bare int once its
    /// epoch is past 0 (`UnstampedId`); any other graph reads bare ints only.
    fn node(&self, v: &Bound<'_, PyAny>) -> PyResult<NodeId> {
        crate::stamped::in_epoch(v, self.epoch)
    }
}

/// A read-only copy of a composed session's working graph: its Tokens and the typed state around them. A session
/// makes it; the model's state is written in Rust alone.
#[pyclass(name = "Graph", module = "qlm", frozen, unsendable)]
pub(crate) struct PyGraph {
    pub(crate) inner: g::Graph,
    /// The reconstruction epoch its node ids are of. Its methods return node ids as `StampedNode`s of that epoch
    /// (`crate::stamped`).
    pub(crate) epoch: Option<qlm_block::compose::reconstruct::Epoch>,
}

#[pymethods]
impl PyGraph {
    /// The current (latest) token node's id, or None before the first token.
    fn current(&self) -> Option<usize> {
        self.inner.current()
    }

    /// The token (word) of node n.
    fn token(&self, n: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
        let n = self.node(n)?;
        Ok(self.inner.token(n))
    }

    /// Node `n`'s vector of dense type `t`, or None.
    fn dense(&self, n: &Bound<'_, PyAny>, t: &str) -> PyResult<Option<Vec<f64>>> {
        let n = self.node(n)?;
        let t = self.known(t);
        Ok(t.and_then(|t| self.inner.dense(n, t)).map(<[f64]>::to_vec))
    }

    /// The kind of node `n` (None outside the graph).
    fn kind(&self, n: &Bound<'_, PyAny>) -> PyResult<Option<&'static str>> {
        let n = self.node(n)?;
        Ok(self.inner.kind(n).map(kind_name))
    }

    /// The nodes of a kind, in id order.
    fn nodes_of(&self, py: Python<'_>, kind: &str) -> PyResult<Vec<Py<PyAny>>> {
        self.ids(py, &self.inner.nodes_of(self::kind(kind)?))
    }

    /// What produced node `n`: {"mode", "op", "by" (64-hex id or None)}, or None.
    fn provenance<'py>(
        &self,
        py: Python<'py>,
        n: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let n = self.node(n)?;
        let Some(p) = self.inner.provenance(n) else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("mode", mode_name(p.mode))?;
        d.set_item("op", &p.op)?;
        d.set_item("by", p.by.map(model_ref_text))?;
        Ok(Some(d))
    }

    fn model_ref(&self, n: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
        let n = self.node(n)?;
        Ok(self.inner.model_ref(n).map(model_ref_text))
    }

    /// The word that lexical form `n` is, as written (None: not a form, or one that is no text).
    fn surface(&self, n: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
        let n = self.node(n)?;
        Ok(self.inner.surface(n).map(str::to_string))
    }

    /// Attribute `t` of node `n` (None if unset).
    fn attr(&self, py: Python<'_>, n: &Bound<'_, PyAny>, t: &str) -> PyResult<Option<Py<PyAny>>> {
        let n = self.node(n)?;
        match self.known(t).and_then(|t| self.inner.attr(n, t)) {
            Some(v) => Ok(Some(to_py(py, v)?)),
            None => Ok(None),
        }
    }

    /// The nodes whose attribute `t` equals `v`, in id order (exact addressing's index).
    fn with_attr(&self, py: Python<'_>, t: &str, v: &Bound<'_, PyAny>) -> PyResult<Vec<Py<PyAny>>> {
        let v = exact(v)?;
        let ns = (self.known(t))
            .map(|t| self.inner.with_attr(t, &v))
            .unwrap_or_default();
        self.ids(py, &ns)
    }

    /// The `rel` edges out of `n`: [(target, weight)], in insertion order.
    fn edges(
        &self,
        py: Python<'_>,
        n: &Bound<'_, PyAny>,
        rel: &str,
    ) -> PyResult<Vec<(Py<PyAny>, f64)>> {
        let n = self.node(n)?;
        let es: Vec<(NodeId, f64)> = (self.known(rel))
            .map(|r| {
                (self.inner.edges(n, r).iter())
                    .map(|e| (e.dst, e.weight))
                    .collect()
            })
            .unwrap_or_default();
        (es.into_iter())
            .map(|(d, w)| Ok((self.id(py, d)?, w)))
            .collect()
    }

    /// The sources of `rel` edges into `n`, in insertion order.
    fn incoming(
        &self,
        py: Python<'_>,
        n: &Bound<'_, PyAny>,
        rel: &str,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let n = self.node(n)?;
        let ns = (self.known(rel))
            .map(|r| self.inner.incoming(n, r))
            .unwrap_or_default();
        self.ids(py, &ns)
    }

    /// Node `n` as the computation crates see it (`NodeRef`), or None outside the graph.
    fn node_ref(&self, n: &Bound<'_, PyAny>) -> PyResult<Option<PyNodeRef>> {
        let n = self.node(n)?;
        let inner = qlm_alu::NodeId::from_index(n);
        Ok((self.inner.resolve(inner)).map(|_| PyNodeRef { inner }))
    }

    /// The node a `NodeRef` denotes, if it is in this graph.
    fn resolve(&self, py: Python<'_>, r: &PyNodeRef) -> PyResult<Option<Py<PyAny>>> {
        (self.inner.resolve(r.inner))
            .map(|n| self.id(py, n))
            .transpose()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGraph>()?;
    Ok(())
}
