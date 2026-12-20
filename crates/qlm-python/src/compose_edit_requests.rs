//! The typed graph-edit requests a Python caller hands `ComposedSession.apply_graph_edit`, one frozen class per
//! `qlm_block::compose::edit_request::GraphEditRequest` variant (exported by `qlm.observe`).

use crate::graph_state::{exact, to_py};
use crate::stamped::{node_arg, node_out};
use pyo3::prelude::*;
use qlm_alu::Value;
use qlm_block::compose::edit_request::{EditAt, GraphEditRequest as R, Stamps};
use qlm_block::compose::reconstruct::Epoch;

/// A Token edit request: Token node `node` (a StampedNode; a bare int only at epoch 0) of a completed sentence takes
/// word `token`.
#[pyclass(module = "qlm", frozen, eq, skip_from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TokenSet {
    node: (usize, Option<Epoch>),
    #[pyo3(get)]
    token: u32,
}

#[pymethods]
impl TokenSet {
    #[new]
    fn new(node: &Bound<'_, PyAny>, token: u32) -> PyResult<Self> {
        Ok(TokenSet {
            node: node_arg(node)?,
            token,
        })
    }
    #[getter]
    fn node(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        node_out(py, self.node.0, self.node.1)
    }
    fn __repr__(&self) -> String {
        format!("TokenSet(node={}, token={})", show(self.node), self.token)
    }
}

/// A node argument as written in a repr.
fn show((n, e): (usize, Option<Epoch>)) -> String {
    match e {
        Some(e) => format!("StampedNode(node={n}, epoch={})", e.0),
        None => n.to_string(),
    }
}

/// A mention value request: mention node `mention` takes `value` (an int or a Fraction). Refused for a node that is
/// not a mention, a value that is not a number and a mention identified with a Result.
#[pyclass(module = "qlm", frozen, eq, skip_from_py_object)]
#[derive(Clone, PartialEq, Eq)]
pub struct MentionValue {
    mention: (usize, Option<Epoch>),
    value: Value,
}

#[pymethods]
impl MentionValue {
    #[new]
    fn new(mention: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(MentionValue {
            mention: node_arg(mention)?,
            value: exact(value)?,
        })
    }
    #[getter]
    fn mention(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        node_out(py, self.mention.0, self.mention.1)
    }
    #[getter]
    fn value(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        to_py(py, &self.value)
    }
    fn __repr__(&self) -> String {
        format!(
            "MentionValue(mention={}, value={})",
            show(self.mention),
            self.value
        )
    }
}

/// A re-point request: mention node `mention` is identified with the earlier committed Result `to`. Refused for a node
/// that is not a mention, and for a target that is not a committed Result, was written after the mention, is derived
/// from it, or would pass the edge budget.
#[pyclass(module = "qlm", frozen, eq, skip_from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct MentionRepoint {
    mention: (usize, Option<Epoch>),
    to: (usize, Option<Epoch>),
}

#[pymethods]
impl MentionRepoint {
    #[new]
    fn new(mention: &Bound<'_, PyAny>, to: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(MentionRepoint {
            mention: node_arg(mention)?,
            to: node_arg(to)?,
        })
    }
    #[getter]
    fn mention(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        node_out(py, self.mention.0, self.mention.1)
    }
    #[getter]
    fn to(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        node_out(py, self.to.0, self.to.1)
    }
    fn __repr__(&self) -> String {
        format!(
            "MentionRepoint(mention={}, to={})",
            show(self.mention),
            show(self.to)
        )
    }
}

/// A control edit request: the edge `from --control.unused--> to` between two Token nodes (StampedNodes; bare ints only
/// at epoch 0), a relation no read addresses. The control arm of a graph-dependence comparison: predictions afterwards
/// are expected bit-identical, valid while no budget binds. Refused (NotATokenNode, RegionOpenEdit, or GraphEditRefused for
/// a self-loop, a duplicate or past a budget) with nothing changed.
#[pyclass(module = "qlm", frozen, eq, skip_from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ControlEdge {
    from: (usize, Option<Epoch>),
    to: (usize, Option<Epoch>),
}

#[pymethods]
impl ControlEdge {
    #[new]
    #[pyo3(signature = (from_, to))]
    fn new(from_: &Bound<'_, PyAny>, to: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(ControlEdge {
            from: node_arg(from_)?,
            to: node_arg(to)?,
        })
    }
    #[getter]
    fn from_(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        node_out(py, self.from.0, self.from.1)
    }
    #[getter]
    fn to(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        node_out(py, self.to.0, self.to.1)
    }
    fn __repr__(&self) -> String {
        format!(
            "ControlEdge(from_={}, to={})",
            show(self.from),
            show(self.to)
        )
    }
}

/// A slot set request: slot `slot_class` of entity `key` (a token id) takes the word `value`, at the memory's clock.
/// Refused without a slot read, for a word outside the vocabulary, a class outside the memory's, a word of another
/// class, an entity as its own value, and past the graph's budgets.
#[pyclass(module = "qlm", frozen, eq, skip_from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SlotSet {
    #[pyo3(get)]
    key: u32,
    #[pyo3(get)]
    slot_class: u32,
    #[pyo3(get)]
    value: u32,
}

#[pymethods]
impl SlotSet {
    #[new]
    fn new(key: u32, slot_class: u32, value: u32) -> Self {
        SlotSet {
            key,
            slot_class,
            value,
        }
    }
    fn __repr__(&self) -> String {
        format!(
            "SlotSet(key={}, slot_class={}, value={})",
            self.key, self.slot_class, self.value
        )
    }
}

/// A slot move request: the value in slot `slot_class` of entity `key` moves to the same slot of `to_key` (replacing
/// what it held), keeping its write time. Refused without a slot read, for a word outside the vocabulary, the same
/// entity, a move onto the value itself and an empty slot.
#[pyclass(module = "qlm", frozen, eq, skip_from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SlotMove {
    #[pyo3(get)]
    key: u32,
    #[pyo3(get)]
    slot_class: u32,
    #[pyo3(get)]
    to_key: u32,
}

#[pymethods]
impl SlotMove {
    #[new]
    fn new(key: u32, slot_class: u32, to_key: u32) -> Self {
        SlotMove {
            key,
            slot_class,
            to_key,
        }
    }
    fn __repr__(&self) -> String {
        format!(
            "SlotMove(key={}, slot_class={}, to_key={})",
            self.key, self.slot_class, self.to_key
        )
    }
}

/// A slot clear request: slot `slot_class` of entity `key` is emptied. Refused without a slot read, for a word
/// outside the vocabulary and an empty slot.
#[pyclass(module = "qlm", frozen, eq, skip_from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SlotClear {
    #[pyo3(get)]
    key: u32,
    #[pyo3(get)]
    slot_class: u32,
}

#[pymethods]
impl SlotClear {
    #[new]
    fn new(key: u32, slot_class: u32) -> Self {
        SlotClear { key, slot_class }
    }
    fn __repr__(&self) -> String {
        format!(
            "SlotClear(key={}, slot_class={})",
            self.key, self.slot_class
        )
    }
}

/// The typed request a Python edit object stands for, with the epoch its node ids were taken in; a TypeError for any
/// other object.
pub(crate) fn graph_edit_request(edit: &Bound<'_, PyAny>) -> PyResult<EditAt> {
    let at = |request: R, node: Option<Epoch>, to: Option<Epoch>| EditAt {
        request,
        stamps: Stamps { node, to },
    };
    if let Ok(t) = edit.cast::<TokenSet>() {
        let t = t.get();
        let r = R::TokenSet {
            node: t.node.0,
            token: t.token,
        };
        return Ok(at(r, t.node.1, None));
    }
    if let Ok(t) = edit.cast::<MentionValue>() {
        let t = t.get();
        let r = R::MentionValue {
            mention: t.mention.0,
            value: t.value.clone(),
        };
        return Ok(at(r, t.mention.1, None));
    }
    if let Ok(t) = edit.cast::<MentionRepoint>() {
        let t = t.get();
        let r = R::MentionRepoint {
            mention: t.mention.0,
            to: t.to.0,
        };
        return Ok(at(r, t.mention.1, t.to.1));
    }
    if let Ok(t) = edit.cast::<ControlEdge>() {
        let t = t.get();
        let r = R::ControlEdge {
            from: t.from.0,
            to: t.to.0,
        };
        return Ok(at(r, t.from.1, t.to.1));
    }
    if let Ok(t) = edit.cast::<SlotSet>() {
        let t = t.get();
        return Ok(R::SlotSet {
            key: t.key,
            class: t.slot_class,
            value: t.value,
        }
        .into());
    }
    if let Ok(t) = edit.cast::<SlotMove>() {
        let t = t.get();
        return Ok(R::SlotMove {
            key: t.key,
            class: t.slot_class,
            to_key: t.to_key,
        }
        .into());
    }
    if let Ok(t) = edit.cast::<SlotClear>() {
        let t = t.get();
        return Ok(R::SlotClear {
            key: t.key,
            class: t.slot_class,
        }
        .into());
    }
    Err(pyo3::exceptions::PyTypeError::new_err(format!(
        "not a graph edit request: {}",
        edit.get_type().name()?
    )))
}

/// The request classes, on the module.
pub(crate) fn register_requests(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<crate::stamped::StampedNode>()?;
    m.add_class::<TokenSet>()?;
    m.add_class::<MentionValue>()?;
    m.add_class::<MentionRepoint>()?;
    m.add_class::<SlotSet>()?;
    m.add_class::<SlotMove>()?;
    m.add_class::<SlotClear>()?;
    m.add_class::<ControlEdge>()?;
    Ok(())
}
