//! The typed graph-edit requests a Python caller hands `ComposedSession.apply_graph_edit`, one frozen class per
//! `qlm_block::compose::edit_request::GraphEditRequest` variant (exported by `qlm.observe`).

use crate::graph_state::{exact, to_py};
use pyo3::prelude::*;
use qlm_alu::Value;
use qlm_block::compose::edit_request::GraphEditRequest as R;

/// A Token edit request: Token node `node` of a completed sentence takes word `token`.
#[pyclass(module = "qlm", frozen, eq, skip_from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TokenSet {
    #[pyo3(get)]
    node: usize,
    #[pyo3(get)]
    token: u32,
}

#[pymethods]
impl TokenSet {
    #[new]
    fn new(node: usize, token: u32) -> Self {
        TokenSet { node, token }
    }
    fn __repr__(&self) -> String {
        format!("TokenSet(node={}, token={})", self.node, self.token)
    }
}

/// A mention value request: mention node `mention` takes `value` (an int or a Fraction). Refused for a node that is
/// not a mention, a value that is not a number and a mention identified with a Result.
#[pyclass(module = "qlm", frozen, eq, skip_from_py_object)]
#[derive(Clone, PartialEq, Eq)]
pub struct MentionValue {
    #[pyo3(get)]
    mention: usize,
    value: Value,
}

#[pymethods]
impl MentionValue {
    #[new]
    fn new(mention: usize, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(MentionValue {
            mention,
            value: exact(value)?,
        })
    }
    #[getter]
    fn value(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        to_py(py, &self.value)
    }
    fn __repr__(&self) -> String {
        format!(
            "MentionValue(mention={}, value={})",
            self.mention, self.value
        )
    }
}

/// A re-point request: mention node `mention` is identified with the earlier committed Result `to`. Refused for a node
/// that is not a mention, and for a target that is not a committed Result, was written after the mention, is derived
/// from it, or would pass the edge budget.
#[pyclass(module = "qlm", frozen, eq, skip_from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct MentionRepoint {
    #[pyo3(get)]
    mention: usize,
    #[pyo3(get)]
    to: usize,
}

#[pymethods]
impl MentionRepoint {
    #[new]
    fn new(mention: usize, to: usize) -> Self {
        MentionRepoint { mention, to }
    }
    fn __repr__(&self) -> String {
        format!("MentionRepoint(mention={}, to={})", self.mention, self.to)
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

/// The typed request a Python edit object stands for; a TypeError for any other object.
pub(crate) fn graph_edit_request(edit: &Bound<'_, PyAny>) -> PyResult<R> {
    if let Ok(t) = edit.cast::<TokenSet>() {
        let t = t.get();
        return Ok(R::TokenSet {
            node: t.node,
            token: t.token,
        });
    }
    if let Ok(t) = edit.cast::<MentionValue>() {
        let t = t.get();
        return Ok(R::MentionValue {
            mention: t.mention,
            value: t.value.clone(),
        });
    }
    if let Ok(t) = edit.cast::<MentionRepoint>() {
        let t = t.get();
        return Ok(R::MentionRepoint {
            mention: t.mention,
            to: t.to,
        });
    }
    if let Ok(t) = edit.cast::<SlotSet>() {
        let t = t.get();
        return Ok(R::SlotSet {
            key: t.key,
            class: t.slot_class,
            value: t.value,
        });
    }
    if let Ok(t) = edit.cast::<SlotMove>() {
        let t = t.get();
        return Ok(R::SlotMove {
            key: t.key,
            class: t.slot_class,
            to_key: t.to_key,
        });
    }
    if let Ok(t) = edit.cast::<SlotClear>() {
        let t = t.get();
        return Ok(R::SlotClear {
            key: t.key,
            class: t.slot_class,
        });
    }
    Err(pyo3::exceptions::PyTypeError::new_err(format!(
        "not a graph edit request: {}",
        edit.get_type().name()?
    )))
}

/// The request classes, on the module.
pub(crate) fn register_requests(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TokenSet>()?;
    m.add_class::<MentionValue>()?;
    m.add_class::<MentionRepoint>()?;
    m.add_class::<SlotSet>()?;
    m.add_class::<SlotMove>()?;
    m.add_class::<SlotClear>()?;
    Ok(())
}
