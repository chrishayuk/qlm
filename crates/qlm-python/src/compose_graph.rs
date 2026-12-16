//! A composed session's working graph from Python: a read-only copy of it, its mentions, and the typed
//! interventions (`qlm_block::compose::graph_edit`, `qlm_block::compose::slot_edit`) an acceptance harness makes
//! between pushes. The edits go through the engine's own refusals and budgets, and each is named in the session's
//! record.

use crate::graph::PyGraph;
use crate::graph_state::{exact, to_py};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_block as b;
use std::ops::Deref;

pyo3::create_exception!(
    qlm,
    HeldByOpenRead,
    PyValueError,
    "A mention edit refused because a read depends on the mention as it stands (qlm_block::compose::graph_edit::HeldByOpenRead). Attributes: mention (node id), goal (the Goal of the active offer, or None), token (the Token whose word start was read, or None). The same edit is accepted once the read no longer holds it."
);

/// A mention edit's refusal: [`HeldByOpenRead`] (a ValueError) with its mention, goal and token, or a ValueError.
fn mention_edit_err(py: Python<'_>, e: b::compose::graph_edit::MentionEditError) -> PyErr {
    use b::compose::graph_edit::{MentionEditError as E, OpenRead};
    let h = match e {
        E::Held(h) => h,
        E::Refused(m) => return PyValueError::new_err(m),
    };
    let err = HeldByOpenRead::new_err(h.to_string());
    let (goal, token) = match h.by {
        OpenRead::Offer { goal } => (Some(goal), None),
        OpenRead::Position { token } => (None, Some(token)),
    };
    let v = err.value(py);
    let set = v
        .setattr("mention", h.mention)
        .and_then(|_| v.setattr("goal", goal))
        .and_then(|_| v.setattr("token", token));
    match set {
        Ok(()) => err,
        Err(x) => x,
    }
}

/// The keys of the dicts `mentions()` and `reads()` return (exported to Python as the dict `GRAPH_VIEW_KEYS`).
mod keys {
    pub const NODE: &str = "node";
    pub const TOKEN: &str = "token";
    pub const VALUE: &str = "value";
    pub const IS: &str = "is";
    pub const STEP: &str = "step";
    pub const GOAL: &str = "goal";
    pub const OPERANDS: &str = "operands";
    pub const RESULTS: &str = "results";
    pub const COMMITTED: &str = "committed";
    pub const SAID: &str = "said";
    pub const EXPRESSES: &str = "expresses";
    pub const AUTHOR: &str = "author";
    /// Every key, by its name (exported to Python as the dict `GRAPH_VIEW_KEYS`).
    pub const ALL: [(&str, &str); 12] = [
        ("node", NODE),
        ("token", TOKEN),
        ("value", VALUE),
        ("is", IS),
        ("step", STEP),
        ("goal", GOAL),
        ("operands", OPERANDS),
        ("results", RESULTS),
        ("committed", COMMITTED),
        ("said", SAID),
        ("expresses", EXPRESSES),
        ("author", AUTHOR),
    ];
}

/// The module constants that name the view's keys and the record's graph edits, one definition shared with Rust.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    use b::compose::graph_edit as e;
    m.add("GRAPH_EDITS_KEY", e::RECORD_KEY)?;
    m.add("GRAPH_EDIT_PROVENANCE", e::PROVENANCE)?;
    m.add("GRAPH_EDIT_MARK", e::NODE_MARK)?;
    m.add("GRAPH_EDIT_HELD_BY_OPEN_READ", e::HELD_BY_OPEN_READ)?;
    m.add("HeldByOpenRead", m.py().get_type::<HeldByOpenRead>())?;
    let dict = |pairs: &[(&str, &str)]| -> PyResult<Bound<'_, PyDict>> {
        let d = PyDict::new(m.py());
        for (name, v) in pairs {
            d.set_item(name, v)?;
        }
        Ok(d)
    };
    m.add("GRAPH_EDIT_KEYS", dict(&e::keys::ALL)?)?;
    m.add("GRAPH_VIEW_KEYS", dict(&keys::ALL)?)?;
    Ok(())
}

/// A copy of the session's working graph now, as a `qlm.Graph`: reading it never changes the session, and
/// writing to it does not reach the session (use the interventions for that).
pub(crate) fn snapshot<M: Deref<Target = b::Model> + Clone>(
    s: &b::ComposedSession<M>,
) -> PyResult<PyGraph> {
    let g = (s.document().shared().try_borrow())
        .map_err(|_| {
            PyValueError::new_err("the graph is being written (a push or a read in progress)")
        })?
        .clone();
    Ok(PyGraph {
        inner: g,
        p_uni: std::sync::Arc::new(Vec::new()),
        regions: Vec::new(),
    })
}

/// The session's mentions, in Token order: dicts of `node`, `token` (node ids), `value` (exact, or None) and
/// `is` (the Result node the mention is, or None).
pub(crate) fn mentions<'py, M: Deref<Target = b::Model> + Clone>(
    py: Python<'py>,
    s: &b::ComposedSession<M>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    (s.mentions().into_iter())
        .map(|m| {
            let d = PyDict::new(py);
            d.set_item(keys::NODE, m.node)?;
            d.set_item(keys::TOKEN, m.token)?;
            d.set_item(
                keys::VALUE,
                m.value.as_ref().map(|v| to_py(py, v)).transpose()?,
            )?;
            d.set_item(keys::IS, m.is)?;
            Ok(d)
        })
        .collect()
}

/// Sets a mention's value (an int or a Fraction) as a graph edit (an intervention).
pub(crate) fn set_mention_value<M: Deref<Target = b::Model> + Clone>(
    s: &mut b::ComposedSession<M>,
    mention: usize,
    value: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let v = exact(value)?;
    (s.set_mention_value(mention, v)).map_err(|e| mention_edit_err(value.py(), e))
}

/// Identifies a mention with an earlier committed Result as a graph edit (an intervention).
pub(crate) fn repoint_mention<M: Deref<Target = b::Model> + Clone>(
    s: &mut b::ComposedSession<M>,
    mention: usize,
    to: usize,
    py: Python<'_>,
) -> PyResult<()> {
    (s.repoint_mention(mention, to)).map_err(|e| mention_edit_err(py, e))
}

/// The account of every numeric read that kept a Goal (a read that kept none is not listed) (`qlm_block::compose::read_log`): dicts of `step`, `goal`,
/// `operands` (node ids), `results` [(node, p)] (every Result the read wrote: said, committed or orphaned),
/// `committed` (node ids) and `said` [{token, expresses, author}] (author: a mode's name, or None).
pub(crate) fn reads<'py, M: Deref<Target = b::Model> + Clone>(
    py: Python<'py>,
    s: &b::ComposedSession<M>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    (s.reads().into_iter())
        .map(|r| {
            let d = PyDict::new(py);
            d.set_item(keys::STEP, r.step)?;
            d.set_item(keys::GOAL, r.goal)?;
            d.set_item(keys::OPERANDS, r.operands)?;
            d.set_item(keys::RESULTS, r.results)?;
            d.set_item(keys::COMMITTED, r.committed)?;
            let said = (r.said.iter())
                .map(|x| {
                    let o = PyDict::new(py);
                    o.set_item(keys::TOKEN, x.token)?;
                    o.set_item(keys::EXPRESSES, &x.expresses)?;
                    o.set_item(keys::AUTHOR, x.author.map(|m| m.name()))?;
                    Ok(o)
                })
                .collect::<PyResult<Vec<_>>>()?;
            d.set_item(keys::SAID, said)?;
            Ok(d)
        })
        .collect()
}
