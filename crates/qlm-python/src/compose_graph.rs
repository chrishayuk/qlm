//! A composed session's working graph from Python: a read-only copy of it, its mentions, and the typed
//! interventions (`qlm_block::compose::intervention`) an acceptance harness makes between pushes. The edits go
//! through the engine's own refusals and budgets, and each is named in the session's record.

use crate::graph::PyGraph;
use crate::graph_state::{exact, to_py};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_block as b;
use std::ops::Deref;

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
            d.set_item("node", m.node)?;
            d.set_item("token", m.token)?;
            d.set_item("value", m.value.as_ref().map(|v| to_py(py, v)).transpose()?)?;
            d.set_item("is", m.is)?;
            Ok(d)
        })
        .collect()
}

/// Sets a mention's value (an int or a Fraction) as an intervention.
pub(crate) fn set_mention_value<M: Deref<Target = b::Model> + Clone>(
    s: &mut b::ComposedSession<M>,
    mention: usize,
    value: &Bound<'_, PyAny>,
) -> PyResult<()> {
    s.set_mention_value(mention, exact(value)?)
        .map_err(PyValueError::new_err)
}

/// Identifies a mention with a committed Result as an intervention.
pub(crate) fn repoint_mention<M: Deref<Target = b::Model> + Clone>(
    s: &mut b::ComposedSession<M>,
    mention: usize,
    to: usize,
) -> PyResult<()> {
    s.repoint_mention(mention, to)
        .map_err(PyValueError::new_err)
}

/// The account of every numeric read that wrote a Goal (`qlm_block::compose::read_log`): dicts of `step`, `goal`,
/// `operands` (node ids), `results` [(node, p)] (every Result the read wrote: said, committed or orphaned),
/// `committed` (node ids) and `said` [{token, expresses, author}] (author: a mode's name, or None).
pub(crate) fn reads<'py, M: Deref<Target = b::Model> + Clone>(
    py: Python<'py>,
    s: &b::ComposedSession<M>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    (s.reads().into_iter())
        .map(|r| {
            let d = PyDict::new(py);
            d.set_item("step", r.step)?;
            d.set_item("goal", r.goal)?;
            d.set_item("operands", r.operands)?;
            d.set_item("results", r.results)?;
            d.set_item("committed", r.committed)?;
            let said = (r.said.iter())
                .map(|x| {
                    let o = PyDict::new(py);
                    o.set_item("token", x.token)?;
                    o.set_item("expresses", &x.expresses)?;
                    o.set_item("author", x.author.map(|m| m.name()))?;
                    Ok(o)
                })
                .collect::<PyResult<Vec<_>>>()?;
            d.set_item("said", said)?;
            Ok(d)
        })
        .collect()
}
