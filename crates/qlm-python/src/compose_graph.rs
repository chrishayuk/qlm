//! A composed session's working graph from Python: a read-only copy of it, its mentions and its reads. The typed
//! interventions an acceptance harness makes between pushes are [`crate::compose_edit`]'s.

use crate::graph::PyGraph;
use crate::graph_state::to_py;
use crate::stamped::{stamp, stamp_all};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_block as b;
use std::ops::Deref;

/// The keys of the dicts `mentions()` and `reads()` return (exported to Python as the dict `GRAPH_VIEW_KEYS`).
mod keys {
    pub const NODE: &str = "node";
    pub const TOKEN: &str = "token";
    pub const VALUE: &str = "value";
    pub const IS: &str = "is";
    pub const IDENTITIES: &str = "identities";
    pub const STEP: &str = "step";
    pub const GOAL: &str = "goal";
    pub const OPERANDS: &str = "operands";
    pub const RESULTS: &str = "results";
    pub const COMMITTED: &str = "committed";
    pub const HELD: &str = "held";
    pub const SAID: &str = "said";
    pub const EXPRESSES: &str = "expresses";
    pub const AUTHOR: &str = "author";
    /// Every key, by its name (exported to Python as the dict `GRAPH_VIEW_KEYS`).
    pub const ALL: [(&str, &str); 14] = [
        ("node", NODE),
        ("token", TOKEN),
        ("value", VALUE),
        ("is", IS),
        ("identities", IDENTITIES),
        ("step", STEP),
        ("goal", GOAL),
        ("operands", OPERANDS),
        ("results", RESULTS),
        ("committed", COMMITTED),
        ("held", HELD),
        ("said", SAID),
        ("expresses", EXPRESSES),
        ("author", AUTHOR),
    ];
}

/// The module constant that names the view's keys, one definition shared with Rust.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let d = PyDict::new(m.py());
    for (name, v) in keys::ALL {
        d.set_item(name, v)?;
    }
    m.add("GRAPH_VIEW_KEYS", d)?;
    crate::compose_edit::register(m)
}

/// A copy of the session's working graph now, as a `qlm.Graph`: reading it never changes the session, and
/// writing to it does not reach the session (use the interventions for that).
pub(crate) fn snapshot<M: Deref<Target = b::Model> + Clone>(
    s: &b::ComposedSession<M>,
) -> PyResult<PyGraph> {
    let g = (s.document().try_graph())
        .map_err(|_| {
            PyValueError::new_err("the graph is being written (a push or a read in progress)")
        })?
        .clone();
    Ok(PyGraph {
        inner: g,
        p_uni: std::sync::Arc::new(Vec::new()),
        regions: Vec::new(),
        epoch: Some(s.epoch()),
    })
}

/// The session's mentions, in Token order: dicts of `node`, `token` (node ids), `value` (exact, or None), `is` (the
/// Result node the mention is when its identity is resolved, or None) and `identities` [(node, weight)] (every Result
/// the mention may be: several while its saying holds equal-valued alternatives).
pub(crate) fn mentions<'py, M: Deref<Target = b::Model> + Clone>(
    py: Python<'py>,
    s: &b::ComposedSession<M>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let e = s.epoch();
    (s.mentions().into_iter())
        .map(|m| {
            let d = PyDict::new(py);
            d.set_item(keys::NODE, stamp(py, m.node, e)?)?;
            d.set_item(keys::TOKEN, stamp(py, m.token, e)?)?;
            d.set_item(
                keys::VALUE,
                m.value.as_ref().map(|v| to_py(py, v)).transpose()?,
            )?;
            d.set_item(keys::IS, m.is.map(|n| stamp(py, n, e)).transpose()?)?;
            let shares = (m.identities).map_err(|x| PyValueError::new_err(x.to_string()))?;
            let identities = (shares.iter())
                .map(|&(n, w)| Ok((stamp(py, n, e)?, w)))
                .collect::<PyResult<Vec<_>>>()?;
            d.set_item(keys::IDENTITIES, identities)?;
            Ok(d)
        })
        .collect()
}

/// The account of every numeric read that kept a Goal (a read that kept none is not listed) (`qlm_block::compose::read_log`): dicts of `step`, `goal`,
/// `operands` (node ids), `results` [(node, p)] (every Result the read wrote: said, committed or orphaned),
/// `committed` and `held` (node ids) and `said` [{token, expresses, author}] (author: a mode's name, or None).
pub(crate) fn reads<'py, M: Deref<Target = b::Model> + Clone>(
    py: Python<'py>,
    s: &b::ComposedSession<M>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let e = s.epoch();
    (s.reads().into_iter())
        .map(|r| {
            let d = PyDict::new(py);
            d.set_item(keys::STEP, r.step)?;
            d.set_item(keys::GOAL, stamp(py, r.goal, e)?)?;
            d.set_item(keys::OPERANDS, stamp_all(py, &r.operands, e)?)?;
            let results = (r.results.iter())
                .map(|&(n, p)| Ok((stamp(py, n, e)?, p)))
                .collect::<PyResult<Vec<_>>>()?;
            d.set_item(keys::RESULTS, results)?;
            d.set_item(keys::COMMITTED, stamp_all(py, &r.committed, e)?)?;
            d.set_item(keys::HELD, stamp_all(py, &r.held, e)?)?;
            let said = (r.said.iter())
                .map(|x| {
                    let o = PyDict::new(py);
                    o.set_item(keys::TOKEN, stamp(py, x.token, e)?)?;
                    o.set_item(keys::EXPRESSES, stamp_all(py, &x.expresses, e)?)?;
                    o.set_item(keys::AUTHOR, x.author.map(|m| m.name()))?;
                    Ok(o)
                })
                .collect::<PyResult<Vec<_>>>()?;
            d.set_item(keys::SAID, said)?;
            Ok(d)
        })
        .collect()
}

/// The node ids of a session record's graph edits (`record()[GRAPH_EDITS_KEY]`), as [`crate::stamped::StampedNode`]s
/// of the session's epoch: every edit's record names the nodes of the graph now (a reconstruction re-applies them).
pub(crate) fn stamp_record(
    py: Python<'_>,
    record: &Bound<'_, PyAny>,
    epoch: qlm_block::compose::reconstruct::Epoch,
) -> PyResult<()> {
    use b::compose::graph_edit::{keys as k, RECORD_KEY};
    let Ok(edits) = record.get_item(RECORD_KEY) else {
        return Ok(());
    };
    for entry in edits.try_iter()? {
        let entry = entry?;
        let kind: String = entry.get_item(k::KIND)?.extract()?;
        let fields: &[&str] = match kind.as_str() {
            k::TOKEN_SET => &[k::NODE],
            k::MENTION_VALUE => &[k::MENTION],
            k::REPOINT => &[k::MENTION, k::FROM, k::TO],
            _ => &[],
        };
        for f in fields {
            if let Some(n) = entry.get_item(f)?.extract::<Option<usize>>()? {
                entry.set_item(f, stamp(py, n, epoch)?)?;
            }
        }
    }
    Ok(())
}
