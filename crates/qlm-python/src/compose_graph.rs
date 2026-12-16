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

pyo3::create_exception!(
    qlm,
    GraphEditRefused,
    PyValueError,
    "A graph edit refused (qlm_block::compose::edit_request::GraphEditError): nothing was changed. The subclasses name the reason; attributes node and token are set where the reason has them (else None)."
);
pyo3::create_exception!(
    qlm,
    NotATokenNode,
    GraphEditRefused,
    "The node is not a Token node."
);
pyo3::create_exception!(
    qlm,
    TokenInOpenSentence,
    GraphEditRefused,
    "The Token is in the open sentence: only a completed sentence's Tokens are edited."
);
pyo3::create_exception!(
    qlm,
    EndTokenEdit,
    GraphEditRefused,
    "END on either side of a Token edit (it would change the sentence structure)."
);
pyo3::create_exception!(
    qlm,
    SpelledWordEdit,
    GraphEditRefused,
    "The open vocabulary's stand-in for a spelled word, on either side of a Token edit."
);
pyo3::create_exception!(
    qlm,
    TokenOutsideVocabulary,
    GraphEditRefused,
    "A token outside the base vocabulary."
);
pyo3::create_exception!(
    qlm,
    TokenMentionsQuantity,
    GraphEditRefused,
    "The Token mentions a quantity: edit the mention's value instead."
);
pyo3::create_exception!(
    qlm,
    RegionOpenEdit,
    GraphEditRefused,
    "A Token edit while a region is open."
);
pyo3::create_exception!(
    qlm,
    TokenReferenced,
    GraphEditRefused,
    "A typed edge leaves or reaches the Token: something on the graph was written from its word."
);
pyo3::create_exception!(
    qlm,
    ContextRowsEdit,
    GraphEditRefused,
    "A stage keeps rows on Tokens computed from the positions' state (attribute stage names it): a Token edit cannot rebuild them yet."
);
pyo3::create_exception!(
    qlm,
    GraphEditEndedSession,
    pyo3::exceptions::PyRuntimeError,
    "Not a refusal: the edit was applied and logged, but the story's stores could not be rebuilt, so the session is ended (broken)."
);
pyo3::create_exception!(
    qlm,
    TokenHeldByOpenRead,
    GraphEditRefused,
    "An open read holds every Token (an active offer, or the read of the current word start); attributes goal and position_token name it. The same edit is accepted once no read is open."
);

/// A Token edit request: Token node `node` of a completed sentence takes word `token` (for
/// ComposedSession.apply_graph_edit).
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

/// The typed request a Python edit object stands for.
fn graph_edit_request(
    edit: &Bound<'_, PyAny>,
) -> PyResult<b::compose::edit_request::GraphEditRequest> {
    use b::compose::edit_request::GraphEditRequest as R;
    match edit.cast::<TokenSet>() {
        Ok(t) => {
            let t = t.get();
            Ok(R::TokenSet {
                node: t.node,
                token: t.token,
            })
        }
        Err(_) => Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "not a graph edit request: {}",
            edit.get_type().name()?
        ))),
    }
}

/// A graph edit's refusal as its typed exception, with its node and token.
fn graph_edit_err(py: Python<'_>, e: b::compose::edit_request::GraphEditError) -> PyErr {
    use b::compose::edit_request::GraphEditError as E;
    let text = e.to_string();
    let (err, node, token) = match e {
        E::NotAToken(n) => (NotATokenNode::new_err(text), Some(n), None),
        E::OpenSentence { node } => (TokenInOpenSentence::new_err(text), Some(node), None),
        E::End => (EndTokenEdit::new_err(text), None, None),
        E::SpelledWord { token } => (SpelledWordEdit::new_err(text), None, Some(token)),
        E::OutsideVocabulary { token } => {
            (TokenOutsideVocabulary::new_err(text), None, Some(token))
        }
        E::MentionsQuantity { node } => (TokenMentionsQuantity::new_err(text), Some(node), None),
        E::RegionOpen => (RegionOpenEdit::new_err(text), None, None),
        E::Referenced { node } => (TokenReferenced::new_err(text), Some(node), None),
        E::Held { node, by } => {
            let err = TokenHeldByOpenRead::new_err(text);
            let (goal, at) = match by {
                b::compose::graph_edit::OpenRead::Offer { goal } => (Some(goal), None),
                b::compose::graph_edit::OpenRead::Position { token } => (None, Some(token)),
            };
            let v = err.value(py);
            if let Err(x) = (v.setattr("goal", goal)).and_then(|_| v.setattr("position_token", at))
            {
                return x;
            }
            (err, Some(node), None)
        }
        E::MissingRows { node } | E::RowsRefused { node } => {
            (GraphEditRefused::new_err(text), Some(node), None)
        }
        E::Reindex(_) => return GraphEditEndedSession::new_err(text),
        E::ContextRows { stage } => {
            let err = ContextRowsEdit::new_err(text);
            if let Err(x) = err.value(py).setattr("stage", stage.as_str()) {
                return x;
            }
            (err, None, None)
        }
        E::NoTokenGraph | E::Unavailable | E::Session(_) => {
            (GraphEditRefused::new_err(text), None, None)
        }
    };
    let v = err.value(py);
    match v
        .setattr("node", node)
        .and_then(|_| v.setattr("token", token))
    {
        Ok(()) => err,
        Err(x) => x,
    }
}

/// ComposedSession.apply_graph_edit: the one generic graph-edit entry point.
pub(crate) fn apply_graph_edit<M: Deref<Target = b::Model> + Clone>(
    s: &mut b::compose::ComposedSession<M>,
    edit: &Bound<'_, PyAny>,
    py: Python<'_>,
) -> PyResult<()> {
    let request = graph_edit_request(edit)?;
    s.apply_graph_edit(request)
        .map_err(|e| graph_edit_err(py, e))
}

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
    m.add_class::<TokenSet>()?;
    let py = m.py();
    m.add("GraphEditRefused", py.get_type::<GraphEditRefused>())?;
    m.add("NotATokenNode", py.get_type::<NotATokenNode>())?;
    m.add("TokenInOpenSentence", py.get_type::<TokenInOpenSentence>())?;
    m.add("EndTokenEdit", py.get_type::<EndTokenEdit>())?;
    m.add("SpelledWordEdit", py.get_type::<SpelledWordEdit>())?;
    m.add(
        "TokenOutsideVocabulary",
        py.get_type::<TokenOutsideVocabulary>(),
    )?;
    m.add(
        "TokenMentionsQuantity",
        py.get_type::<TokenMentionsQuantity>(),
    )?;
    m.add("RegionOpenEdit", py.get_type::<RegionOpenEdit>())?;
    m.add("TokenReferenced", py.get_type::<TokenReferenced>())?;
    m.add("TokenHeldByOpenRead", py.get_type::<TokenHeldByOpenRead>())?;
    m.add("ContextRowsEdit", py.get_type::<ContextRowsEdit>())?;
    m.add(
        "GraphEditEndedSession",
        py.get_type::<GraphEditEndedSession>(),
    )?;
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
