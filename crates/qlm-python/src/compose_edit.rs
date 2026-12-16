//! A composed session's graph edits from Python: the one entry point `ComposedSession.apply_graph_edit`
//! (`qlm_block::compose::edit_request`) taking a typed request ([`crate::compose_edit_requests`]), and the exceptions
//! its refusals raise. The edits go through the engine's own refusals and budgets, and each is named in the session's
//! record.
//!
//! Each edit family raises what it raised before the edits moved onto the one entry point: a Token edit a
//! [`GraphEditRefused`] subclass; a mention edit [`HeldByOpenRead`] while a read holds the mention, else a
//! ValueError; a slot edit a ValueError. The route's own refusals (after a failed push, during a push or a read) are
//! raised as the family's (GraphEditRefused for a Token edit, a ValueError for the others).

use crate::compose_edit_requests::{graph_edit_request, register_requests};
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

/// ComposedSession.apply_graph_edit: the one graph-edit entry point.
pub(crate) fn apply_graph_edit<M: Deref<Target = b::Model> + Clone>(
    s: &mut b::compose::ComposedSession<M>,
    edit: &Bound<'_, PyAny>,
    py: Python<'_>,
) -> PyResult<()> {
    use b::compose::edit_request::GraphEditRequest as R;
    let request = graph_edit_request(edit)?;
    let token_edit = matches!(request, R::TokenSet { .. });
    s.apply_graph_edit(request)
        .map_err(|e| graph_edit_err(py, e, token_edit))
}

/// A graph edit's refusal as the exception its family raises (the module docs).
fn graph_edit_err(
    py: Python<'_>,
    e: b::compose::edit_request::GraphEditError,
    token_edit: bool,
) -> PyErr {
    use b::compose::edit_request::GraphEditError as E;
    match e {
        E::Mention(m) => mention_edit_err(py, m),
        E::Slot(s) => PyValueError::new_err(s.to_string()),
        E::Route(r) if !token_edit => PyValueError::new_err(r.to_string()),
        e => token_edit_err(py, e),
    }
}

/// A Token edit's refusal as its typed exception (a [`GraphEditRefused`] subclass, the route's own refusals
/// [`GraphEditRefused`] itself), with its node and token.
fn token_edit_err(py: Python<'_>, e: b::compose::edit_request::GraphEditError) -> PyErr {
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
        E::NoTokenGraph | E::Unavailable | E::Route(_) | E::Mention(_) | E::Slot(_) => {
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

/// The module constants that name the record's graph edits (one definition shared with Rust), the request types and
/// the refusals' exceptions.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    use b::compose::graph_edit as e;
    m.add("GRAPH_EDITS_KEY", e::RECORD_KEY)?;
    m.add("GRAPH_EDIT_PROVENANCE", e::PROVENANCE)?;
    m.add("GRAPH_EDIT_MARK", e::NODE_MARK)?;
    m.add("GRAPH_EDIT_HELD_BY_OPEN_READ", e::HELD_BY_OPEN_READ)?;
    register_requests(m)?;
    let py = m.py();
    m.add("HeldByOpenRead", py.get_type::<HeldByOpenRead>())?;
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
    let keys = PyDict::new(py);
    for (name, v) in e::keys::ALL {
        keys.set_item(name, v)?;
    }
    m.add("GRAPH_EDIT_KEYS", keys)?;
    Ok(())
}
