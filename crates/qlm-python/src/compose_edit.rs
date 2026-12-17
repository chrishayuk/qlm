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
    ReconstructionRefused,
    GraphEditRefused,
    "A Token edit's reconstruction refused (qlm_block::compose::reconstruct::ReconstructError): nothing was changed. Attribute kind is one of RECONSTRUCTION_REFUSAL_KINDS; key names the logical key where the refusal has one (else None)."
);
pyo3::create_exception!(
    qlm,
    ReconstructionConflict,
    ReconstructionRefused,
    "An earlier intervention's target is gone or no longer holds what it held after the edit (kind target_gone or target_changed): the edit would contradict it."
);
pyo3::create_exception!(
    qlm,
    AmbiguousIdentity,
    ReconstructionRefused,
    "An entity cannot be told apart after the edit (the nodes derived from its source differ in number or kind): it is not paired by position."
);
pyo3::create_exception!(
    qlm,
    StaleNodeId,
    GraphEditRefused,
    "A node id stamped with an earlier reconstruction epoch (the request's epoch) whose node was derived (rebuilt, not carried). Attribute node is the id. Nothing was changed; take the id again (an id taken now needs no epoch, or the current record()['epoch']). An authoritative node's id of an earlier epoch resolves to the same node and is not refused."
);
pyo3::create_exception!(
    qlm,
    UnknownEpoch,
    GraphEditRefused,
    "A request stamped with a reconstruction epoch the session has not reached (record()['epoch'] is the current one)."
);
pyo3::create_exception!(
    qlm,
    PolicyNotForkable,
    ReconstructionRefused,
    "The session's read policy cannot give its initial state, so its log cannot be run again. A Python factory policy (read_policy, or the checkpoint's registered one) can: its initial state is the factory, called again for every read."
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
    let token_edit = matches!(request.request, R::TokenSet { .. });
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
        e @ E::StaleNodeId { .. } => token_edit_err(py, e),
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
        E::Reconstruct(r) => return reconstruction_err(py, r, text),
        E::StaleNodeId { node } => (StaleNodeId::new_err(text), Some(node), None),
        E::UnknownEpoch { .. } => (UnknownEpoch::new_err(text), None, None),
        E::Unkeyed { node } => (GraphEditRefused::new_err(text), Some(node), None),
        E::NoTokenGraph | E::Route(_) | E::Mention(_) | E::Slot(_) => {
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

/// A reconstruction's refusal as its typed exception, with kind and key.
fn reconstruction_err(
    py: Python<'_>,
    e: b::compose::reconstruct::ReconstructError,
    text: String,
) -> PyErr {
    use b::compose::reconstruct::ReconstructError as R;
    let key = match &e {
        R::TargetGone { key, .. }
        | R::TargetChanged { key, .. }
        | R::AmbiguousIdentity { key }
        | R::AuthoritativeStateDiffers { key, .. } => Some(key.clone()),
        _ => None,
    };
    let err = match &e {
        R::TargetGone { .. } | R::TargetChanged { .. } => ReconstructionConflict::new_err(text),
        R::AmbiguousIdentity { .. } => AmbiguousIdentity::new_err(text),
        R::PolicyNotForkable => PolicyNotForkable::new_err(text),
        _ => ReconstructionRefused::new_err(text),
    };
    let v = err.value(py);
    let set = (v.setattr("kind", e.kind()))
        .and_then(|_| v.setattr("key", key))
        .and_then(|_| v.setattr("node", py.None()))
        .and_then(|_| v.setattr("token", py.None()));
    match set {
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
    m.add("TokenHeldByOpenRead", py.get_type::<TokenHeldByOpenRead>())?;
    m.add(
        "ReconstructionRefused",
        py.get_type::<ReconstructionRefused>(),
    )?;
    m.add(
        "ReconstructionConflict",
        py.get_type::<ReconstructionConflict>(),
    )?;
    m.add("AmbiguousIdentity", py.get_type::<AmbiguousIdentity>())?;
    m.add("PolicyNotForkable", py.get_type::<PolicyNotForkable>())?;
    m.add("StaleNodeId", py.get_type::<StaleNodeId>())?;
    m.add("UnknownEpoch", py.get_type::<UnknownEpoch>())?;
    m.add(
        "RECONSTRUCTION_REFUSAL_KINDS",
        b::compose::reconstruct::refusal_kind::ALL.to_vec(),
    )?;
    let keys = PyDict::new(py);
    for (name, v) in e::keys::ALL {
        keys.set_item(name, v)?;
    }
    m.add("GRAPH_EDIT_KEYS", keys)?;
    Ok(())
}
