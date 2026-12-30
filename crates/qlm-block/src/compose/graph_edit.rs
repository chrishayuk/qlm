//! Graph edits: typed edits of a composed session's working graph between pushes, made by a caller (an experiment
//! or an acceptance test, as requests of the one entry point [`super::ComposedSession::apply_graph_edit`]), never by
//! the model. They let a causal test hold the text constant and change the graph state the reads compute from.
//!
//! Each edit goes through the graph's own API, so its refusals and budgets apply. It is checked whole before anything
//! is written, so a refused edit changes nothing. Each accepted edit is logged: the session's record names it under
//! [`RECORD_KEY`] with provenance [`PROVENANCE`], and every node it edited carries the attribute [`NODE_MARK`] (the
//! index of its latest edit in that list), so a copy of the graph shows what was edited.
//! Edits take effect at the next read: every edit that changes the graph drops the distributions the session has
//! already computed at the current position, so a read after the edit is computed from the edited graph.

use crate::state::NodeId;
use crate::state::Mode;
use serde_json::{json, Value as Json};

/// The provenance a graph edit is recorded with.
pub const PROVENANCE: &str = Mode::Intervention.name();
/// The record's key for the edits made (absent when there were none, so an unedited run's record is unchanged).
pub const RECORD_KEY: &str = "interventions";
/// The attribute marking an edited node on the graph: the index of its latest edit in [`RECORD_KEY`]'s list (the
/// provenance lives in the graph, not only in the record).
pub const NODE_MARK: &str = "graph_edit/intervention";
/// The keys and kinds of an edit's record entry.
pub mod keys {
    pub const KIND: &str = "kind";
    pub const PROVENANCE: &str = "provenance";
    pub const OLD: &str = "old";
    pub const NEW: &str = "new";
    pub const FROM: &str = "from";
    pub const TO: &str = "to";
    pub const NODE: &str = "node";
    pub const TOKEN_SET: &str = "token_set";
    pub const OCCURRENCE_LINKS: &str = "occurrence_links";
    pub const CONTROL_EDGE: &str = "control_edge";
    pub const FORM_LINK: &str = "form_link";
    pub const ATTACHED: &str = "attached";
    pub const SELECTS: &str = "selects";
    /// Every key and kind, by its Rust name lower-cased (as exported to Python).
    pub const ALL: [(&str, &str); 13] = [
        ("kind", KIND),
        ("provenance", PROVENANCE),
        ("old", OLD),
        ("new", NEW),
        ("from", FROM),
        ("to", TO),
        ("node", NODE),
        ("token_set", TOKEN_SET),
        ("occurrence_links", OCCURRENCE_LINKS),
        ("control_edge", CONTROL_EDGE),
        ("form_link", FORM_LINK),
        ("attached", ATTACHED),
        ("selects", SELECTS),
    ];
}

/// One edit of the working graph by a caller.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphEdit {
    /// Token node `node` (of a completed sentence) took word `new` (it had `old`) ([`super::edit_request`]).
    TokenSet { node: NodeId, old: u32, new: u32 },
    /// The control edge `from --control.unused--> to` between two Token nodes ([`super::control_edit`]).
    ControlEdge { from: NodeId, to: NodeId },
    /// The selects edges of Token `token` replaced by `to` ([`super::selects_edit`]).
    Selects {
        token: NodeId,
        to: Vec<(NodeId, f64)>,
    },
    /// Token `token` lost its word identity, or has it again ([`super::form_edit`]).
    FormLink { token: NodeId, attached: bool },
    OccurrenceLinks {
        distance: usize,
        changes: Vec<crate::occurrence::Change<NodeId>>,
    },
}

impl GraphEdit {
    /// Its entry in the session's record.
    pub fn to_json(&self) -> Json {
        use keys as k;
        match self {
            GraphEdit::TokenSet { node, old, new } => json!({
                k::KIND: k::TOKEN_SET, k::PROVENANCE: PROVENANCE, k::NODE: node, k::OLD: old, k::NEW: new}),
            GraphEdit::OccurrenceLinks { distance, changes } => {
                json!({k::KIND:k::OCCURRENCE_LINKS,k::PROVENANCE:PROVENANCE,"distance":distance,"changes":changes})
            }
            GraphEdit::ControlEdge { from, to } => json!({
                k::KIND: k::CONTROL_EDGE, k::PROVENANCE: PROVENANCE, k::FROM: from, k::TO: to}),
            GraphEdit::FormLink { token, attached } => json!({
                k::KIND: k::FORM_LINK, k::PROVENANCE: PROVENANCE, k::NODE: token, k::ATTACHED: attached}),
            GraphEdit::Selects { token, to } => json!({
                k::KIND: k::SELECTS, k::PROVENANCE: PROVENANCE, k::NODE: token, k::TO: to}),
        }
    }

    /// The nodes it edited (each is marked with [`NODE_MARK`]).
    pub fn nodes(&self) -> Vec<NodeId> {
        match *self {
            GraphEdit::TokenSet { node, .. } => vec![node],
            GraphEdit::OccurrenceLinks { ref changes, .. } => changes
                .iter()
                .flat_map(|c| c.nodes().copied())
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect(),
            GraphEdit::ControlEdge { from, to } => vec![from, to],
            GraphEdit::FormLink { token, .. } => vec![token],
            GraphEdit::Selects { token, ref to } => {
                let mut n: Vec<NodeId> = std::iter::once(token)
                    .chain(to.iter().map(|t| t.0))
                    .collect();
                n.sort_unstable();
                n.dedup();
                n
            }
        }
    }
}

impl<M: std::ops::Deref<Target = crate::Model> + Clone> super::ComposedSession<M> {
    /// The graph edits made, in order.
    pub fn graph_edits(&self) -> &[GraphEdit] {
        &self.graph_edits
    }
}
