//! Graph edits: typed edits of a composed session's working graph between pushes, made by a caller (an experiment
//! or an acceptance test), never by the model. They let a causal test hold the text constant and change the graph
//! state the reads compute from: an operand mention's value, or which Result a mention is.
//!
//! Each edit goes through the graph's own API, so its refusals and budgets apply. It is checked whole before anything
//! is written, so a refused edit changes nothing. Each accepted edit is logged: the session's record names it under
//! [`RECORD_KEY`] with provenance [`PROVENANCE`]. Nothing an edit writes is produced by the session: a re-pointed
//! mention is identified with an existing committed Result, and its span's author (`said/author`) is unchanged.
//! Edits take effect at the next read (a word start is read once). A session with edits makes no fitting rows
//! (`invoke_rows` refuses), so an edited value can never reach a fit.

use super::MentionTypes;
use crate::quantity::graph::QuantityTypes;
use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind};
use serde_json::{json, Value as Json};

/// The provenance a graph edit is recorded with.
pub const PROVENANCE: &str = "intervention";
/// The record's key for the edits made (absent when there were none, so an unedited run's record is unchanged).
pub const RECORD_KEY: &str = "interventions";
/// The keys and kinds of an edit's record entry.
pub mod keys {
    pub const KIND: &str = "kind";
    pub const PROVENANCE: &str = "provenance";
    pub const MENTION: &str = "mention";
    pub const OLD: &str = "old";
    pub const NEW: &str = "new";
    pub const FROM: &str = "from";
    pub const TO: &str = "to";
    pub const MENTION_VALUE: &str = "mention_value";
    pub const REPOINT: &str = "repoint";
}

/// One edit of the working graph by a caller.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphEdit {
    /// A mention's value changed from `old` to `new`.
    MentionValue {
        mention: NodeId,
        old: Value,
        new: Value,
    },
    /// A mention's identity: from the Result it was (none: it was a Quantity) to the committed Result `to`.
    Repoint {
        mention: NodeId,
        from: Option<NodeId>,
        to: NodeId,
    },
}

impl GraphEdit {
    /// Its entry in the session's record.
    pub fn to_json(&self) -> Json {
        use keys as k;
        match self {
            GraphEdit::MentionValue { mention, old, new } => json!({
                k::KIND: k::MENTION_VALUE, k::PROVENANCE: PROVENANCE,
                k::MENTION: mention, k::OLD: old.to_string(), k::NEW: new.to_string()}),
            GraphEdit::Repoint { mention, from, to } => json!({
                k::KIND: k::REPOINT, k::PROVENANCE: PROVENANCE, k::MENTION: mention, k::FROM: from, k::TO: to}),
        }
    }
}

/// The mention node `n`: it exists, is a Quantity, and a Token mentions it. Its types.
fn mention(g: &Graph, n: NodeId) -> Result<(MentionTypes, QuantityTypes), String> {
    let kind = g.kind(n).ok_or_else(|| format!("no node {n}"))?;
    if kind != NodeKind::Quantity {
        return Err(format!("node {n} is not a mention (a {kind:?})"));
    }
    let types = MentionTypes::lookup(g).zip(QuantityTypes::lookup(g));
    let (m, q) = types.ok_or("no mentions written yet")?;
    if g.incoming(n, m.mentions).is_empty() {
        return Err(format!(
            "node {n} is not a mention (a Quantity no Token mentions)"
        ));
    }
    Ok((m, q))
}

/// Sets mention `n`'s value. Refused for a node that is not a mention, for a value that is not a number, and for a
/// mention identified with a Result (its operand is the Result: re-point it instead, so the edit is not silently
/// without effect).
pub fn set_mention_value(g: &mut Graph, n: NodeId, v: Value) -> Result<GraphEdit, String> {
    let (m, q) = mention(g, n)?;
    if !matches!(v, Value::Int(_) | Value::Rat(_)) {
        return Err(format!("a mention's value must be a number, not {v}"));
    }
    if !g.edges(n, m.is).is_empty() {
        return Err(format!(
            "mention {n} is a Result: re-point its identity instead"
        ));
    }
    let old =
        (g.attr(n, q.value).cloned()).ok_or_else(|| format!("mention {n} without a value"))?;
    g.set_attr(n, q.value, v.clone())
        .map_err(|e| format!("{e:?}"))?;
    Ok(GraphEdit::MentionValue {
        mention: n,
        old,
        new: v,
    })
}

/// Whether `from` reaches `target` through `derived_from` edges.
fn derives_from(
    g: &Graph,
    from: NodeId,
    target: NodeId,
    derived_from: qlm_wgraph::basics::TypeId,
) -> bool {
    let (mut seen, mut todo) = (std::collections::HashSet::new(), vec![from]);
    while let Some(x) = todo.pop() {
        if x == target {
            return true;
        }
        if seen.insert(x) {
            todo.extend(g.edges(x, derived_from).iter().map(|e| e.dst));
        }
    }
    false
}

/// Identifies mention `n` with the committed Result `to` (replacing the Result it was, if any). Everything is checked
/// before the old identity is removed, so a refused re-point changes nothing. Refused for a node that is not a
/// mention; a target that does not exist, is not a Result or is not committed; a Result written after the mention (a
/// mention can only be an earlier Result); a Result derived from the mention itself (a cycle); and past the budget.
pub fn repoint(g: &mut Graph, n: NodeId, to: NodeId) -> Result<GraphEdit, String> {
    let (m, q) = mention(g, n)?;
    let kind = g.kind(to).ok_or_else(|| format!("no node {to}"))?;
    if kind != NodeKind::Result {
        return Err(format!("node {to} is not a Result (a {kind:?})"));
    }
    if g.attr(to, q.committed) != Some(&Value::Bool(true)) {
        return Err(format!(
            "Result {to} is not committed: a mention is identified only with a committed Result"
        ));
    }
    // node ids only grow: a Result written after the mention cannot be what its words said
    if to > n {
        return Err(format!(
            "Result {to} was written after mention {n}: a mention is only an earlier Result"
        ));
    }
    if derives_from(g, to, n, q.derived_from) {
        return Err(format!(
            "Result {to} is derived from mention {n}: the re-point would make a cycle"
        ));
    }
    let from = g.edges(n, m.is).first().map(|e| e.dst);
    // the room for the new edge with the old one gone (it is replaced in place), checked before anything is written
    let replaced = usize::from(from.is_none());
    g.room_for(0, &[(n, replaced)])
        .map_err(|e| format!("{e:?}"))?;
    g.remove_edges(n, m.is).map_err(|e| format!("{e:?}"))?;
    g.add_edge(n, m.is, to, 1.0).map_err(|e| format!("{e:?}"))?;
    Ok(GraphEdit::Repoint {
        mention: n,
        from,
        to,
    })
}

/// A mention for a caller: its node, the Token that says it, its value (absent only for a malformed mention, which
/// the read refuses) and the Result it is (if any).
#[derive(Clone, Debug, PartialEq)]
pub struct MentionView {
    pub node: NodeId,
    pub token: NodeId,
    pub value: Option<Value>,
    pub is: Option<NodeId>,
}

/// Every mention on the graph, in Token order.
pub fn mentions(g: &Graph) -> Vec<MentionView> {
    let Some((m, q)) = MentionTypes::lookup(g).zip(QuantityTypes::lookup(g)) else {
        return vec![];
    };
    let mut out = vec![];
    for &t in g.token_nodes() {
        for e in g.edges(t, m.mentions) {
            out.push(MentionView {
                node: e.dst,
                token: t,
                value: g.attr(e.dst, q.value).cloned(),
                is: g.edges(e.dst, m.is).first().map(|e| e.dst),
            });
        }
    }
    out
}

impl<M: std::ops::Deref<Target = crate::Model> + Clone> super::ComposedSession<M> {
    /// Applies one edit to the document's graph and logs it. Refused after a failed push (the session's parts may
    /// disagree) and while the graph is borrowed (a push or a read in progress).
    fn edit_graph(
        &mut self,
        edit: impl FnOnce(&mut Graph) -> Result<GraphEdit, String>,
    ) -> Result<(), String> {
        if self.broken() {
            return Err("a graph edit after a failed push".into());
        }
        let shared = self.document().shared();
        let mut g = (shared.try_borrow_mut())
            .map_err(|_| "a graph edit during a push or a read".to_string())?;
        let done = edit(&mut g)?;
        self.graph_edits.push(done);
        Ok(())
    }

    /// Sets mention `mention`'s value ([`set_mention_value`]), logged as a graph edit.
    pub fn set_mention_value(&mut self, mention: NodeId, value: Value) -> Result<(), String> {
        self.edit_graph(|g| set_mention_value(g, mention, value))
    }

    /// Identifies mention `mention` with the committed Result `to` ([`repoint`]), logged as a graph edit.
    pub fn repoint_mention(&mut self, mention: NodeId, to: NodeId) -> Result<(), String> {
        self.edit_graph(|g| repoint(g, mention, to))
    }

    /// The graph edits made, in order.
    pub fn graph_edits(&self) -> &[GraphEdit] {
        &self.graph_edits
    }

    /// Every mention on the document's graph ([`mentions`]).
    pub fn mentions(&self) -> Vec<MentionView> {
        mentions(&self.document().graph())
    }
}
