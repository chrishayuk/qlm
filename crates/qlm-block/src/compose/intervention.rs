//! Interventions: typed edits of a composed session's working graph between pushes, made by a caller (an experiment
//! or an acceptance test), never by the model. They exist so a causal test can hold the text constant and change
//! the graph state the reads compute from (an operand mention's value, or which Result a mention is).
//!
//! Each edit goes through the graph's own API, so its refusals and budgets apply, and each is logged: the session's
//! record names every intervention, with provenance [`INTERVENTION`]. Nothing an intervention writes is produced
//! by the session. A re-pointed mention is identified with an existing committed Result, and its span's author
//! (`said/author`) is not changed. Edits take effect at the next read (a word start is read once).

use super::MentionTypes;
use crate::quantity::graph::QuantityTypes;
use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind};
use serde_json::{json, Value as Json};

/// The provenance an intervention is recorded with.
pub const INTERVENTION: &str = "intervention";
/// The record's key for the interventions made (absent when there were none, so an unedited run's record is
/// unchanged).
pub const RECORD_KEY: &str = "interventions";

/// One edit of the working graph by a caller.
#[derive(Clone, Debug, PartialEq)]
pub enum Intervention {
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

impl Intervention {
    /// Its entry in the session's record.
    pub fn to_json(&self) -> Json {
        match self {
            Intervention::MentionValue { mention, old, new } => json!({
                "kind": "mention_value", "provenance": INTERVENTION,
                "mention": mention, "old": old.to_string(), "new": new.to_string()}),
            Intervention::Repoint { mention, from, to } => json!({
                "kind": "repoint", "provenance": INTERVENTION, "mention": mention, "from": from, "to": to}),
        }
    }
}

/// The mention node `n`: it exists, is a Quantity, and a Token mentions it. Its types.
fn mention(g: &Graph, n: NodeId) -> Result<(MentionTypes, QuantityTypes), String> {
    let kind = g.kind(n).ok_or_else(|| format!("no node {n}"))?;
    let types = MentionTypes::lookup(g).zip(QuantityTypes::lookup(g));
    let (m, q) = types.ok_or("no mentions written yet")?;
    if kind != NodeKind::Quantity || g.incoming(n, m.mentions).is_empty() {
        return Err(format!("node {n} is not a mention (a {kind:?})"));
    }
    Ok((m, q))
}

/// Sets mention `n`'s value. Refused for a node that is not a mention, and for a mention identified with a
/// Result (its operand is the Result: re-point it instead, so the edit is not silently without effect).
pub fn set_mention_value(g: &mut Graph, n: NodeId, v: Value) -> Result<Intervention, String> {
    let (m, q) = mention(g, n)?;
    if !g.edges(n, m.is).is_empty() {
        return Err(format!(
            "mention {n} is a Result: re-point its identity instead"
        ));
    }
    let old =
        (g.attr(n, q.value).cloned()).ok_or_else(|| format!("mention {n} without a value"))?;
    g.set_attr(n, q.value, v.clone())
        .map_err(|e| format!("{e:?}"))?;
    Ok(Intervention::MentionValue {
        mention: n,
        old,
        new: v,
    })
}

/// Identifies mention `n` with the committed Result `to` (replacing the Result it was, if any). Refused for a node
/// that is not a mention, and for a target that is not a committed Result.
pub fn repoint(g: &mut Graph, n: NodeId, to: NodeId) -> Result<Intervention, String> {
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
    let from = g.edges(n, m.is).first().map(|e| e.dst);
    // the room first, so a refused edit leaves the mention as it was
    if from.is_none() {
        g.room_for(0, &[(n, 1)]).map_err(|e| format!("{e:?}"))?;
    }
    g.remove_edges(n, m.is).map_err(|e| format!("{e:?}"))?;
    g.add_edge(n, m.is, to, 1.0).map_err(|e| format!("{e:?}"))?;
    Ok(Intervention::Repoint {
        mention: n,
        from,
        to,
    })
}

/// A mention for a caller: its node, the Token that says it, its value and the Result it is (if any).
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
    /// Applies one edit to the document's graph and logs it. Refused while the graph is borrowed (a push or a read in
    /// progress) and after a failed push (the session's parts may disagree).
    fn intervene(
        &mut self,
        edit: impl FnOnce(&mut Graph) -> Result<Intervention, String>,
    ) -> Result<(), String> {
        if self.broken() {
            return Err("an intervention after a failed push".into());
        }
        let shared = self.document().shared();
        let mut g = (shared.try_borrow_mut())
            .map_err(|_| "an intervention during a push or a read".to_string())?;
        let done = edit(&mut g)?;
        self.interventions.push(done);
        Ok(())
    }

    /// Sets mention `mention`'s value ([`set_mention_value`]), logged as an intervention.
    pub fn set_mention_value(&mut self, mention: NodeId, value: Value) -> Result<(), String> {
        self.intervene(|g| set_mention_value(g, mention, value))
    }

    /// Identifies mention `mention` with the committed Result `to` ([`repoint`]), logged as an intervention.
    pub fn repoint_mention(&mut self, mention: NodeId, to: NodeId) -> Result<(), String> {
        self.intervene(|g| repoint(g, mention, to))
    }

    /// The interventions made, in order.
    pub fn interventions(&self) -> &[Intervention] {
        &self.interventions
    }

    /// Every mention on the document's graph ([`mentions`]).
    pub fn mentions(&self) -> Vec<MentionView> {
        mentions(&self.document().graph())
    }
}
