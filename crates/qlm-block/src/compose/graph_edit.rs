//! Graph edits: typed edits of a composed session's working graph between pushes, made by a caller (an experiment
//! or an acceptance test), never by the model. They let a causal test hold the text constant and change the graph
//! state the reads compute from: an operand mention's value, which Result a mention is, or a slot of the slot memory
//! (entity -> slot class -> value: [`super::slot_edit`]).
//!
//! Each edit goes through the graph's own API, so its refusals and budgets apply. It is checked whole before anything
//! is written, so a refused edit changes nothing. Each accepted edit is logged: the session's record names it under
//! [`RECORD_KEY`] with provenance [`PROVENANCE`], and every node it edited carries the attribute [`NODE_MARK`] (the
//! index of its latest edit in that list), so a copy of the graph shows what was edited. Nothing an edit writes is
//! produced by the session: a re-pointed mention is identified with an existing committed Result, and its span's
//! author (`said/author`) is unchanged.
//! Edits take effect at the next read: every edit that changes the graph drops the distributions the session has
//! already computed at the current position, so a read after the edit is computed from the edited graph. A word start's
//! computation read is made once, so a mention edit is refused, typed ([`HeldByOpenRead`]), while a read depends on
//! the mention: once the current word start has been read (until the next word is pushed), and while an active offer's candidates
//! reach it (until the offer expires, which across a sign word is the end of the magnitude's word). A session with edits makes no fitting rows
//! (`invoke_rows` refuses), so an edited value can never reach a fit.

use super::MentionTypes;
use crate::quantity::graph::QuantityTypes;
use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, NodeKind};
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
    pub const MENTION: &str = "mention";
    pub const OLD: &str = "old";
    pub const NEW: &str = "new";
    pub const FROM: &str = "from";
    pub const TO: &str = "to";
    pub const KEY: &str = "key";
    pub const TO_KEY: &str = "to_key";
    pub const CLASS: &str = "class";
    pub const VALUE: &str = "value";
    pub const REPLACED: &str = "replaced";
    pub const MENTION_VALUE: &str = "mention_value";
    pub const REPOINT: &str = "repoint";
    pub const SLOT_SET: &str = "slot_set";
    pub const SLOT_MOVE: &str = "slot_move";
    pub const SLOT_CLEAR: &str = "slot_clear";
    pub const NODE: &str = "node";
    pub const TOKEN_SET: &str = "token_set";
    /// Every key and kind, by its Rust name lower-cased (as exported to Python).
    pub const ALL: [(&str, &str); 19] = [
        ("kind", KIND),
        ("provenance", PROVENANCE),
        ("mention", MENTION),
        ("old", OLD),
        ("new", NEW),
        ("from", FROM),
        ("to", TO),
        ("key", KEY),
        ("to_key", TO_KEY),
        ("class", CLASS),
        ("value", VALUE),
        ("replaced", REPLACED),
        ("mention_value", MENTION_VALUE),
        ("repoint", REPOINT),
        ("slot_set", SLOT_SET),
        ("slot_move", SLOT_MOVE),
        ("slot_clear", SLOT_CLEAR),
        ("node", NODE),
        ("token_set", TOKEN_SET),
    ];
}

/// Why an edit was refused, and whether the graph was changed anyway (only when undoing a partial write failed, which
/// ends the session: its graph no longer says what its log does).
#[derive(Clone, Debug, PartialEq)]
pub struct EditFailure {
    pub message: String,
    pub graph_changed: bool,
}

impl From<String> for EditFailure {
    /// A refusal before anything was written.
    fn from(message: String) -> Self {
        EditFailure {
            message,
            graph_changed: false,
        }
    }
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
    /// Slot `class` of the entity `key` set to `new` (it held `old`); `node` is the key's Entity node.
    SlotSet {
        key: u32,
        class: u32,
        old: Option<u32>,
        new: u32,
        node: NodeId,
    },
    /// Slot `class`'s `value` moved from entity `key` to entity `to_key` (whose slot held `replaced`); `nodes` are
    /// the two Entity nodes.
    SlotMove {
        key: u32,
        to_key: u32,
        class: u32,
        value: u32,
        replaced: Option<u32>,
        nodes: [NodeId; 2],
    },
    /// Slot `class` of the entity `key` emptied (it held `old`).
    SlotClear {
        key: u32,
        class: u32,
        old: u32,
        node: NodeId,
    },
    /// Token node `node` (of a completed sentence) took word `new` (it had `old`) ([`super::edit_request`]).
    TokenSet { node: NodeId, old: u32, new: u32 },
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
            GraphEdit::SlotSet {
                key,
                class,
                old,
                new,
                ..
            } => json!({
                k::KIND: k::SLOT_SET, k::PROVENANCE: PROVENANCE, k::KEY: key, k::CLASS: class, k::OLD: old,
                k::NEW: new}),
            GraphEdit::SlotMove {
                key,
                to_key,
                class,
                value,
                replaced,
                ..
            } => json!({
                k::KIND: k::SLOT_MOVE, k::PROVENANCE: PROVENANCE, k::KEY: key, k::TO_KEY: to_key, k::CLASS: class,
                k::VALUE: value, k::REPLACED: replaced}),
            GraphEdit::SlotClear {
                key, class, old, ..
            } => json!({
                k::KIND: k::SLOT_CLEAR, k::PROVENANCE: PROVENANCE, k::KEY: key, k::CLASS: class, k::OLD: old}),
            GraphEdit::TokenSet { node, old, new } => json!({
                k::KIND: k::TOKEN_SET, k::PROVENANCE: PROVENANCE, k::NODE: node, k::OLD: old, k::NEW: new}),
        }
    }

    /// The nodes it edited (each is marked with [`NODE_MARK`]).
    pub fn nodes(&self) -> Vec<NodeId> {
        match *self {
            GraphEdit::MentionValue { mention, .. } | GraphEdit::Repoint { mention, .. } => {
                vec![mention]
            }
            GraphEdit::SlotSet { node, .. }
            | GraphEdit::SlotClear { node, .. }
            | GraphEdit::TokenSet { node, .. } => vec![node],
            GraphEdit::SlotMove { nodes, .. } => nodes.to_vec(),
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

/// The text every refusal of an edit to a mention a read depends on contains ([`HeldByOpenRead`]).
pub const HELD_BY_OPEN_READ: &str = "held by an open read";

/// What holds a mention against edits: a read that depends on it as it stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenRead {
    /// The read whose offer is active at Goal `goal`: one of the Goal's `candidate` edges reaches the mention or the
    /// Result it is. The read's derivations were computed from the mention and its settlement checks them against it.
    /// Held until the offer expires: when the next word is pushed, or across a sign word at the end of the magnitude's word.
    Offer { goal: NodeId },
    /// The read of the current word start was made (its mark is on Token `token`) and read every mention of its frame
    /// as it stood, whether or not it kept an offer: a word start is read once, so an edit now would be silently
    /// ignored by it. Held until the next word is pushed (a spelled word's symbols add no Token: the hold lasts to the word's end). Over-refuses by design: it holds every mention, not only its frame's, so any mention edit after a read is refused until the next word.
    Position { token: NodeId },
}

/// The typed refusal of an edit of mention `mention` while a read depends on it ([`OpenRead`]). The same edit is
/// accepted once the read no longer holds the mention. Two mentions identified with one Result are held together
/// (over-refusal: the `is` edge does not say which mention the read addressed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldByOpenRead {
    pub mention: NodeId,
    pub by: OpenRead,
}

impl std::fmt::Display for HeldByOpenRead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let m = self.mention;
        match self.by {
            OpenRead::Offer { goal } => write!(
                f,
                "mention {m} is {HELD_BY_OPEN_READ} (the active offer at Goal {goal}): edit it after the offer expires"
            ),
            OpenRead::Position { token } => write!(
                f,
                "mention {m} is {HELD_BY_OPEN_READ} (this word start was read, at Token {token}): edit it before \
                 reading, or after the next word"
            ),
        }
    }
}

/// Why a mention edit was refused: typed, so a caller matches the variant, not the text.
#[derive(Clone, Debug, PartialEq)]
pub enum MentionEditError {
    /// A read depends on the mention.
    Held(HeldByOpenRead),
    /// Any other refusal (not a mention, not a number, a bad target, the budget): nothing was written. Text until a
    /// follow-up (dated 16 Dec 2026: typed variants for these refusals, with the slot edits' NEW_NODE_IN_REGION, on
    /// 17 Dec).
    Refused(String),
}

impl std::fmt::Display for MentionEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MentionEditError::Held(h) => h.fmt(f),
            MentionEditError::Refused(m) => f.write_str(m),
        }
    }
}

impl From<String> for MentionEditError {
    fn from(m: String) -> Self {
        MentionEditError::Refused(m)
    }
}

/// The read that holds mention `n`, if any: an active offer reaching it (checked first), else the read of the current
/// word start, if made.
pub(crate) fn held_by_open_read(g: &Graph, n: NodeId) -> Option<HeldByOpenRead> {
    let by = offer_holding(g, n).or_else(|| position_read(g))?;
    Some(HeldByOpenRead { mention: n, by })
}

fn offer_holding(g: &Graph, n: NodeId) -> Option<OpenRead> {
    let offer = g.types.get(super::numeric_step::NUMERIC_OFFER)?;
    let (m, q) = MentionTypes::lookup(g).zip(QuantityTypes::lookup(g))?;
    let is = g.edges(n, m.is).first().map(|e| e.dst);
    let holds =
        |goal: NodeId| (g.edges(goal, q.candidate).iter()).any(|c| c.dst == n || Some(c.dst) == is);
    let goals = g.token_nodes().iter().flat_map(|&t| g.edges(t, offer));
    let goal = goals.map(|e| e.dst).find(|&goal| holds(goal))?;
    Some(OpenRead::Offer { goal })
}

/// The read that holds every Token against a Token edit, if any: an active offer (its derivations were selected from
/// the words as they stood) or the read of the current word start. Over-refuses by design, as the mention hold's
/// Position does: any Token edit waits until no offer is active and the current word start is unread.
pub(crate) fn token_held(g: &Graph) -> Option<OpenRead> {
    let active =
        |offer| (g.token_nodes().iter()).find_map(|&t| g.edges(t, offer).first().map(|e| e.dst));
    let offer = g
        .types
        .get(super::numeric_step::NUMERIC_OFFER)
        .and_then(active);
    offer
        .map(|goal| OpenRead::Offer { goal })
        .or_else(|| position_read(g))
}

fn position_read(g: &Graph) -> Option<OpenRead> {
    let read = g.types.get(super::numeric_step::NUMERIC_READ)?;
    let &token = g.token_nodes().last()?;
    g.dense(token, read).map(|_| OpenRead::Position { token })
}

/// Mention `n` for an edit: a mention ([`mention`]) no read holds.
fn editable_mention(
    g: &Graph,
    n: NodeId,
) -> Result<(MentionTypes, QuantityTypes), MentionEditError> {
    let types = mention(g, n)?;
    match held_by_open_read(g, n) {
        Some(h) => Err(MentionEditError::Held(h)),
        None => Ok(types),
    }
}

/// Sets mention `n`'s value. Refused for a node that is not a mention, for a value that is not a number, and for a
/// mention identified with a Result (its operand is the Result: re-point it instead, so the edit is not silently
/// without effect).
pub fn set_mention_value(
    g: &mut Graph,
    n: NodeId,
    v: Value,
) -> Result<GraphEdit, MentionEditError> {
    editable_mention(g, n)?;
    Ok(write_mention_value(g, n, v)?)
}

fn write_mention_value(g: &mut Graph, n: NodeId, v: Value) -> Result<GraphEdit, String> {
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
pub fn repoint(g: &mut Graph, n: NodeId, to: NodeId) -> Result<GraphEdit, MentionEditError> {
    editable_mention(g, n)?;
    Ok(write_repoint(g, n, to)?)
}

fn write_repoint(g: &mut Graph, n: NodeId, to: NodeId) -> Result<GraphEdit, String> {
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

/// Whether marks can be written to `g` at all: it has budgets (every write needs them). Each mark goes to a node the
/// edit itself has just written under the same checks (`scope`, `writable`), so once an edit succeeds its marks can be
/// written.
fn markable(g: &Graph) -> Result<(), String> {
    match g.state_budgets() {
        Some(_) => Ok(()),
        None => Err("a graph edit on a graph without budgets".into()),
    }
}

/// Marks `nodes` with the index of their edit.
fn mark(g: &mut Graph, nodes: &[NodeId], index: usize) -> Result<(), String> {
    let (t, v) = (g.types.id(NODE_MARK), Value::int(index as i64));
    for &n in nodes {
        g.set_attr(n, t, v.clone())
            .map_err(|e| format!("marking edited node {n}: {e:?}"))?;
    }
    Ok(())
}

/// Logs an applied edit, then marks its nodes with `mark`: the edit is in the log before anything else can fail, so an
/// applied edit is never unlogged (and the session, having edits, makes no fitting rows). A marking failure is an
/// error naming the logged edit.
fn log_and_mark(
    log: &mut Vec<GraphEdit>,
    g: &mut Graph,
    done: GraphEdit,
    mark: impl FnOnce(&mut Graph, &[NodeId], usize) -> Result<(), String>,
) -> Result<(), String> {
    let (index, nodes) = (log.len(), done.nodes());
    log.push(done);
    mark(g, &nodes, index)
        .map_err(|e| format!("graph edit {index} applied and logged, but not marked: {e}"))
}

impl<M: std::ops::Deref<Target = crate::Model> + Clone> super::ComposedSession<M> {
    /// Refused after a failed push (the session's parts may disagree).
    pub(super) fn editable(&self) -> Result<(), String> {
        match self.broken() {
            true => Err("a graph edit after a failed push".into()),
            false => Ok(()),
        }
    }

    /// Applies one edit to the document's graph, logs it, then marks the nodes it edited ([`NODE_MARK`]). Refused
    /// after a failed push, while the graph is borrowed (a push or a read in progress), and on a graph without budgets
    /// (checked before anything is written). Every node marked was written by the edit under the same checks, so the
    /// mark cannot fail after the edit; if it did, the edit stays logged (an applied edit is never unlogged) and the
    /// session ends ([`log_and_mark`]).
    pub(super) fn edit_graph(
        &mut self,
        edit: impl FnOnce(&mut Graph) -> Result<GraphEdit, EditFailure>,
    ) -> Result<(), String> {
        self.editable()?;
        let shared = self.document().shared();
        let mut g = (shared.try_borrow_mut())
            .map_err(|_| "a graph edit during a push or a read".to_string())?;
        markable(&g)?;
        let done = match edit(&mut g) {
            Ok(done) => done,
            Err(f) => {
                if f.graph_changed {
                    self.incomplete = true;
                    self.forget_position();
                }
                return Err(f.message);
            }
        };
        // the edit is on the graph: the distributions already read at this position are not (they are read again)
        self.forget_position();
        let out = log_and_mark(&mut self.graph_edits, &mut g, done, mark);
        if out.is_err() {
            self.incomplete = true;
        }
        out
    }

    /// Sets mention `mention`'s value ([`set_mention_value`]), logged as a graph edit.
    pub fn set_mention_value(
        &mut self,
        mention: NodeId,
        value: Value,
    ) -> Result<(), MentionEditError> {
        self.edit_mention(|g| set_mention_value(g, mention, value))
    }

    /// Identifies mention `mention` with the committed Result `to` ([`repoint`]), logged as a graph edit.
    pub fn repoint_mention(&mut self, mention: NodeId, to: NodeId) -> Result<(), MentionEditError> {
        self.edit_mention(|g| repoint(g, mention, to))
    }

    /// [`Self::edit_graph`] of a mention edit, keeping its typed refusal.
    fn edit_mention(
        &mut self,
        edit: impl FnOnce(&mut Graph) -> Result<GraphEdit, MentionEditError>,
    ) -> Result<(), MentionEditError> {
        let mut held = None;
        let out = self.edit_graph(|g| {
            edit(g).map_err(|e| {
                if let MentionEditError::Held(h) = e {
                    held = Some(h);
                }
                EditFailure::from(e.to_string())
            })
        });
        out.map_err(|e| match held {
            Some(h) => MentionEditError::Held(h),
            None => MentionEditError::Refused(e),
        })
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

#[cfg(test)]
mod tests {
    use super::*;
    use qlm_wgraph::StateBudgets;

    fn bare() -> Graph {
        Graph::new(&[], vec![], vec![], 0, true, qlm_wgraph::Predict::Final)
    }

    fn graph() -> Graph {
        let mut g = bare();
        g.set_state_budgets(StateBudgets {
            max_nodes: 8,
            max_edges: 8,
            max_dense_values: 0,
        });
        g
    }

    /// An injected marking failure: the edit stays logged (never unlogged), and the error names it.
    #[test]
    fn a_failed_mark_leaves_the_edit_logged() {
        let mut g = graph();
        let mut log = Vec::new();
        let edit = GraphEdit::SlotClear {
            key: 1,
            class: 0,
            old: 2,
            node: 0,
        };
        let e = log_and_mark(&mut log, &mut g, edit.clone(), |_, _, _| {
            Err("injected".into())
        })
        .unwrap_err();
        assert!(
            e.contains("applied and logged") && e.contains("injected"),
            "{e}"
        );
        assert_eq!(log, [edit]);
    }

    /// Two Tokens, a mention on each (the second identified with a Result), and a Goal: (graph, mentions, the Result,
    /// the Goal).
    fn with_mentions() -> (Graph, [NodeId; 2], NodeId, NodeId) {
        let mut g = bare();
        g.set_state_budgets(StateBudgets {
            max_nodes: 16,
            max_edges: 16,
            max_dense_values: 4,
        });
        g.add(1);
        g.add(2);
        let t = g.token_nodes().to_vec();
        let (m, _) = (MentionTypes::intern(&mut g), QuantityTypes::intern(&mut g));
        let prov = || qlm_wgraph::Provenance {
            mode: Mode::Observed,
            by: None,
            op: "test".into(),
        };
        let a = g.add_node(NodeKind::Quantity, prov()).unwrap();
        let b = g.add_node(NodeKind::Quantity, prov()).unwrap();
        g.add_edge(t[0], m.mentions, a, 1.0).unwrap();
        g.add_edge(t[1], m.mentions, b, 1.0).unwrap();
        let r = g.add_node(NodeKind::Result, prov()).unwrap();
        g.add_edge(b, m.is, r, 1.0).unwrap();
        let goal = g.add_node(NodeKind::Goal, prov()).unwrap();
        (g, [a, b], r, goal)
    }

    fn offer(g: &mut Graph, holder: NodeId, goal: NodeId, candidate: NodeId) {
        let (o, q) = (
            g.types.id(super::super::numeric_step::NUMERIC_OFFER),
            QuantityTypes::intern(g),
        );
        g.add_edge(holder, o, goal, 1.0).unwrap();
        g.add_edge(goal, q.candidate, candidate, 1.0).unwrap();
    }

    #[test]
    fn no_read_holds_nothing() {
        let (g, [a, b], _, _) = with_mentions();
        assert_eq!(
            (held_by_open_read(&g, a), held_by_open_read(&g, b)),
            (None, None)
        );
    }

    /// An active offer holds the mentions its candidates reach, directly or through the Result a mention is; not the
    /// others; and nothing once the offer edge is gone.
    #[test]
    fn an_active_offer_holds_its_candidates_and_their_mentions() {
        let (mut g, [a, b], r, goal) = with_mentions();
        let holder = g.token_nodes()[0];
        offer(&mut g, holder, goal, a);
        let by = OpenRead::Offer { goal };
        assert_eq!(
            held_by_open_read(&g, a),
            Some(HeldByOpenRead { mention: a, by })
        );
        assert_eq!(
            held_by_open_read(&g, b),
            None,
            "an unheld mention stays editable"
        );
        let q = QuantityTypes::lookup(&g).unwrap();
        g.add_edge(goal, q.candidate, r, 1.0).unwrap();
        assert_eq!(
            held_by_open_read(&g, b),
            Some(HeldByOpenRead { mention: b, by }),
            "through its is edge"
        );
        let o = g
            .types
            .get(super::super::numeric_step::NUMERIC_OFFER)
            .unwrap();
        g.remove_edges(holder, o).unwrap();
        assert_eq!(
            (held_by_open_read(&g, a), held_by_open_read(&g, b)),
            (None, None),
            "expired"
        );
    }

    /// The read of the current word start, made (its mark on the newest Token) whether or not it kept an offer, holds
    /// every mention; a mark on an earlier Token (a word start already passed) holds none.
    #[test]
    fn the_read_of_the_current_word_start_holds_every_mention() {
        let (mut g, [a, b], _, _) = with_mentions();
        let t = g.token_nodes().to_vec();
        let read = g
            .declare_dense(super::super::numeric_step::NUMERIC_READ, 1)
            .unwrap();
        g.set_dense(t[0], read, &[0.5]).unwrap();
        assert_eq!(held_by_open_read(&g, a), None, "an earlier word start");
        g.set_dense(t[1], read, &[0.0]).unwrap();
        let by = OpenRead::Position { token: t[1] };
        assert_eq!(
            held_by_open_read(&g, a),
            Some(HeldByOpenRead { mention: a, by })
        );
        assert_eq!(
            held_by_open_read(&g, b),
            Some(HeldByOpenRead { mention: b, by })
        );
        // the typed refusal, before anything is written
        let e = set_mention_value(&mut g, a, Value::int(9)).unwrap_err();
        assert_eq!(e, MentionEditError::Held(HeldByOpenRead { mention: a, by }));
        assert!(e.to_string().contains(HELD_BY_OPEN_READ));
    }

    #[test]
    fn marks_need_budgets() {
        assert!(markable(&bare()).unwrap_err().contains("without budgets"));
        assert!(markable(&graph()).is_ok());
    }
}
