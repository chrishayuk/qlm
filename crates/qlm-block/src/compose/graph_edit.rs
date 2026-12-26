//! Graph edits: typed edits of a composed session's working graph between pushes, made by a caller (an experiment
//! or an acceptance test, as requests of the one entry point [`super::ComposedSession::apply_graph_edit`]), never by
//! the model. They let a causal test hold the text constant and change the graph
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
    pub const OCCURRENCE_LINKS: &str = "occurrence_links";
    pub const HOLDERS: &str = "quantity_holders";
    pub const CONTROL_EDGE: &str = "control_edge";
    pub const FORM_LINK: &str = "form_link";
    pub const ATTACHED: &str = "attached";
    pub const SELECTS: &str = "selects";
    /// Every key and kind, by its Rust name lower-cased (as exported to Python).
    pub const ALL: [(&str, &str); 25] = [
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
        ("occurrence_links", OCCURRENCE_LINKS),
        ("holders", HOLDERS),
        ("control_edge", CONTROL_EDGE),
        ("form_link", FORM_LINK),
        ("attached", ATTACHED),
        ("selects", SELECTS),
    ];
}

/// One edit of the working graph by a caller.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphEdit {
    /// Mention `mention`'s value changed from `old` to `new`: `version` is the new version of the mention that holds
    /// it (`version --version_of--> mention`); `mention` keeps `old` as history.
    MentionValue {
        mention: NodeId,
        version: NodeId,
        old: Value,
        new: Value,
    },
    /// A mention's identity: from the Result it was (none: it was a Quantity, or an unresolved set of held Results)
    /// to the held Result `to`.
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
    Holders {
        mention: NodeId,
        old: Vec<NodeId>,
        holders: Vec<super::holder_edit::HolderRef>,
    },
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
            GraphEdit::MentionValue {
                mention, old, new, ..
            } => json!({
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
            GraphEdit::OccurrenceLinks { distance, changes } => {
                json!({k::KIND:k::OCCURRENCE_LINKS,k::PROVENANCE:PROVENANCE,"distance":distance,"changes":changes})
            }
            GraphEdit::Holders {
                mention,
                old,
                holders,
            } => {
                json!({k::KIND:k::HOLDERS,k::PROVENANCE:PROVENANCE,k::MENTION:mention,k::OLD:old,k::NEW:holders})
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
            GraphEdit::MentionValue {
                mention, version, ..
            } => vec![mention, version],
            GraphEdit::Repoint { mention, .. } => vec![mention],
            GraphEdit::SlotSet { node, .. }
            | GraphEdit::SlotClear { node, .. }
            | GraphEdit::TokenSet { node, .. } => vec![node],
            GraphEdit::SlotMove { nodes, .. } => nodes.to_vec(),
            GraphEdit::OccurrenceLinks { ref changes, .. } => changes
                .iter()
                .flat_map(|c| c.nodes().copied())
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect(),
            GraphEdit::Holders {
                mention,
                ref holders,
                ..
            } => std::iter::once(mention)
                .chain(holders.iter().filter_map(|h| match h {
                    super::holder_edit::HolderRef::Fresh { token, .. } => Some(*token),
                    _ => None,
                }))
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

/// The mention node `n`: it exists, is a Quantity, and a Token mentions it. Its types.
fn mention(g: &Graph, n: NodeId) -> Result<(MentionTypes, QuantityTypes), String> {
    let kind = g.kind(n).ok_or_else(|| format!("no node {n}"))?;
    if kind != NodeKind::Quantity {
        return Err(format!("node {n} is not a mention (a {kind:?})"));
    }
    let types = MentionTypes::lookup(g).zip(QuantityTypes::lookup(g));
    let (m, q) = types.ok_or("no mentions written yet")?;
    if g.incoming_sources(n, m.mentions).len() == 0 {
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

/// Why a mention edit was refused (wrapped in [`super::edit_request::GraphEditError::Mention`]): typed, so a caller
/// matches the variant, not the text. The edit route's own refusals are [`super::edit_route::EditRouteError`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MentionEditError {
    /// A read depends on the mention.
    Held(HeldByOpenRead),
    Budget,
    /// A committed Result depends on the mention (over [`crate::cycle::selection::names::DEPENDENCY`]): it is
    /// authoritative, so a value edit that would make it stale is refused before any mutation.
    Committed {
        mention: NodeId,
        result: NodeId,
    },
    /// Whether the target is current could not be decided ([`crate::cycle::selection::EligibilityError`]).
    Eligibility(crate::cycle::selection::EligibilityError),
    /// Any other refusal of the mention edit itself (not a mention, not a number, a bad target, the budget): nothing
    /// was written. Text: typed variants for these refusals are a follow-up of their own.
    Refused(String),
}

impl std::fmt::Display for MentionEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MentionEditError::Budget=>f.write_str("mention edit dependency budget"),
            MentionEditError::Held(h) => h.fmt(f),
            MentionEditError::Eligibility(e) => e.fmt(f),
            MentionEditError::Committed { mention, result } => write!(
                f,
                "mention {mention} is a source of committed Result {result}: a committed Result is authoritative"
            ),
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
    held_checked(g, n, &mut |_, _| Ok(())).expect("unlimited inspection")
}

fn held_checked(
    g: &Graph,
    n: NodeId,
    visit: &mut crate::cycle::selection::Visit<'_>,
) -> Result<Option<HeldByOpenRead>, crate::cycle::selection::EligibilityError> {
    let held = |by| Some(HeldByOpenRead { mention: n, by });
    if let (Some(offer), Some((_, q))) = (
        g.types.get(super::numeric_step::NUMERIC_OFFER),
        MentionTypes::lookup(g).zip(QuantityTypes::lookup(g)),
    ) {
        // Preserve the earliest active offer in token and edge order.
        // A miss is still a lookup. Never materialise the whole edge row.
        for &token in g.token_nodes() {
            let mut offers = g.relation_visits(token, [Some(offer)]);
            for _ in 0..offers.len().max(1) {
                visit(1, 1)?;
                let Some(Some(link)) = offers.next() else {
                    continue;
                };
                let goal = link.dst;
                let mut evidence =
                    g.relation_visits(goal, [Some(q.candidate), Some(q.derived_from)]);
                for _ in 0..evidence.len().max(1) {
                    visit(1, 2)?;
                    if evidence.next().flatten().is_some_and(|e| e.dst == n) {
                        return Ok(held(OpenRead::Offer { goal }));
                    }
                }
            }
        }
    }
    visit(1, 1)?;
    Ok(position_read(g).and_then(held))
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
pub(super) fn editable_mention(
    g: &Graph,
    n: NodeId,
) -> Result<(MentionTypes, QuantityTypes), MentionEditError> {
    editable_checked(g, n, &mut |_, _| Ok(()))
}

pub(super) fn editable_checked(
    g: &Graph,
    n: NodeId,
    visit: &mut crate::cycle::selection::Visit<'_>,
) -> Result<(MentionTypes, QuantityTypes), MentionEditError> {
    use crate::cycle::selection::EligibilityError;
    let refusal = |e| match e {
        EligibilityError::Identity(i) => MentionEditError::Refused(i.to_string()),
        EligibilityError::Budget => MentionEditError::Budget,
        other => MentionEditError::Eligibility(other),
    };
    visit(1, 0).map_err(refusal)?;
    let types = mention(g, n)?;
    crate::cycle::identity::current_candidates(g, n, visit).map_err(refusal)?;
    match held_checked(g, n, visit).map_err(refusal)? {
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
    set_value_charged(g, n, v, &mut |_| Ok(()))
}
type Charge<'a> = dyn FnMut(u64) -> Result<(), MentionEditError> + 'a;
pub(super) fn set_value_charged(
    g: &mut Graph,
    n: NodeId,
    v: Value,
    charge: &mut Charge<'_>,
) -> Result<GraphEdit, MentionEditError> {
    editable_mention(g, n)?;
    // a mention that is a Result is refused by the write itself (re-point it instead); for any other, a committed
    // Result computed from it refuses the edit before anything is written
    if crate::cycle::identity::targets(g, n).is_empty() {
        protect_commitment(g, n, charge)?;
    }
    Ok(write_mention_value(g, n, v)?)
}

/// Reasserting the same endpoint also changes the identity revision.
/// Protect this use, never every other mention of its target.
fn protect_commitment(
    g: &Graph,
    n: NodeId,
    charge: &mut Charge<'_>,
) -> Result<(), MentionEditError> {
    let at = crate::cycle::identity::revision(g, n)
        .map_err(|e| MentionEditError::Refused(e.to_string()))?
        .unwrap_or(n);
    match crate::cycle::selection::committed_dependant(g, at, charge)? {
        Some(result) => Err(MentionEditError::Committed { mention: n, result }),
        None => Ok(()),
    }
}

fn write_mention_value(g: &mut Graph, n: NodeId, v: Value) -> Result<GraphEdit, String> {
    use crate::cycle::{apply_writes, GraphWrite, Place};
    use crate::effects::state::names::VERSION_OF;
    let (m, q) = mention(g, n)?;
    if !matches!(v, Value::Int(_) | Value::Rat(_)) {
        return Err(format!("a mention's value must be a number, not {v}"));
    }
    if !crate::cycle::identity::targets(g, n).is_empty() {
        return Err(format!(
            "mention {n} is a Result: re-point its identity instead"
        ));
    }
    let old =
        (g.attr(n, q.value).cloned()).ok_or_else(|| format!("mention {n} without a value"))?;
    // the edit is a new version of the mention (C2, S1-1): the old one keeps its value and every edge, so what was
    // computed from it still reaches the exact value it read, and is no longer current (plan #218, C6). The new
    // version has the old one's attributes and role edges, the new value, and no identity: the Results that explained
    // the old value do not explain the new one. The Token's mention is the new version. All or nothing.
    let mut prov = g
        .provenance(n)
        .cloned()
        .ok_or_else(|| format!("mention {n} without provenance"))?;
    prov.mode = Mode::Intervention;
    let new = || Place::New(0);
    let mut w = vec![GraphWrite::Node {
        kind: NodeKind::Quantity,
        provenance: prov,
    }];
    w.push(GraphWrite::Attr {
        at: new(),
        name: g.types.name(q.value).to_string(),
        value: v.clone(),
    });
    for t in [m.word, m.skip, m.offset] {
        if let Some(a) = g.attr(n, t) {
            w.push(GraphWrite::Attr {
                at: new(),
                name: g.types.name(t).to_string(),
                value: a.clone(),
            });
        }
    }
    // an identified mention was refused above, so it has no identity edge to leave behind
    let version_of = g.types.get(VERSION_OF);
    for e in g.out_edges(n) {
        if Some(e.rel) == version_of {
            continue;
        }
        w.push(GraphWrite::Edge {
            from: new(),
            relation: g.types.name(e.rel).to_string(),
            to: Place::Node(e.dst),
            weight: e.weight,
        });
    }
    let mentions = g.types.name(m.mentions).to_string();
    for token in g.incoming(n, m.mentions) {
        w.push(GraphWrite::RemoveEdges {
            from: Place::Node(token),
            relation: mentions.clone(),
        });
        for e in g.edges(token, m.mentions) {
            let to = if e.dst == n {
                new()
            } else {
                Place::Node(e.dst)
            };
            w.push(GraphWrite::Edge {
                from: Place::Node(token),
                relation: mentions.clone(),
                to,
                weight: e.weight,
            });
        }
    }
    w.push(crate::slots::supersede(Place::Node(n), new()));
    let applied = apply_writes(g, None, &w).map_err(|e| e.to_string())?;
    let version = (applied.nodes.first())
        .map(|x| x.1)
        .ok_or("the mention's new version was not written")?;
    Ok(GraphEdit::MentionValue {
        mention: n,
        version,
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
    use knotrail::walk::{walk, Order, Step};
    let Ok(found) = walk(
        Order::Depth,
        [from],
        |_| Ok::<_, std::convert::Infallible>(()),
        |x| {
            Ok(if x == target {
                Step::Done(())
            } else {
                Step::Into(g.edges(x, derived_from).into_iter().map(|e| e.dst))
            })
        },
    );
    found.is_some()
}

/// Identifies mention `n` with the held Result `to` (committed, or held by a saying: [`crate::cycle::selection::is_held`];
/// replacing the Result it was, if any). Everything is checked before the old identity is removed, so a refused
/// re-point changes nothing. Refused for a node that is not a mention; a target that does not exist, is not a Result
/// or is not held; a Result written after the mention (a
/// mention can only be an earlier Result); a Result derived from the mention itself (a cycle); and past the budget.
pub fn repoint(g: &mut Graph, n: NodeId, to: NodeId) -> Result<GraphEdit, MentionEditError> {
    repoint_charged(
        &mut qlm_wgraph::TypedWrite::direct(g),
        n,
        to,
        &mut |_, _| Ok(()),
        &mut Default::default(),
    )
}
pub(crate) fn repoint_charged(
    g: &mut qlm_wgraph::TypedWrite<'_>,
    n: NodeId,
    to: NodeId,
    charge: &mut dyn FnMut(u64, u64) -> Result<(), MentionEditError>,
    writer: &mut crate::cycle::Physical,
) -> Result<GraphEdit, MentionEditError> {
    if is_slot_mention(g, n) {
        return repoint_slot_mention(g, n, to, charge, writer);
    }
    editable_mention(g, n)?;
    // a held Result that is history (computed from a version an edit has since superseded) is never a mention's identity;
    // the write's own checks refuse any other target first
    if g.kind(to) == Some(NodeKind::Result)
        && crate::cycle::selection::is_held(g, to)
        && !crate::cycle::selection::is_eligible(g, to).map_err(MentionEditError::Eligibility)?
    {
        return Err(MentionEditError::Refused(format!(
            "Result {to} is history: it was computed from a version an edit has since superseded"
        )));
    }
    validate_result_target(g, n, to)?;
    replace_identity(g, n, to, charge, writer)
}

/// Identifies the slot mention `n` (a Token whose identity set holds Entities) with the Entity `to` alone, an
/// intervention replacing its whole set (C3, S2b): the same request as a quantity mention's re-point, with an Entity
/// as its target. The enclosing session rechecks affected bindings before committing the edit.
/// Refused while a read holds the mention, and for a target that is not an Entity; nothing is written then.
fn repoint_slot_mention(
    g: &mut qlm_wgraph::TypedWrite<'_>,
    n: NodeId,
    to: NodeId,
    charge: &mut dyn FnMut(u64, u64) -> Result<(), MentionEditError>,
    writer: &mut crate::cycle::Physical,
) -> Result<GraphEdit, MentionEditError> {
    if let Some(h) = held_by_open_read(g, n) {
        return Err(MentionEditError::Held(h));
    }
    match g.kind(to) {
        Some(NodeKind::Entity) => {}
        other => {
            return Err(MentionEditError::Refused(format!(
            "node {to} is not an Entity (a {other:?}): a slot mention is identified with an Entity"
        )))
        }
    }
    replace_identity(g, n, to, charge, writer)
}

// Slot and quantity edits validate their own target type first. Both
// protect the same dependency closure before making an identity write.
fn replace_identity(
    g: &mut qlm_wgraph::TypedWrite<'_>,
    n: NodeId,
    to: NodeId,
    charge: &mut dyn FnMut(u64, u64) -> Result<(), MentionEditError>,
    writer: &mut crate::cycle::Physical,
) -> Result<GraphEdit, MentionEditError> {
    let prior = g.scratch().0;
    protect_commitment(g, n, &mut |extra| charge(1, prior + extra))?;
    let set = crate::cycle::identity::candidates(g, n)
        .map_err(|e| MentionEditError::Refused(e.to_string()))?;
    let from = match set.as_slice() {
        [one] => Some(one.node),
        _ => None,
    };
    let write = crate::cycle::GraphWrite::Identity {
        mention: crate::cycle::Place::Node(n),
        candidates: vec![(
            crate::cycle::Place::Node(to),
            1.0,
            crate::cycle::IdentityReason::Intervention,
        )],
    };
    crate::cycle::apply_edit(g, &[write], writer, &[], &mut |reads, extra| {
        charge(reads, extra).map_err(|_| crate::cycle::selection::EligibilityError::Budget)
    })
    .map_err(|e| match e {
        crate::cycle::WriteRefusal::Traversal(
            crate::cycle::selection::EligibilityError::Budget,
        ) => MentionEditError::Budget,
        _ => MentionEditError::Refused(e.to_string()),
    })?;
    Ok(GraphEdit::Repoint {
        mention: n,
        from,
        to,
    })
}

/// Whether node `n` is a slot mention: a Token whose identity set is non-empty and all Entities (any other node
/// takes the quantity mention's checks, whose refusals name it).
fn is_slot_mention(g: &Graph, n: NodeId) -> bool {
    g.kind(n) == Some(NodeKind::Token)
        && crate::cycle::identity::candidates(g, n).is_ok_and(|set| {
            !set.is_empty() && set.iter().all(|c| g.kind(c.node) == Some(NodeKind::Entity))
        })
}

fn validate_result_target(g: &Graph, n: NodeId, to: NodeId) -> Result<(), String> {
    let (_, q) = mention(g, n)?;
    let kind = g.kind(to).ok_or_else(|| format!("no node {to}"))?;
    if kind != NodeKind::Result {
        return Err(format!("node {to} is not a Result (a {kind:?})"));
    }
    if !crate::cycle::selection::is_held(g, to) {
        return Err(format!(
            "Result {to} is not held: a mention is identified only with a committed Result or one a saying holds"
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
    Ok(())
}

/// A mention for a caller: its node, the Token that says it, its value (absent only for a malformed mention, which
/// the read refuses) and the Result it is (if any).
#[derive(Clone, Debug, PartialEq)]
pub struct MentionView {
    pub node: NodeId,
    pub token: NodeId,
    pub value: Option<Value>,
    /// The Result the mention is, when its identity is resolved (exactly one).
    pub is: Option<NodeId>,
    /// Every Result the mention may be, with its share of the evidence ([`crate::cycle::identity::resolve`]): one
    /// when resolved, several while its saying holds equal-valued alternatives (D2), none for a mention of stated
    /// text. An identity set the graph cannot read is its typed error, never an empty list.
    pub identities: Result<Vec<(NodeId, f64)>, crate::cycle::identity::IdentityReadError>,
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
                is: match crate::cycle::identity::targets(g, e.dst).as_slice() {
                    [one] => Some(*one),
                    _ => None,
                },
                identities: crate::cycle::identity::resolve(g, e.dst).map(|r| match r {
                    crate::cycle::Resolution::Identified(shares) => shares,
                    crate::cycle::Resolution::Unexamined
                    | crate::cycle::Resolution::Pending { .. } => Vec::new(),
                }),
            });
        }
    }
    out
}

impl<M: std::ops::Deref<Target = crate::Model> + Clone> super::ComposedSession<M> {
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
        let set = crate::cycle::GraphWrite::Identity {
            mention: crate::cycle::Place::Node(b),
            candidates: vec![(
                crate::cycle::Place::Node(r),
                1.0,
                crate::cycle::IdentityReason::Said,
            )],
        };
        crate::cycle::apply_writes(&mut g, None, &[set]).unwrap();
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
    fn holder_replacement_reserves_the_entire_candidate_set_before_resolution() {
        use crate::compose::{
            edit_request::{GraphEditError as E, TokenBounds},
            holder_edit::{replace, HolderRef},
        };
        use crate::cycle::{selection::EligibilityError, GraphWrite, IdentityReason, Place};
        let (mut g, [q, _], _, _) = with_mentions();
        let token = g.token_nodes()[1];
        let mut candidates = Vec::new();
        for _ in 0..7 {
            let entity = g
                .add_node(
                    NodeKind::Entity,
                    qlm_wgraph::Provenance {
                        mode: Mode::Supplied,
                        by: None,
                        op: "test".into(),
                    },
                )
                .unwrap();
            candidates.push((Place::Node(entity), 1., IdentityReason::Asserted));
        }
        crate::cycle::apply_writes(
            &mut g,
            None,
            &[GraphWrite::Identity {
                mention: Place::Node(token),
                candidates,
            }],
        )
        .unwrap();
        let run = |max_read, max_held, stop| {
            let mut trial = g.clone();
            let (mut read, mut peak, mut calls) = (0, 0, 0);
            let result = replace(
                &mut trial,
                q,
                vec![HolderRef::Existing(token)],
                TokenBounds {
                    end: 10,
                    spelled: None,
                    open_from: 0,
                },
                false,
                &mut |n, h| {
                    calls += 1;
                    if calls == stop {
                        return Err(EligibilityError::Cancelled);
                    }
                    if read + n > max_read || h > max_held {
                        return Err(EligibilityError::Budget);
                    }
                    read += n;
                    peak = peak.max(h);
                    Ok(())
                },
            );
            if result.is_err() {
                assert_eq!(trial.first_difference(&g, &|_| false), None);
                assert_eq!(trial.mutation_revision(), g.mutation_revision());
            }
            (result, read, peak, calls)
        };
        let (ok, reads, held, calls) = run(u64::MAX, u64::MAX, 0);
        ok.unwrap();
        assert!(reads >= 14 && held >= 7 * 7 + 7);
        run(reads, held, 0).0.unwrap();
        for (r, h) in [(reads - 1, held), (reads, held - 1)] {
            assert_eq!(run(r, h, 0).0, Err(E::Mention(MentionEditError::Budget)));
        }
        for stop in 1..=calls {
            assert_eq!(run(reads, held, stop).0, Err(E::Cancelled));
        }
    }
    #[test]
    fn no_read_holds_nothing() {
        let (g, [a, b], _, _) = with_mentions();
        assert_eq!(
            (held_by_open_read(&g, a), held_by_open_read(&g, b)),
            (None, None)
        );
    }

    /// An active offer holds only the mentions it read. A shared Result alone
    /// cannot identify the use. Removing the offer releases both mentions.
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
            None,
            "another use of the same arithmetic"
        );
        crate::cycle::apply_writes(
            &mut g,
            None,
            &[crate::cycle::GraphWrite::Edge {
                from: crate::cycle::Place::Node(goal),
                relation: crate::cycle::selection::names::DERIVED_FROM.into(),
                to: crate::cycle::Place::Node(b),
                weight: 1.,
            }],
        )
        .unwrap();
        assert_eq!(
            held_by_open_read(&g, b),
            Some(HeldByOpenRead { mention: b, by }),
            "through the offer’s explicit use"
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
}
