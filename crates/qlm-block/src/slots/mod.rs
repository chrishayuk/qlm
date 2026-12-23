//! **Slots.** A per-document associative memory: keys (tokens) with slots, each slot holding
//! the latest value written to it and the time of the write.
//!
//! - **Store** ([`SlotMemory`]): key -> {slot -> (value, time)}, held in a working graph as Entity
//!   nodes and **version nodes** ([`versions`]): a write adds a version of the slot and moves the slot to it,
//!   keeping the earlier versions (an update, not an overwrite). The caller declares how many live versions a
//!   slot keeps; the oldest unpinned one is retired to make room.
//! - **Transition** ([`SlotMemory::commit`]): one tick of the clock. The subject's slots get every
//!   value token of a span, each in its slot class `slot_of[value]`; every addressable value in
//!   the span gets the subject written back into slot `slot_of[subject]` (the reverse link).
//! - **Read** ([`SlotMemory::weights`]): focus keys address their slots. A value at age a (clock
//!   ticks since the key's newest write) gets weight recency^a (1 with recency 0). Values that
//!   are themselves keys (addressable by data, or present in the store) are read again, a
//!   successive read: their values get weight rho · (first weight) · recency^(age in the second
//!   key). Weights combine by maximum; the focus keys themselves and caller-excluded values are
//!   removed.
//!
//! Which tokens are values, which are addressable and which slot each belongs to are data
//! ([`SlotConfig`]). The memory does not decide what a subject or a focus is: the caller
//! supplies them (the reference's entity heuristics, question routing and label rules stay in
//! the research layer). [`SlotSession`] runs the memory along a document and composes its read
//! with a model's distribution ([`ReadTables`]).
//!
//! Reference: `q-lm-arch/v6/state.py` (`_StS._commit`, `_StS._weights`, `_StS._mix`,
//! `_StS._post`).

pub mod read;
pub(crate) mod referents;
pub mod support;
pub use support::{read_support, ReadSupport, SLOT_SUPPORT, SUPPORT_VALUE, SUPPORT_VIA};
mod retention;
pub(crate) use retention::Pins;
pub use retention::{RetirementReason, SlotWriteError, Visibility};
pub mod deferred;
pub mod versions;
pub use versions::{
    commit_binding, current_of, declare_relations, history, is_current, is_version, not_current,
    relation as version_relation, supersede, value as version_value, Binding, Declared,
    NotCurrentCause, RelationKey, VersionError, VersionValue, VERSION_EDGES,
};
mod session;

pub use read::ReadTables;
pub use session::SlotSession;

use crate::cycle::construct::{labelled, IdentityPolicy};
use crate::cycle::identity::PendingRole;
use crate::cycle::{apply_writes, GraphWrite, Place, ENTITY_WORD};
use crate::select::{finite_nonneg, hop_weight, Decay};
use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{shared_graph, Graph, Mode, NodeKind, Provenance, SharedGraph, StateBudgets};
use referents::Referred;
use std::collections::BTreeMap;

/// The memory's data and read parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotConfig {
    /// Slot class of every token.
    pub slot_of: Vec<u32>,
    /// Tokens that can be written as values.
    pub value: Vec<bool>,
    /// Tokens addressable as keys by data (they get reverse links and successive reads).
    pub addressable: Vec<bool>,
    /// Age decay of a read: weight recency^age; 0 turns decay off (every value weight 1).
    pub recency: f64,
    /// Weight of the successive read (values of values); 0 turns it off.
    pub rho: f64,
    /// Read the previous span's focus when the current one is empty.
    pub carry: bool,
    /// Values already read and emitted in the current span are not read again until it ends.
    pub consume: bool,
}

impl SlotConfig {
    /// The relations this configuration declares: one slot relation per class its tokens carry (model data).
    pub fn declared(&self) -> versions::Declared {
        versions::Declared::SlotClasses(self.slot_of.iter().max().map_or(0, |&c| c + 1))
    }

    pub fn check(&self) -> Result<(), String> {
        let n = self.slot_of.len();
        if n == 0 {
            return Err("an empty vocabulary".into());
        }
        if self.value.len() != n || self.addressable.len() != n {
            return Err(format!(
                "slot_of, value and addressable cover {n}, {} and {} tokens",
                self.value.len(),
                self.addressable.len()
            ));
        }
        finite_nonneg(self.recency, "recency")?;
        finite_nonneg(self.rho, "rho")?;
        Ok(())
    }
    /// The read's age decay ([`Decay::PerStep`]; recency 0 is [`Decay::Off`]).
    pub fn decay(&self) -> Decay {
        if self.recency > 0.0 {
            Decay::PerStep(self.recency)
        } else {
            Decay::Off
        }
    }
    pub(crate) fn is(&self, mask: &[bool], t: u32) -> bool {
        mask.get(t as usize).copied().unwrap_or(false)
    }
}

/// A slot's content: the latest value and the clock time of its write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fact {
    pub value: u32,
    pub time: u64,
}

/// Identity retained until the caller has chosen the observable projection.
/// Weight is the existing maximum over paths to this specific node.
#[derive(Clone, Debug)]
pub(crate) struct Offer {
    pub(crate) node: NodeId,
    pub(crate) word: u32,
    pub(crate) weight: f64,
}

/// Only the strongest node marginal per word reaches the word distribution.
/// Resolved walks arrive ranked, marginalised offers arrive in node order.
/// The graph retains both witnesses for settlement and later edits.
pub(crate) fn project(offers: Vec<Offer>) -> Vec<(u32, f64)> {
    let mut out: Vec<_> = offers.into_iter().map(|o| (o.word, o.weight)).collect();
    out.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
    out.dedup_by_key(|x| x.0);
    out
}

/// key -> {slot -> fact}, with the write clock, held in a working graph: every key or value token
/// is an Entity node (exact attribute `token`), and a slot is an edge `slot/<class>` from the key's
/// node to its newest version node ([`versions`]), which holds the value and the clock tick of the write as its
/// revision. A key is in the memory when its node has a slot holding a value. Each slot keeps at most
/// `max_versions` live versions (declared; refused at 0).
///
/// The graph is a [`SharedGraph`]: in a composed session it is the document's working graph
/// ([`SlotMemory::on`]), shared with every other mechanism of the document; on its own
/// ([`SlotMemory::new`]) it is a fresh graph. Cloning copies the graph (the clone is detached).
pub struct SlotMemory {
    g: SharedGraph,
    time: u64,
    max_versions: u32,
    identity: IdentityPolicy,
}

/// The mentions of a span being observed: the Token of each span word, and the subject's Token (in the span, or the
/// last subject's).
pub(crate) struct Mentions<'a> {
    pub span: &'a [NodeId],
    pub subject: NodeId,
}

impl Clone for SlotMemory {
    fn clone(&self) -> Self {
        SlotMemory {
            g: std::rc::Rc::new(std::cell::RefCell::new(self.g.borrow().clone())),
            time: self.time,
            max_versions: self.max_versions,
            identity: self.identity,
        }
    }
}

impl std::fmt::Debug for SlotMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotMemory")
            .field("time", &self.time)
            .field("entries", &self.entries())
            .finish()
    }
}

impl PartialEq for SlotMemory {
    fn eq(&self, o: &Self) -> bool {
        self.time == o.time && self.entries() == o.entries()
    }
}

/// The slot relation of a class, and back (a slot edge's relation is named `slot/<class>`).
pub(crate) fn relation(class: u32) -> String {
    format!("{SLOT_PREFIX}{class}")
}

/// The family of the slot relations (`slot/<class>`).
pub const SLOT_PREFIX: &str = "slot/";

/// The provenance op of the nodes a slot transition writes (its Entities and versions).
pub const TRANSITION: &str = "slot";

/// The memory as it stands on a graph, read only: every read of the memory is one of these, so a reader holding
/// the graph (an operator of the cycle) and the [`SlotMemory`] handle read the same thing. It keeps nothing.
#[derive(Clone, Copy)]
pub struct SlotView<'a> {
    g: &'a Graph,
}

// Scratch for one immutable read. Only a version's validity and endpoint
// are invariant across assignments. Starts, paths, exclusions and support
// must still be evaluated for each assignment, in their original order.
#[derive(Default)]
struct CheckedHeads {
    targets: BTreeMap<NodeId, Option<NodeId>>,
    stale: std::collections::BTreeSet<NodeId>,
}

impl<'a> SlotView<'a> {
    pub fn of(g: &'a Graph) -> Self {
        SlotView { g }
    }
    fn word(&self, n: NodeId) -> Option<u32> {
        match self.g.attr(n, self.g.types.get(ENTITY_WORD)?) {
            Some(Value::Int(i)) => num_traits::ToPrimitive::to_u32(i),
            _ => None,
        }
    }
    // Historical inspection still reads the original version. A current
    // walk excludes a stale head before ranking any path through it.
    fn live_value(
        &self,
        v: NodeId,
        stale: Option<&mut std::collections::BTreeSet<NodeId>>,
    ) -> Result<Option<(NodeId, u64)>, SlotWriteError> {
        let held = self.held(v)?;
        if held.is_some()
            && !crate::cycle::selection::is_eligible(self.g, v)
                .map_err(SlotWriteError::Eligibility)?
        {
            if let Some(skipped) = stale {
                skipped.insert(v);
            }
            return Ok(None);
        }
        Ok(held)
    }

    /// A node's slots that hold a value: the value and revision of each slot's newest version (a slot whose newest
    /// version was retired holds none). A slot edge that does not lead to a well-formed version, or a value that is
    /// not a labelled Entity, is refused: a malformed memory is never read as an empty one.
    fn slots_of(&self, n: NodeId) -> Result<BTreeMap<u32, Fact>, SlotWriteError> {
        let mut out = BTreeMap::new();
        for (class, e) in qlm_wgraph::policies::numbered_edges(self.g, n, SLOT_PREFIX) {
            if let Some((target, time)) = self.live_value(e.dst, None)? {
                let value = self.word(target).ok_or(SlotWriteError::NotEntity(target))?;
                out.insert(class, Fact { value, time });
            }
        }
        Ok(out)
    }

    /// The relation a version continues along to its value (none before any version was written).
    /// The relation a slot hop goes through (a version's `value_of`) and its clock (`revision`): none before the
    /// graph's first version (no slot can then hold a value); one without the other is refused.
    pub(crate) fn version_types(&self) -> Result<Option<[qlm_wgraph::basics::TypeId; 2]>, String> {
        let t = |name| self.g.types.get(name);
        match (t(versions::names::VALUE_OF), t(versions::names::REVISION)) {
            (Some(v), Some(r)) => Ok(Some([v, r])),
            (None, None) => Ok(None),
            _ => Err("slot versions without both their value and revision relations".into()),
        }
    }
    /// Whether the Entity of `key` holds a value in any slot (refused for a malformed memory, see
    /// [`SlotView::slots`]). Word-keyed: the comparison reads it (S2 replaces it with an identity read).
    pub fn contains(&self, key: u32) -> Result<bool, SlotWriteError> {
        match self.referent(key)? {
            Some(n) => Ok(!self.slots_of(n)?.is_empty()),
            None => Ok(false),
        }
    }

    /// Whether any Entity of `key` has a slot edge: structure only. Focus discovery neither projects nor validates
    /// a target; the checked read that follows refuses a malformed slot.
    pub(crate) fn has_source(&self, key: u32) -> bool {
        (self.candidates(key).into_iter())
            .any(|n| !qlm_wgraph::policies::numbered_edges(self.g, n, SLOT_PREFIX).is_empty())
    }
    /// One-hop comparison candidates. A comparison asks for the newest
    /// matching value. If several classes point to one value only the newest
    /// time for that value can win. Keep the node identity until after the walk.
    pub(crate) fn timed_values(&self, key: u32) -> Result<Vec<(u32, u64)>, SlotWriteError> {
        let Some(start) = self.referent(key)? else {
            return Ok(vec![]);
        };
        // the newest revision per value node, over the start's current slots
        let mut newest: BTreeMap<NodeId, u64> = BTreeMap::new();
        for (_, e) in qlm_wgraph::policies::numbered_edges(self.g, start, SLOT_PREFIX) {
            if let Some((target, t)) = self.live_value(e.dst, None)? {
                let at = newest.entry(target).or_insert(t);
                *at = (*at).max(t);
            }
        }
        (newest.into_iter())
            .map(|(dst, t)| Ok((self.word(dst).ok_or(SlotWriteError::NotEntity(dst))?, t)))
            .collect()
    }

    /// Refuses a walk from `starts` over a malformed memory: every slot edge it can traverse (out of a start, and with
    /// a second hop out of each value a start holds) must lead to a well-formed version node. The walk's hop goes
    /// through a version's `value_of`, so without this check a slot edge to anything else would be passed over as
    /// if empty.
    fn check_heads(
        &self,
        starts: &[NodeId],
        cfg: &SlotConfig,
        checked: &mut CheckedHeads,
    ) -> Result<(), String> {
        use std::collections::btree_map::Entry;
        let mut heads =
            |n: NodeId, mut visit: Option<&mut Vec<NodeId>>| -> Result<(), SlotWriteError> {
                for (_, e) in qlm_wgraph::policies::numbered_edges(self.g, n, SLOT_PREFIX) {
                    let target = match checked.targets.entry(e.dst) {
                        Entry::Occupied(entry) => *entry.get(),
                        Entry::Vacant(entry) => *entry.insert(
                            self.live_value(e.dst, Some(&mut checked.stale))?
                                .map(|(node, _)| node),
                        ),
                    };
                    if let (Some(out), Some(node)) = (&mut visit, target) {
                        out.push(node);
                    }
                }
                Ok(())
            };
        let mut values = Vec::new();
        for &s in starts {
            heads(s, (cfg.rho > 0.).then_some(&mut values)).map_err(String::from)?;
            for v in values.drain(..) {
                heads(v, None).map_err(String::from)?;
            }
        }
        Ok(())
    }

    /// The slots of `key` that hold a value (None if none does); refused for a malformed memory.
    pub fn slots(&self, key: u32) -> Result<Option<BTreeMap<u32, Fact>>, SlotWriteError> {
        let Some(n) = self.referent(key)? else {
            return Ok(None);
        };
        let s = self.slots_of(n)?;
        Ok((!s.is_empty()).then_some(s))
    }
    /// Every key and its slots, in key order; refused for a malformed memory.
    pub fn entries(&self) -> Result<Vec<(u32, BTreeMap<u32, Fact>)>, SlotWriteError> {
        let mut keys = Vec::new();
        for n in self.g.nodes_of(NodeKind::Entity) {
            let Some(k) = self.word(n) else { continue };
            let s = self.slots_of(n)?;
            if !s.is_empty() {
                keys.push((k, s));
            }
        }
        keys.sort_unstable_by_key(|(k, _)| *k);
        Ok(keys)
    }

    /// The graph writes of one transition at clock tick `t` (see [`SlotMemory::commit`]), in the order written:
    /// for each (key, slot class, value), the two Entity nodes are ensured and, for the last value of each slot, a
    /// new version written, keeping at most `max_versions` live versions per slot.
    pub fn transition(
        &self,
        subject: u32,
        span: &[u32],
        cfg: &SlotConfig,
        t: u64,
        (max_versions, identity): (u32, &IdentityPolicy),
    ) -> Result<Vec<GraphWrite>, SlotWriteError> {
        self.plan_transition(
            subject,
            span,
            cfg,
            t,
            (max_versions, &Pins::default(), identity),
            None,
        )
    }

    /// As [`SlotView::transition`], with the dependencies of the observation being planned (`limit.1`, which the
    /// budget never retires) and the observation: its Token and the mentions of the span (`observed`: None outside a
    /// push). Each key and value mention gets its identity set in the same list.
    pub(crate) fn plan_transition(
        &self,
        subject: u32,
        span: &[u32],
        cfg: &SlotConfig,
        t: u64,
        limit: (u32, &Pins, &IdentityPolicy),
        observed: Option<(Place, &Mentions<'_>)>,
    ) -> Result<Vec<GraphWrite>, SlotWriteError> {
        let observed_at = observed.as_ref().map(|o| o.0.clone());
        let mentions = observed.as_ref().map(|o| o.1);
        if let Some(m) = mentions {
            if m.span.len() != span.len() {
                return Err("slot transition: a mention per span word"
                    .to_string()
                    .into());
            }
        }
        let n = cfg.slot_of.len();
        if subject as usize >= n {
            return Err(format!("subject {subject} outside the vocabulary 0..{n}").into());
        }
        // (key, slot class, value), in the order written, with the span position of each word's mention (None: the
        // subject's)
        let mut writes = Vec::new();
        let mut linked = Vec::new();
        for (j, &w) in span.iter().enumerate() {
            if w == subject || !cfg.is(&cfg.value, w) {
                continue;
            }
            writes.push(((subject, None), cfg.slot_of[w as usize], (w, Some(j))));
            if cfg.is(&cfg.addressable, w) {
                linked.push((w, Some(j)));
            }
        }
        let back = cfg.slot_of[subject as usize];
        writes.extend(linked.into_iter().map(|o| (o, back, (subject, None))));
        let mention = |at: Option<usize>| -> Option<Place> {
            let m = mentions?;
            Some(Place::Node(match at {
                Some(j) => m.span[j],
                None => m.subject,
            }))
        };
        let observed_prov = Provenance {
            mode: Mode::Observed,
            by: None,
            op: TRANSITION.into(),
        };
        let (max, pins, identity) = limit;
        let mut referents = referents::Referents::new(self.g, identity);
        let mut list = Vec::with_capacity(3 * writes.len());
        let mut waiting: Vec<NodeId> = Vec::new();
        let mut resolved = Vec::new();
        let mut last = BTreeMap::new();
        // Multiple assignments to the same slot of the *same occurrence*
        // settle to the final value in this span. Never equate two holder
        // mentions by label. Each has independent reverse dependencies.
        let mut final_use = BTreeMap::new();
        for (i, &(holder, class, _)) in writes.iter().enumerate() {
            final_use.insert((holder, class), i);
        }
        for (i, ((key, key_at), class, (value, value_at))) in writes.into_iter().enumerate() {
            // Entities in allocation order, even for non-final values: each mention's referent from its identity set
            let holder = referents.of(&mut list, key, mention(key_at), &observed_prov)?;
            let target = referents.of(&mut list, value, mention(value_at), &observed_prov)?;
            if final_use[&((key, key_at), class)] != i {
                continue;
            }
            let (holder, target) = match (holder, target) {
                (Referred::One(h), Referred::One(t)) => (h, t),
                // a binding never takes a share: it waits on each of its unresolved mentions (holder's, target's or
                // both), each in its own Sentence, so resolving any of them wakes it
                (holder, target) => {
                    let (Some(h), Some(v), Some(at)) =
                        (mention(key_at), mention(value_at), observed_at.clone())
                    else {
                        return Err(SlotWriteError::Unscoped {
                            word: if holder == Referred::Several {
                                key
                            } else {
                                value
                            },
                        });
                    };
                    deferred::request(&mut list, h, v, at, class, t);
                    let unresolved = [(holder, key, key_at), (target, value, value_at)];
                    for (r, word, at) in unresolved {
                        if r != Referred::Several {
                            continue;
                        }
                        let Some(Place::Node(m)) = mention(at) else {
                            return Err(SlotWriteError::Unscoped { word });
                        };
                        if !waiting.contains(&m) && !self.waits(m, PendingRole::Binding)? {
                            let scope =
                                (self.sentence_of(m)).ok_or(SlotWriteError::Unscoped { word })?;
                            list.push(GraphWrite::Pending {
                                at: Place::Node(m),
                                scope: Place::Node(scope),
                                role: PendingRole::Binding,
                            });
                            waiting.push(m);
                        }
                    }
                    continue;
                }
            };
            // A word is not a holder. Keep every unresolved occurrence
            // above and settle only the final write per actual entity.
            last.insert((holder.clone(), class), resolved.len());
            resolved.push((holder, class, target, mention(key_at), mention(value_at)));
        }
        for (i, (holder, class, target, h, v)) in resolved.into_iter().enumerate() {
            // The last observation wins the slot, but every directed
            // occurrence must remain independently addressable. A later
            // repoint can separate two holders that share an Entity now.
            let request = match (h, v, observed_at.clone()) {
                (Some(h), Some(v), Some(at)) => Some((
                    deferred::request(&mut list, h.clone(), v.clone(), at, class, t),
                    [h, v],
                )),
                _ => None,
            };
            if last[&(holder.clone(), class)] == i {
                let new = versions::nodes_added(&list);
                let existing = match holder {
                    Place::Node(n) => Some(n),
                    _ => None,
                };
                list.extend(self.plan_binding(
                    holder,
                    existing,
                    class,
                    target,
                    versions::Retain::Span {
                        max: max as usize,
                        pins,
                        restate: &[],
                    },
                    versions::BindingWrite {
                        revision: t,
                        new,
                        observed_at: observed_at.clone(),
                        provenance: Provenance {
                            mode: Mode::Observed,
                            by: None,
                            op: TRANSITION.into(),
                        },
                    },
                )?);
                if let Some((op, roles)) = request {
                    deferred::effect(&mut list, op, new, roles);
                }
            }
        }
        Ok(list)
    }

    /// Read weights of the values addressed by `focus` (see the module docs), sorted by value, over at most
    /// `max_assignments` identity assignments ([`support`]). Excluded values are removed. Empty for no match or an
    /// invalid address (as for Address).
    pub fn weights(
        &self,
        focus: &[u32],
        cfg: &SlotConfig,
        exclude: &[u32],
        max_assignments: usize,
    ) -> Vec<(u32, f64)> {
        self.checked_weights(focus, cfg, exclude, max_assignments)
            .unwrap_or_default()
    }

    /// Whether `node` already waits for `role`.
    fn waits(&self, node: NodeId, role: PendingRole) -> Result<bool, SlotWriteError> {
        Ok((crate::cycle::identity::pending(self.g, node)
            .map_err(|e| SlotWriteError::from(e.to_string()))?)
        .iter()
        .any(|p| p.0 == role))
    }

    /// The Sentence a Token belongs to: the newest Sentence node before it (a sentence's node is written before its
    /// first Token). None on a graph without sentences (the pure memory).
    fn sentence_of(&self, token: NodeId) -> Option<NodeId> {
        (0..token)
            .rev()
            .find(|&n| self.g.kind(n) == Some(NodeKind::Sentence))
    }

    /// Every in-scope Entity matching a display word ([`labelled`]). A label alone never
    /// chooses among namesakes. No new graph nodes are allocated on a miss.
    pub fn candidates(&self, word: u32) -> Vec<NodeId> {
        labelled(self.g, word)
    }

    /// The one Entity a word-keyed read of `word` reads (S2a): none, the single Entity its label names, or a refusal
    /// when several carry it ([`SlotWriteError::Ambiguous`]); never a pick among namesakes.
    pub fn referent(&self, word: u32) -> Result<Option<NodeId>, SlotWriteError> {
        match labelled(self.g, word).as_slice() {
            [] => Ok(None),
            [n] => Ok(Some(*n)),
            many => Err(SlotWriteError::Ambiguous {
                word,
                candidates: many.len(),
            }),
        }
    }

    /// The slot read's walk: each hop follows a slot edge to its version and on to the value, scored by the
    /// version's revision. `through`: [`SlotView::through`]. Refused when versions exist without a revision type.
    pub(crate) fn walk<'b>(
        &self,
        starts: &'b [NodeId],
        excluded: &'b [NodeId],
        cfg: &SlotConfig,
        types: &'b [qlm_wgraph::basics::TypeId; 2],
        stale: &'b std::collections::BTreeSet<NodeId>,
    ) -> qlm_wgraph::policies::Walk<'b> {
        use qlm_wgraph::policies::{Combine, EdgeScore, Relations, Walk};
        let [value_of, clock] = types;
        Walk {
            starts,
            exclude: excluded,
            second: (cfg.rho > 0.).then(|| hop_weight(cfg.rho, 1)),
            combine: Combine::Max,
            relations: Relations::NumberedExcept(SLOT_PREFIX, stale),
            through: Some(Relations::Only(std::slice::from_ref(value_of))),
            scoring: EdgeScore::Recency {
                decay: cfg.decay(),
                clock: *clock,
            },
        }
    }

    /// Bind a particular entity as the source of an ordinary slot read.
    /// Keep the edges, intermediates and weights before token projection.
    /// For ambiguous focus call separately per candidate. Never cross-exclude
    /// namesakes merely because they share a display word.
    pub fn paths_from(
        &self,
        source: NodeId,
        cfg: &SlotConfig,
        exclude: &[NodeId],
        budget: usize,
    ) -> Result<Vec<qlm_wgraph::policies::WalkPath<'a>>, String> {
        if self.g.kind(source) != Some(NodeKind::Entity) {
            return Err("slot focus must be an entity".into());
        }
        cfg.check()?;
        let mut excluded = vec![source];
        excluded.extend_from_slice(exclude);
        let mut checked = CheckedHeads::default();
        self.check_heads(&[source], cfg, &mut checked)?;
        let Some(types) = self.version_types()? else {
            return Ok(Vec::new());
        };
        self.walk(&[source], &excluded, cfg, &types, &checked.stale)
            .paths(self.g, budget)
            .map_err(|e| format!("slot address: {e:?}"))
    }

    fn checked_weights(
        &self,
        focus: &[u32],
        cfg: &SlotConfig,
        exclude: &[u32],
        max_assignments: usize,
    ) -> Result<Vec<(u32, f64)>, String> {
        self.offers(focus, cfg, exclude, max_assignments)
            .map(project)
    }

    /// The scope of a read of `focus` excluding `exclude` ([`support::read_scope`]): its identity assignments, at most
    /// `max_assignments`.
    pub(crate) fn read_scope(
        &self,
        focus: &[u32],
        exclude: &[u32],
        max_assignments: usize,
    ) -> Result<support::ReadScope, SlotWriteError> {
        support::read_scope(self.g, focus, exclude, max_assignments)
    }

    /// Common address step for word prediction and settlement: the marginal over the read's identity assignments,
    /// `Σ_a P(a) · offer_a` per value node ([`support`]). One assignment (every resolved read) is its own offers,
    /// unchanged. Preserve every distinct destination until the read explicitly requests word weights.
    pub(crate) fn offers(
        &self,
        focus: &[u32],
        cfg: &SlotConfig,
        exclude: &[u32],
        max_assignments: usize,
    ) -> Result<Vec<Offer>, String> {
        let scope = self.read_scope(focus, exclude, max_assignments)?;
        let per = self.assignment_offers(&scope, cfg, None, |_, _, _| {})?;
        Ok(marginal(&scope, per))
    }

    /// One visit per assignment. Only settlement requests support.
    /// Keep planned writes local until every assignment succeeds. As
    /// before, malformed addresses take priority over support errors.
    pub(crate) fn assignment_offers(
        &self,
        scope: &support::ReadScope,
        cfg: &SlotConfig,
        word: Option<u32>,
        mut record: impl FnMut(&support::Assignment, &[Offer], Pins),
    ) -> Result<Vec<Vec<Offer>>, String> {
        let mut rows = Vec::with_capacity(scope.assignments.len());
        let mut failure = None;
        let mut checked = CheckedHeads::default();
        for a in &scope.assignments {
            if a.starts.is_empty() {
                rows.push(vec![]);
                continue;
            }
            self.check_heads(&a.starts, cfg, &mut checked)?;
            let Some(types) = self.version_types()? else {
                rows.push(vec![]);
                continue;
            };
            let excluded = scope.excluded(a);
            let walk = self.walk(&a.starts, &excluded, cfg, &types, &checked.stale);
            let (ranked, pins) = walk
                .scores_with(self.g, Pins::default(), |pins, path| {
                    if let Some(word) = word {
                        if failure.is_none() && self.word(path.destination()) == Some(word) {
                            failure = pins
                                .record(self.g, path, cfg.slot_of.len(), scope.marginalises())
                                .err();
                        }
                    }
                    Ok(())
                })
                .map_err(|e| format!("slot address: {e:?}"))?;
            let row = self.checked_offers(cfg, ranked)?;
            if failure.is_none() && !pins.0.is_empty() {
                record(a, &row, pins);
            }
            rows.push(row);
        }
        match failure {
            Some(e) => Err(format!("slot dependency paths: {e:?}")),
            None => Ok(rows),
        }
    }

    fn checked_offers(
        &self,
        cfg: &SlotConfig,
        ranked: Vec<(NodeId, f64)>,
    ) -> Result<Vec<Offer>, String> {
        // The graph bounds traversal. The declared vocabulary width bounds
        // the retained offer row and hence the worst-case settlement fan-out.
        if ranked.len() > cfg.slot_of.len() {
            return Err("slot offer width exceeded".into());
        }
        ranked
            .into_iter()
            .map(|(node, weight)| {
                if self.g.kind(node) != Some(NodeKind::Entity) {
                    return Err("slot target is not an entity".to_string());
                }
                let word = self
                    .word(node)
                    .filter(|&w| (w as usize) < cfg.slot_of.len())
                    .ok_or("missing or invalid slot value")?;
                Ok(Offer { node, word, weight })
            })
            .collect()
    }
}

/// The read's offers: one assignment's own (the resolved read, bit for bit), or each value node at
/// `Σ_a P(a) · offer_a(v)` in node order.
pub(crate) fn marginal(scope: &support::ReadScope, mut per: Vec<Vec<Offer>>) -> Vec<Offer> {
    if per.len() == 1 && scope.assignments[0].p == 1.0 {
        return per.swap_remove(0);
    }
    let mut sum: BTreeMap<NodeId, (u32, f64)> = BTreeMap::new();
    for (a, offers) in scope.assignments.iter().zip(per) {
        for o in offers {
            let at = sum.entry(o.node).or_insert((o.word, 0.0));
            at.1 += a.p * o.weight;
        }
    }
    (sum.into_iter())
        .map(|(node, (word, weight))| Offer { node, word, weight })
        .collect()
}

impl SlotMemory {
    /// An empty memory in a fresh graph that holds at most `budgets.max_nodes` nodes and
    /// `budgets.max_edges` edges per node, keeping at most `max_versions` live versions per slot; a write beyond
    /// them is refused.
    pub fn new(
        budgets: StateBudgets,
        max_versions: u32,
        identity: IdentityPolicy,
        declared: versions::Declared,
    ) -> Self {
        Self::on(shared_graph(budgets), max_versions, identity, declared)
    }
    /// An empty memory in the working graph `g` (its budgets bound the memory's writes), keeping at most
    /// `max_versions` live versions per slot, constructing each key's and value's referent under `identity`, over the
    /// slot relations `declared` (interned here; a write of any other class is refused, [`SlotWriteError::Undeclared`]).
    pub fn on(
        g: SharedGraph,
        max_versions: u32,
        identity: IdentityPolicy,
        declared: versions::Declared,
    ) -> Self {
        versions::declare_relations(&mut g.borrow_mut(), &[declared]);
        SlotMemory {
            g,
            time: 0,
            max_versions,
            identity,
        }
    }
    /// The live versions each slot keeps.
    pub fn max_versions(&self) -> u32 {
        self.max_versions
    }
    /// The working graph holding the memory.
    pub fn graph(&self) -> std::cell::Ref<'_, Graph> {
        self.g.borrow()
    }
    /// Clock ticks so far (one per committed transition).
    pub fn time(&self) -> u64 {
        self.time
    }
    /// See [`SlotView::contains`].
    pub fn contains(&self, key: u32) -> Result<bool, SlotWriteError> {
        SlotView::of(&self.g.borrow()).contains(key)
    }
    /// See [`SlotView::slots`].
    pub fn slots(&self, key: u32) -> Result<Option<BTreeMap<u32, Fact>>, SlotWriteError> {
        SlotView::of(&self.g.borrow()).slots(key)
    }
    /// See [`SlotView::entries`].
    pub fn entries(&self) -> Result<Vec<(u32, BTreeMap<u32, Fact>)>, SlotWriteError> {
        SlotView::of(&self.g.borrow()).entries()
    }

    /// One transition: tick the clock, write every value token of `span` (except the subject;
    /// later tokens of a slot overwrite earlier ones) into the subject's slots, then write the
    /// subject back into each addressable value's slot `slot_of[subject]`. Tokens outside the
    /// configuration are not values.
    ///
    /// The writes are a graph-write list ([`SlotView::transition`]) applied by the shared routine
    /// ([`crate::cycle::apply_writes`]): all or nothing, so a refused transition leaves the graph, the slots,
    /// their times and the clock as they were. A slot write is a new version of the slot; at the version bound the
    /// slot's oldest version is retired (the memory holds no dependencies of its own).
    pub fn commit(
        &mut self,
        subject: u32,
        span: &[u32],
        cfg: &SlotConfig,
    ) -> Result<(), SlotWriteError> {
        let mut g = self.g.borrow_mut();
        let list = SlotView::of(&g).transition(
            subject,
            span,
            cfg,
            self.time + 1,
            (self.max_versions, &self.identity),
        )?;
        apply_writes(&mut g, None, &list)?;
        self.time += 1;
        Ok(())
    }

    /// Read weights of the values addressed by `focus` ([`SlotView::weights`]), under the memory's declared
    /// assignment limit.
    pub fn weights(&self, focus: &[u32], cfg: &SlotConfig, exclude: &[u32]) -> Vec<(u32, f64)> {
        SlotView::of(&self.g.borrow()).weights(focus, cfg, exclude, self.identity.max_assignments)
    }
}

#[cfg(test)]
mod projection_tests;
