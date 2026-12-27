//! **Slots.** A per-document associative memory: keys (tokens) with slots, each slot holding
//! the latest value written to it and the time of the write.
//!
//! - **Store** ([`SlotView`]): key -> {slot -> (value, time)}, held in a working graph as Entity
//!   nodes and **version nodes** ([`versions`]): a write adds a version of the slot and moves the slot to it,
//!   keeping the earlier versions (an update, not an overwrite). The caller declares how many live versions a
//!   slot keeps; the oldest unpinned one is retired to make room.
//! - **Transition** ([`SlotView::transition`]): one tick of the clock. The subject's slots get every
//!   value token of a span, each in its slot class `slot_of[value]`; every addressable value in
//!   the span gets the subject written back into slot `slot_of[subject]` (the reverse link).
//! - **Read** ([`SlotView::weights`]): focus keys address their slots. A value at age a (clock
//!   ticks since the key's newest write) gets weight recency^a (1 with recency 0). Values that
//!   are themselves keys (addressable by data, or present in the store) are read again, a
//!   successive read: their values get weight rho · (first weight) · recency^(age in the second
//!   key). Weights combine by maximum; the focus keys themselves and caller-excluded values are
//!   removed.
//!
//! Which tokens are values, which are addressable and which slot each belongs to are data
//! ([`SlotConfig`]). The memory does not decide what a subject or a focus is: the caller
//! supplies them (the reference's entity heuristics, question routing and label rules stay in
//! the research layer). The composed cycle reads these relationships through [`SlotView`].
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

pub(crate) mod resolved;
pub use read::{Columns, ReadTables};
pub use resolved::ResolvedRead;

use crate::cycle::construct::{labelled, IdentityPolicy};
use crate::cycle::identity::PendingRole;
use crate::cycle::selection::{Eligibility, Visit};
use crate::cycle::{GraphWrite, Place, ENTITY_WORD};
use crate::select::{finite_nonneg, hop_weight, Decay};
use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, NodeKind, Provenance};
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
        versions::Declared::SlotClasses(
            self.slot_of
                .iter()
                .max()
                .map_or(0, |&c| c.saturating_add(1)),
        )
    }

    pub fn check(&self) -> Result<(), String> {
        // Every class through the maximum needs a relation, in addition to the original types.
        let room = u32::from(qlm_wgraph::basics::TypeId::MAX) + 1
            - qlm_wgraph::basics::ORIGINAL.len() as u32;
        if self.slot_of.iter().any(|&c| c >= room) {
            return Err("slot classes exceed the type names budget".into());
        }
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

/// The mentions of a span being observed: the Token of each span word, and the subject's Token (in the span, or the
/// last subject's).
pub(crate) struct Mentions<'a> {
    pub span: &'a [NodeId],
    pub subject: NodeId,
}

/// The slot relation of a class, and back (a slot edge's relation is named `slot/<class>`).
pub(crate) fn relation(class: u32) -> String {
    format!("{SLOT_PREFIX}{class}")
}

/// The family of the slot relations (`slot/<class>`).
pub const SLOT_PREFIX: &str = "slot/";

/// The provenance op of the nodes a slot transition writes (its Entities and versions).
pub const TRANSITION: &str = "slot";

/// Borrowed slot relations on the document graph.
#[derive(Clone, Copy)]
pub struct SlotView<'a> {
    g: &'a Graph,
}

// Scratch for one immutable read. Only a version's validity and endpoint
// are invariant across assignments. Starts, paths, exclusions and support
// must still be evaluated for each assignment, in their original order.
struct CheckedHeads<'g> {
    rows: qlm_wgraph::policies::NumberedRows<'g>,
    eligibility: Eligibility<'g>,
    targets: BTreeMap<NodeId, Option<NodeId>>,
    stale: std::collections::BTreeSet<NodeId>,
}

impl<'g> CheckedHeads<'g> {
    fn new(g: &'g Graph) -> Self {
        Self {
            rows: qlm_wgraph::policies::NumberedRows::new(g, SLOT_PREFIX),
            eligibility: Eligibility::new(g),
            targets: Default::default(),
            stale: Default::default(),
        }
    }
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
        mut projection: Option<(
            &mut qlm_wgraph::policies::NumberedRows<'_>,
            &mut std::collections::BTreeSet<NodeId>,
        )>,
        eligibility: &mut Eligibility<'a>,
        charge: &mut Visit<'_>,
    ) -> Result<Option<(NodeId, u64)>, SlotWriteError> {
        let proof = if let Some((rows, _)) = projection.as_mut() {
            charge(1, eligibility.held() + 3).map_err(SlotWriteError::Eligibility)?;
            crate::cycle::selection::checked_value(
                rows,
                v,
                self.g.types.get(versions::names::VALUE_OF),
            )
        } else {
            None
        };
        let held = self.held_projected(
            v,
            projection.as_mut().map(|p| &mut *p.0),
            proof.flatten(),
            || charge(1, eligibility.held()).map_err(SlotWriteError::Eligibility),
        )?;
        if held.is_some()
            && proof.is_none()
            && (if projection.is_some() {
                eligibility.inspect(v, charge)
            } else {
                eligibility.checked(v, charge)
            })
            .map_err(SlotWriteError::Eligibility)?
            .is_some()
        {
            if let Some((_, skipped)) = projection {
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
            if let Some((target, time)) =
                self.live_value(e.dst, None, &mut Eligibility::new(self.g), &mut |_, _| {
                    Ok(())
                })?
            {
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
            if let Some((target, t)) =
                self.live_value(e.dst, None, &mut Eligibility::new(self.g), &mut |_, _| {
                    Ok(())
                })?
            {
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
        checked: &mut CheckedHeads<'a>,
        charge: &mut Visit<'_>,
    ) -> Result<(), SlotWriteError> {
        use std::collections::btree_map::Entry;
        // A source may occur as both a start and an arrival, or be
        // reached by several witnesses. Validate it once. Remember which
        // starts still require an expansion separately from validation.
        let mut followed = BTreeMap::<NodeId, Vec<NodeId>>::new();
        let mut destinations = 0u64;
        let mut heads = |followed: &mut BTreeMap<NodeId, Vec<NodeId>>,
                         n: NodeId|
         -> Result<(), SlotWriteError> {
            if followed.contains_key(&n) {
                return Ok(());
            }
            let mut next = Vec::new();
            let saved = 2 * checked.targets.len() as u64
                + checked.stale.len() as u64
                + followed.len() as u64
                + destinations
                + 1;
            checked
                .rows
                .prepare(n, |reads, scratch| {
                    charge(reads, saved + checked.eligibility.held() + scratch)
                })
                .map_err(SlotWriteError::Eligibility)?;

            let edges = checked
                .rows
                .borrowed(self.g, n)
                .map_err(|e| format!("slot projection: {e:?}"))?;
            for e in edges {
                let stored = 2 * checked.targets.len() as u64
                    + checked.stale.len() as u64
                    + followed.len() as u64
                    + destinations
                    + checked.rows.walk_scratch();
                let queued = next.len() as u64 + 1;
                // Reserve the destination and temporary fields before
                // growing the projection. live_value pays for the exact
                // through edge which scoring will subsequently borrow.
                charge(0, stored + queued + checked.eligibility.held() + 1)
                    .map_err(SlotWriteError::Eligibility)?;
                let target = match checked.targets.entry(e.dst) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => *entry.insert(
                        self.live_value(
                            e.dst,
                            Some((&mut checked.rows, &mut checked.stale)),
                            &mut checked.eligibility,
                            &mut |n, h| charge(n, h + stored + queued + 9),
                        )?
                        .map(|(node, _)| node),
                    ),
                };
                if let Some(node) = target {
                    next.push(node);
                }
            }
            destinations += next.len() as u64;
            followed.insert(n, next);
            Ok(())
        };
        for &s in starts {
            heads(&mut followed, s)?;
            if cfg.rho > 0. {
                for i in 0..followed[&s].len() {
                    let v = followed[&s][i];
                    heads(&mut followed, v)?;
                }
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

    /// The graph writes of one transition at clock tick `t` (see [`SlotView::transition`]), in the order written:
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
            &mut |_, _| Ok(()),
        )
    }

    /// As [`SlotView::transition`], with the dependencies of the observation being planned (`limit.1`, which the
    /// budget never retires) and the observation: its Token and the mentions of the span (`observed`: None outside a
    /// push). Each key and value mention gets its identity set in the same list.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_transition(
        &self,
        subject: u32,
        span: &[u32],
        cfg: &SlotConfig,
        t: u64,
        limit: (u32, &Pins, &IdentityPolicy),
        observed: Option<(Place, &Mentions<'_>)>,
        charge: &mut Visit<'_>,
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
        let mut before = BTreeMap::new();
        for (i, &(holder, class, _)) in writes.iter().enumerate() {
            final_use.insert((holder, class), i);
        }
        for (i, ((key, key_at), class, (value, value_at))) in writes.into_iter().enumerate() {
            // Entities in allocation order, even for non-final values: each mention's referent from its identity set
            let holder = referents.of(&mut list, key, mention(key_at), &observed_prov)?;
            let target = referents.of(&mut list, value, mention(value_at), &observed_prov)?;
            let said = ((key, key_at), class);
            if final_use[&said] != i {
                // Superseded in this span, unless what follows turns out to bind nothing.
                if let (Referred::One(h), Referred::One(t)) = (holder, target) {
                    if h != t {
                        before.insert(said, (i, h, t, mention(value_at)));
                    }
                }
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
            // An Entity never holds itself (LI-15). Keep what was said, so an edit of either mention
            // can still bind it, and leave the slot to what the span said before it.
            if holder == target {
                let (Some(h), Some(v), Some(at)) =
                    (mention(key_at), mention(value_at), observed_at.clone())
                else {
                    return Err(SlotWriteError::Unscoped { word: value });
                };
                let request = deferred::request(&mut list, h, v, at, class, t);
                list.push(deferred::refused_self(request.clone(), holder));
                let Some((i, holder, target, v)) = before.remove(&said) else {
                    continue;
                };
                let alternative = Some(request);
                // Only the subject's mention can be given two values of one class, and another holder that
                // means the subject's Entity is given the subject, so nothing competes here today.
                let at = last.entry((holder.clone(), class)).or_insert(i);
                *at = i.max(*at);
                resolved.push((i, holder, class, target, [mention(key_at), v], alternative));
                continue;
            }
            // A word is not a holder. Keep every unresolved occurrence
            // above and settle only the final write per actual entity.
            last.insert((holder.clone(), class), i);
            let mentions = [mention(key_at), mention(value_at)];
            resolved.push((i, holder, class, target, mentions, None));
        }
        for (i, holder, class, target, [h, v], alternative) in resolved {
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
            if let (Some((op, _)), Some(other)) = (&request, alternative) {
                list.extend(deferred::alternatives([other, op.clone()]));
            }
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
                        again: false,
                        charge: &mut *charge,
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
    fn walk<'b>(
        &self,
        starts: &'b [NodeId],
        excluded: &'b [NodeId],
        cfg: &SlotConfig,
        types: &'b [qlm_wgraph::basics::TypeId; 2],
        checked: &'b CheckedHeads<'a>,
    ) -> qlm_wgraph::policies::Walk<'b> {
        use qlm_wgraph::policies::{Combine, EdgeScore, Relations, Walk};
        let [value_of, clock] = types;
        Walk {
            starts,
            exclude: excluded,
            second: (cfg.rho > 0.).then(|| hop_weight(cfg.rho, 1)),
            combine: Combine::Max,
            relations: Relations::Prepared(&checked.rows, &checked.stale),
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
        let mut checked = CheckedHeads::new(self.g);
        self.check_heads(&[source], cfg, &mut checked, &mut |_, _| Ok(()))?;
        let Some(types) = self.version_types()? else {
            return Ok(Vec::new());
        };
        self.walk(&[source], &excluded, cfg, &types, &checked)
            .paths(self.g, budget)
            .map_err(|e| format!("slot address: {e:?}"))
    }

    /// Project a successful read onto words. An empty projection means
    /// no evidence. Propagate ambiguous addresses and exhausted limits.
    pub fn weights(
        &self,
        focus: &[u32],
        cfg: &SlotConfig,
        exclude: &[u32],
        max_assignments: usize,
    ) -> Result<Vec<(u32, f64)>, String> {
        self.offers(focus, cfg, exclude, max_assignments, &mut |_, _| Ok(()))
            .map(project)
    }

    /// The scope of a read of `focus` excluding `exclude` ([`support::read_scope_charged`]): its identity assignments, at most
    /// `max_assignments`.
    pub(crate) fn read_scope(
        &self,
        focus: &[u32],
        exclude: &[u32],
        max_assignments: usize,
        charge: &mut Visit<'_>,
    ) -> Result<support::ReadScope, SlotWriteError> {
        support::read_scope_charged(self.g, focus, exclude, max_assignments, charge)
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
        charge: &mut Visit<'_>,
    ) -> Result<Vec<Offer>, String> {
        let scope = self.read_scope(focus, exclude, max_assignments, charge)?;
        let per = self.assignment_offers(&scope, cfg, None, charge, |_, _, _| {})?;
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
        charge: &mut Visit<'_>,
        mut record: impl FnMut(&support::Assignment, &[Offer], Pins),
    ) -> Result<Vec<Vec<Offer>>, SlotWriteError> {
        let mut rows = Vec::with_capacity(scope.assignments.len());
        let mut failure = None;
        let mut checked = CheckedHeads::new(self.g);
        for a in &scope.assignments {
            if a.starts.is_empty() {
                rows.push(vec![]);
                continue;
            }
            self.check_heads(&a.starts, cfg, &mut checked, charge)?;
            let Some(types) = self.version_types()? else {
                rows.push(vec![]);
                continue;
            };
            let excluded = scope.excluded(a);
            let walk = self.walk(&a.starts, &excluded, cfg, &types, &checked);
            let (ranked, pins) = checked
                .rows
                .scores_with(&walk, Pins::default(), |pins, path| {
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
            Some(e) => Err(format!("slot dependency paths: {e:?}").into()),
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

#[cfg(test)]
mod projection_tests;
