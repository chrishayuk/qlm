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
pub use support::{SLOT_SUPPORT, SUPPORT_VALUE, SUPPORT_VIA};
mod retention;
pub(crate) use retention::Pins;
pub use retention::{RetirementReason, SlotWriteError, Visibility};
pub mod deferred;
mod transition;
pub mod versions;
pub use versions::{
    history, is_current, is_version, not_current, relation as version_relation, supersede,
    value as version_value, Binding, Declared, NotCurrentCause, RelationKey, VersionError,
    VERSION_EDGES,
};

pub(crate) mod resolved;
pub use read::{Columns, ReadTables};
pub use resolved::ResolvedRead;

use crate::cycle::construct::{labelled, IdentityPolicy};
use crate::cycle::identity::PendingRole;
use crate::cycle::selection::{Eligibility, Visit};
use crate::cycle::{GraphWrite, Place, ENTITY_WORD};
use crate::select::{finite_nonneg, hop_weight, Decay};
use crate::state::NodeId;
use crate::state::{Graph, Mode, NodeKind, Provenance};
use qlm_alu::Value;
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

/// The type names of a slot graph that do not depend on its classes: the document's order and a version's fields.
const BESIDE_CLASSES: [&str; 8] = [
    crate::state::sequence::PRECEDES,
    crate::state::sequence::IN_SENTENCE,
    crate::state::sequence::NEXT_SENTENCE,
    versions::names::VALUE_OF,
    versions::names::REVISION,
    versions::names::RELATION,
    versions::names::RETIRED,
    versions::names::RETIRED_AT,
];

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
        // Every class through the maximum needs a relation name, beside the names that every slot graph has.
        let room = u32::from(crate::state::TypeId::MAX) + 1 - BESIDE_CLASSES.len() as u32;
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
    rows: crate::reads::walk::NumberedRows<'g>,
    eligibility: Eligibility<'g>,
    targets: BTreeMap<NodeId, Option<NodeId>>,
    stale: std::collections::BTreeSet<NodeId>,
}

impl<'g> CheckedHeads<'g> {
    fn new(g: &'g Graph) -> Self {
        Self {
            rows: crate::reads::walk::NumberedRows::new(g, SLOT_PREFIX),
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
            &mut crate::reads::walk::NumberedRows<'_>,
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
        for (class, e) in crate::reads::walk::numbered_edges(self.g, n, SLOT_PREFIX) {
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
    pub(crate) fn version_types(&self) -> Result<Option<[crate::state::TypeId; 2]>, String> {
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
            .any(|n| !crate::reads::walk::numbered_edges(self.g, n, SLOT_PREFIX).is_empty())
    }
    /// One-hop comparison candidates. A comparison asks for the newest
    /// matching value. If several classes point to one value only the newest
    /// time for that value can win. Keep the node identity until after the walk.
    pub(crate) fn timed_values(&self, key: u32) -> Result<Vec<crate::compare::HeldValue>, SlotWriteError> {
        let Some(start) = self.referent(key)? else {
            return Ok(vec![]);
        };
        // the newest revision per value node and slot class, over the start's current slots
        let mut newest: BTreeMap<(NodeId, u32), u64> = BTreeMap::new();
        for (class, e) in crate::reads::walk::numbered_edges(self.g, start, SLOT_PREFIX) {
            if let Some((target, t)) =
                self.live_value(e.dst, None, &mut Eligibility::new(self.g), &mut |_, _| {
                    Ok(())
                })?
            {
                let at = newest.entry((target, class)).or_insert(t);
                *at = (*at).max(t);
            }
        }
        (newest.into_iter())
            .map(|((dst, class), time)| {
                let value = self.word(dst).ok_or(SlotWriteError::NotEntity(dst))?;
                Ok(crate::compare::HeldValue { value, class, time })
            })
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
        types: &'b [crate::state::TypeId; 2],
        checked: &'b CheckedHeads<'a>,
    ) -> crate::reads::walk::Walk<'b> {
        use crate::reads::walk::{EdgeScore, Relations, Walk};
        let [value_of, clock] = types;
        Walk {
            starts,
            exclude: excluded,
            second: (cfg.rho > 0.).then(|| hop_weight(cfg.rho, 1)),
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
    ) -> Result<Vec<crate::reads::walk::WalkPath<'a>>, String> {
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
