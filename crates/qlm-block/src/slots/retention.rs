//! Retention of committed directed occurrences (C2). A dependency is a `derived_from` edge from its consumer
//! straight to the version node it read: it never matches on destination word or on a revision number.
use super::versions::Version;
use super::SlotView;
use crate::cycle::selection::{names::DERIVED_FROM, EligibilityError, Visit};
use crate::cycle::{GraphWrite, Place};
use crate::state::{NodeId, StateError};
use std::collections::{BTreeMap, BTreeSet};

/// Why a slot version was refused: a read of a damaged or retired history, or an identity-bound write (a refused
/// write writes nothing).
#[derive(Debug, Clone, PartialEq)]
pub enum SlotWriteError {
    /// A cancelled edit publishes no partial binding.
    Cancelled,
    /// A focus or exclusion requires one directed occurrence sequence.
    Sequence(StateError),
    IdentityRead(crate::cycle::identity::IdentityReadError),
    /// A failed dependency walk is distinct from an ineligible historical use.
    Eligibility(crate::cycle::selection::EligibilityError),
    /// Every retained occurrence of `source`'s slot `class` is pinned by a live dependency: none can retire.
    AllVersionsRequired {
        source: NodeId,
        class: u32,
        limit: usize,
    },
    /// An endpoint that is not a labelled Entity node.
    NotEntity(NodeId),
    /// A relation that parses as the slot class but is not its canonical name.
    Shadowed,
    /// The slot edge, the version chain and the versions of the slot disagree (a version off the chain, a loop, two
    /// heads, a version without its one value).
    Incomplete,
    /// An entity bound to itself.
    SelfBinding,
    /// A version without an exact positive revision.
    Clock,
    /// A retired version that still holds a value, has an unknown reason, or a `retired_at` that is not one Token.
    Tombstone,
    /// An as-of read of an occurrence that was retired: what it was cannot be claimed.
    Retired {
        revision: u64,
    },
    /// An explicit binding over its hard bound (only the span policy retires).
    Bound {
        limit: usize,
    },
    /// A new revision that does not follow the latest one.
    Revision,
    /// A dependency on a retired version of the slot (nothing may depend on a version it no longer holds).
    Dependency,
    /// The one write routine refused the planned writes (`cycle::apply_writes`): a budget, or a malformed
    /// reference. Kept typed, so resource exhaustion and malformed state stay distinguishable.
    Write(crate::cycle::WriteRefusal),
    /// A refusal from the slot transition that plans this write (its own message).
    Transition(String),
    /// A mention's identity set could not be constructed ([`crate::cycle::construct`]).
    Identity(crate::cycle::construct::ConstructError),
    /// A binding of `word` whose referent is unresolved and has no mention (or no Sentence) to wait in: a binding
    /// never takes a share, and without a scope it cannot wait ([`crate::cycle::identity::PendingRole::Binding`]).
    Unscoped {
        word: u32,
    },
    /// A word-keyed caller that names one Entity (a comparison, a display, an edit by word, a read without an
    /// identified mention) of a word several Entities carry: refused, never a choice among them.
    Ambiguous {
        word: u32,
        candidates: usize,
    },
    /// A read over more identity assignments than the policy's `max_assignments`: refused, never truncated
    /// ([`super::support`]).
    Assignments {
        count: usize,
        max: usize,
    },
    /// A slot class the stage did not declare ([`super::versions::declare_relations`]): a relation is model data,
    /// never minted by a write.
    Undeclared {
        class: u32,
    },
}
impl std::fmt::Display for SlotWriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AllVersionsRequired {
                source,
                class,
                limit,
            } => write!(
                f,
                "slot version budget {limit} exhausted: every occurrence of {source}/{class} is required"
            ),
            Self::Cancelled => f.write_str("binding edit cancelled"),
            Self::IdentityRead(e) => write!(f,"slot binding identity {e}"),
            Self::Sequence(e) => write!(f, "slot sequence: {e:?}"),
            Self::NotEntity(n) => write!(f, "node {n} is not a labelled Entity"),
            Self::Identity(e) => write!(f, "{e}"),
            Self::Unscoped { word } => write!(
                f,
                "a binding of word {word} is unresolved and has no mention and Sentence to wait in"
            ),
            Self::Ambiguous { word, candidates } => write!(
                f,
                "word {word} labels {candidates} Entities: a slot read takes one referent"
            ),
            Self::Assignments { count, max } => write!(
                f,
                "a slot read over {count} identity assignments, more than the policy's {max}"
            ),
            Self::Undeclared { class } => write!(f, "slot class {class} is not a declared relation"),
            Self::Shadowed => f.write_str("noncanonical relation shadows slot version"),
            Self::Incomplete => f.write_str("slot has no complete version history"),
            Self::SelfBinding => f.write_str("self binding is not a slot value"),
            Self::Clock => f.write_str("malformed slot clock"),
            Self::Tombstone => f.write_str("malformed retirement history"),
            Self::Retired { revision } => write!(f, "slot occurrence {revision} was retired"),
            Self::Bound { limit } => write!(f, "slot version bound {limit} exceeded"),
            Self::Revision => f.write_str("expected an increasing exact slot revision"),
            Self::Dependency => f.write_str("invalid slot dependency"),
            Self::Eligibility(cause) => cause.fmt(f),
            Self::Write(e) => write!(f, "{e}"),
            Self::Transition(s) => f.write_str(s),
        }
    }
}
impl std::error::Error for SlotWriteError {}
impl From<crate::cycle::WriteRefusal> for SlotWriteError {
    fn from(e: crate::cycle::WriteRefusal) -> Self {
        Self::Write(e)
    }
}
/// The slot transition's own refusals (`slots/transition.rs`) are carried as they are.
impl From<String> for SlotWriteError {
    fn from(s: String) -> Self {
        Self::Transition(s)
    }
}
impl From<SlotWriteError> for String {
    fn from(e: SlotWriteError) -> String {
        e.to_string()
    }
}

/// What a request's next effect says at the slot whose head is its last one.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Again {
    /// The same value: a new revision of one observation.
    Unchanged,
    /// Another value: the observation is corrected.
    Corrected,
}

/// Why a version is retired (it holds no value). Recorded on the version node as its code ([`RetirementReason::code`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetirementReason {
    /// The span policy's version budget: the oldest unpinned version made room.
    VersionBudget,
    /// An experimenter's edit emptied the slot: this version is the emptying, and the one it supersedes keeps its
    /// value.
    Intervention,
}

impl RetirementReason {
    const ALL: [RetirementReason; 2] = [
        RetirementReason::VersionBudget,
        RetirementReason::Intervention,
    ];
    /// The code recorded on a retired version node.
    pub const fn code(self) -> u64 {
        match self {
            RetirementReason::VersionBudget => 1,
            RetirementReason::Intervention => 2,
        }
    }
    /// The reason of a recorded code (None: not a reason).
    pub fn from_code(code: u64) -> Option<Self> {
        Self::ALL.into_iter().find(|r| r.code() == code)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Visibility {
    Absent,
    Live(super::Binding),
    Retired {
        source: NodeId,
        class: u32,
        revision: u64,
        /// The observation that retired it (None: retired outside a push, by an edit).
        at_token: Option<NodeId>,
        reason: RetirementReason,
    },
}

/// The versions an observation being planned depends on, before its Token exists.
#[derive(Default)]
pub(crate) struct Pins(
    // The union is the retention guard for the whole observation.
    pub(crate) BTreeSet<NodeId>,
    // Only a marginal assignment produces distinct Support consumers.
    // Key by the actual final node, before projection to a word.
    BTreeMap<NodeId, BTreeSet<NodeId>>,
);
impl Pins {
    /// Drain only the paths ending at this value. The aggregate is
    /// still needed when the same settlement also plans a transition.
    pub(crate) fn take_destination(&mut self, value: NodeId) -> Result<Self, SlotWriteError> {
        let versions = self.1.remove(&value).ok_or(SlotWriteError::Dependency)?;
        Ok(Self(versions, BTreeMap::new()))
    }

    /// One dependency edge per distinct version on the actual consumer.
    pub(crate) fn writes(&self, holder: Place) -> impl Iterator<Item = GraphWrite> + '_ {
        self.0.iter().map(move |&v| GraphWrite::Edge {
            from: holder.clone(),
            relation: DERIVED_FROM.into(),
            to: Place::Node(v),
            weight: 1.0,
        })
    }

    /// Record both hops of a supporting path, even for a tied or
    /// non-maximal explanation. Bound distinct versions per assignment.
    pub(super) fn record(
        &mut self,
        g: &crate::state::Graph,
        path: crate::reads::walk::WalkPath<'_>,
        width: usize,
        marginal: bool,
    ) -> Result<(), StateError> {
        let destination = path.destination();
        // The offer row bounds the number of destinations. Each set
        // is a subset of the original two-hop version allowance.
        if marginal && self.1.len() >= width && !self.1.contains_key(&destination) {
            return Err(StateError::Budget("slot support destinations"));
        }
        for hop in std::iter::once(path.first).chain(path.second) {
            let v = hop
                .relation_node()
                .ok_or(StateError::Malformed("a slot hop without its version"))?;
            // One version can support several destinations, including
            // as a first hop. Register each use even on a validation hit.
            if marginal {
                self.1.entry(destination).or_default().insert(v);
            }
            if self.0.contains(&v) {
                continue;
            }
            if !super::versions::is_current(g, v) {
                return Err(StateError::Malformed(
                    "slot dependency on a version that is not current",
                ));
            }
            if self.0.len() >= width.saturating_mul(2) {
                return Err(StateError::Budget("slot dependencies"));
            }
            self.0.insert(v);
        }
        Ok(())
    }
}

impl SlotView<'_> {
    /// Whether a consumer depends on version `v` (an incoming `derived_from`). Stops at the first.
    fn pinned(&self, v: NodeId, charge: &mut Visit<'_>) -> Result<bool, SlotWriteError> {
        let mut links = (self.g)
            .arrivals(v)
            .visits([self.g.types.get(DERIVED_FROM)]);
        for _ in 0..links.len() {
            charge(1, 0).map_err(refused)?;
            if links.next().flatten().is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether more than `few` binding requests have version `v` as their last effect: what a correction of their
    /// holder moves. Stops at the first past `few`.
    fn last_effect_of_more_than(
        &self,
        few: usize,
        v: NodeId,
        charge: &mut Visit<'_>,
    ) -> Result<bool, SlotWriteError> {
        let done = [self.g.types.get(super::deferred::DONE)];
        let mut found = 0;
        let mut links = self.g.arrivals(v).visits(done);
        for _ in 0..links.len() {
            charge(1, 0).map_err(refused)?;
            let Some(request) = links.next().flatten() else {
                continue;
            };
            let mut effects = self.g.outgoing(request).visits(done, 0).rev();
            for _ in 0..effects.len() {
                charge(1, 0).map_err(refused)?;
                if let Some(last) = effects.next().flatten() {
                    found += usize::from(last.dst == v);
                    break;
                }
            }
            if found > few {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The version the span policy retires to make room, among the live versions of the chain that neither a
    /// consumer on the graph nor the observation being planned (`pending`) depends on. A version restated at its
    /// own revision goes first when no request still has it as its last effect: an as-of read answers with the
    /// newer one, and so does a correction, so no observation is lost. `again`: the request that wrote the head is
    /// writing its next effect in this same list. If it says the same value and no restated version can go, the
    /// write is refused: an edit that changes nothing never costs another observation. Otherwise the oldest.
    /// Only the span policy may retire; an explicit binding keeps its hard bound. A dependency on a retired version
    /// is malformed.
    /// Every link read is debited before it is followed, so a refusal has chosen and written nothing.
    pub(super) fn victim(
        &self,
        (source, class): (NodeId, u32),
        chain: &[Version],
        limit: usize,
        pending: &Pins,
        again: Option<Again>,
        charge: &mut Visit<'_>,
    ) -> Result<NodeId, SlotWriteError> {
        for v in chain.iter().filter(|v| v.target.is_none()) {
            if self.pinned(v.node, charge)? {
                return Err(SlotWriteError::Dependency);
            }
        }
        let mut oldest = None;
        for (i, v) in chain.iter().enumerate().rev() {
            if v.target.is_none() || pending.0.contains(&v.node) || self.pinned(v.node, charge)? {
                continue;
            }
            oldest = oldest.or(Some(v.node));
            // the requests the write itself leaves without this version: the head's own, when it writes again
            let own = match i.checked_sub(1) {
                Some(newer) if chain[newer].revision == v.revision => 0,
                None if again.is_some() => 1,
                _ => continue,
            };
            if !self.last_effect_of_more_than(own, v.node, charge)? {
                return Ok(v.node);
            }
        }
        (oldest.filter(|_| again != Some(Again::Unchanged))).ok_or(
            SlotWriteError::AllVersionsRequired {
                source,
                class,
                limit,
            },
        )
    }
}

/// A read the allowance refused, as the caller's own refusal.
fn refused(cause: EligibilityError) -> SlotWriteError {
    match cause {
        EligibilityError::Cancelled => SlotWriteError::Cancelled,
        other => SlotWriteError::Eligibility(other),
    }
}

#[cfg(test)]
mod tests;
