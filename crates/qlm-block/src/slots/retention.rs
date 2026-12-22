//! Retention of committed directed occurrences (C2). A dependency is a `derived_from` edge from its consumer
//! straight to the version node it read: it never matches on destination word or on a revision number.
use super::versions::Version;
use super::SlotView;
use crate::cycle::selection::names::DERIVED_FROM;
use crate::cycle::{GraphWrite, Place};
use qlm_wgraph::{basics::NodeId, StateError};
use std::collections::BTreeSet;

/// Why a slot version was refused: a read of a damaged or retired history, or an identity-bound write (a refused
/// write writes nothing).
#[derive(Debug, Clone, PartialEq)]
pub enum SlotWriteError {
    /// A cancelled edit publishes no partial binding.
    Cancelled,
    /// A focus or exclusion requires one directed occurrence sequence.
    Sequence(StateError),
    IdentityRead(crate::cycle::identity::IdentityReadError),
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
/// The slot transition's own refusals (`slots/mod.rs`) are carried as they are.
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
pub(crate) struct Pins(pub(crate) BTreeSet<NodeId>);
impl Pins {
    /// Record the support on its consumer: one `derived_from` edge to each version. A region that retains a
    /// descendant retains this holder through the graph reference closure.
    pub(crate) fn writes(&self, holder: Place) -> impl Iterator<Item = GraphWrite> + '_ {
        self.0.iter().map(move |&v| GraphWrite::Edge {
            from: holder.clone(),
            relation: DERIVED_FROM.into(),
            to: Place::Node(v),
            weight: 1.0,
        })
    }
}

impl SlotView<'_> {
    /// An observation that supports the emitted word depends on the version of every hop of each walk that
    /// reaches it. Preserve tied and non-maximal explanations too.
    /// The pins of a walk from `starts` (excluding `excluded`) to `word`: one read assignment's.
    pub(crate) fn pins(
        &self,
        starts: &[NodeId],
        excluded: &[NodeId],
        cfg: &super::SlotConfig,
        word: u32,
    ) -> Result<Pins, String> {
        let mut pins = Pins::default();
        let mut pin = |v: Option<NodeId>| -> Result<(), StateError> {
            let v = v.ok_or(StateError::Malformed("a slot hop without its version"))?;
            if !super::versions::is_current(self.g, v) {
                return Err(StateError::Malformed(
                    "slot dependency on a version that is not current",
                ));
            }
            pins.0.insert(v);
            if pins.0.len() > cfg.slot_of.len().saturating_mul(2) {
                return Err(StateError::Budget("slot dependencies"));
            }
            Ok(())
        };
        let stale = self.check_heads(starts, cfg)?;
        let Some(types) = self.version_types()? else {
            return Ok(pins);
        };
        self.walk(starts, excluded, cfg, &types, &stale)
            .visit_paths(self.g, |p| {
                if self.word(p.destination()) == Some(word) {
                    pin(p.first.relation_node())?;
                    if let Some(second) = p.second {
                        pin(second.relation_node())?;
                    }
                }
                Ok(())
            })
            .map_err(|e| format!("slot dependency paths: {e:?}"))?;
        Ok(pins)
    }

    /// Whether a consumer depends on version `v` (an incoming `derived_from`).
    fn pinned(&self, v: NodeId) -> bool {
        (self.g.types.get(DERIVED_FROM)).is_some_and(|t| !self.g.incoming(v, t).is_empty())
    }

    /// The version the span policy retires to make room: the oldest live version of the chain that neither a
    /// consumer on the graph nor the observation being planned (`pending`) depends on. Only the span policy may
    /// retire; an explicit binding keeps its hard bound. A dependency on a retired version is malformed.
    pub(super) fn victim(
        &self,
        source: NodeId,
        class: u32,
        chain: &[Version],
        limit: usize,
        pending: &Pins,
    ) -> Result<NodeId, SlotWriteError> {
        if chain
            .iter()
            .any(|v| v.target.is_none() && self.pinned(v.node))
        {
            return Err(SlotWriteError::Dependency);
        }
        (chain.iter().rev())
            .filter(|v| v.target.is_some())
            .find(|v| !self.pinned(v.node) && !pending.0.contains(&v.node))
            .map(|v| v.node)
            .ok_or(SlotWriteError::AllVersionsRequired {
                source,
                class,
                limit,
            })
    }
}
