//! Reconstruction: **derived state is reconstructed from authoritative graph state and committed transitions.**
//!
//! A composed session's state is in exactly three categories ([`authority`]):
//! - **authoritative**: the graph's committed facts and their identities: the Token nodes (their words, order and
//!   origins), committed Results (their values, operations and operands), the model graph's Capability nodes, the
//!   marks of interventions;
//! - **committed transitions**: the session's ordered log of what established or deliberately changed that state
//!   ([`Transition`]): every read, every pushed id with its origin, every intervention (the request as made, by
//!   logical key, at the push it was made at);
//! - **derived**: everything else, reconstructible without semantic loss by running the log through the one
//!   execution cycle: the Tokens' rows, sentence structure, the slot memory, quantity mentions, a read's Goals and
//!   candidates, the copy read's rows, every prediction cache.
//!
//! The invariant: *authoritative nodes, their identities and committed state survive reconstruction; only invalidated
//! derived state is regenerated.* Reconstruction builds a new session from the same construction recipe
//! ([`Recipe`]) and runs the log through the session's push and edit path (no rebuild executor), starting from the read
//! policy's state at construction (never sampling: recorded ids only). A read is repeated for what it leaves on the
//! graph, and its distribution is not computed ([`crate::compose::steps::make_ready`]). A distribution that the edited
//! text cannot afford is therefore refused when it is asked for, and does not refuse the edit. The live session is never written
//! while it runs: the result is checked against the live session's authoritative state ([`identity`]) and swapped
//! in whole, or refused, typed ([`ReconstructError`]), with the live session unchanged (atomicity).
//!
//! A Token edit is the first transition that needs it: the edited word is folded into the push that created its
//! Token, so everything derived from the word downstream (the Tokens' rows, the slot memory, the copy read's rows,
//! the numeric read's state) is what a session given the edited text from the start derives. History is never
//! rewritten: the log keeps the original push (its word and origin) and the edit (old word, new word, where it was
//! made); the record shows both.
//!
//! Durability here means durability *across reconstruction* (index and cache rebuilds), not across process or machine
//! failure: nothing is stored.

mod authority;
mod identity;
mod replay;

pub use authority::{
    category, is_committed, node_is_authoritative, Category, AUTHORITATIVE_TYPES, DERIVED_TYPES,
};
pub use identity::{Epoch, EpochError, Epochs, KeyMap, LogicalKey};
pub(crate) use replay::Pending;
pub(crate) use replay::Recipe;

use super::edit_request::GraphEditRequest;
use crate::state::Mode;
use crate::state::NodeId;

/// What kind of read a [`Transition::Read`] was: each runs steps that may write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadKind {
    /// [`super::ComposedSession::next_log_probs`].
    Next,
    /// [`super::ComposedSession::base_log_probs`].
    Base,
    /// [`super::ComposedSession::position_row`] of a row.
    Row(String),
    /// The word start's read made by a push that was not preceded by one (the read phase alone); `refused`: the read
    /// refused, keeping the frame's mentions it wrote.
    WordStart { refused: bool },
}

/// How a replay repeats a read a caller asked for: a test's reference and its planted fault, beside what the engine
/// does. Built only with the feature `test-support`.
#[cfg(feature = "test-support")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReplayedReads {
    /// As the engine does: what the read leaves on the graph, without its distribution.
    #[default]
    Ready,
    /// The whole read, its distribution computed and dropped.
    Computed,
    /// Nothing: a fault.
    Skipped,
}

/// One committed transition of a session, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum Transition {
    /// A read at the current position.
    Read(ReadKind),
    /// An id pushed, with its origin (`None`: pushed without one). `token`: the Token index of the Token the push
    /// created from a word id; reconstruction pushes that Token's current word (a spelled word's ids are pushed as
    /// they were).
    Push {
        id: u32,
        origin: Option<Mode>,
        token: Option<usize>,
    },
    /// An intervention: the request as made, addressed by logical key; `record` is its index in the session's edit
    /// log ([`super::graph_edit::GraphEdit`]).
    Intervention { edit: LoggedEdit, record: usize },
    /// Whether the computation reads derive at every word start from here on (fitting rows:
    /// [`super::ComposedSession::invoke_rows`]); a setting the transitions after it ran under.
    DeriveEvery(bool),
}

/// An intervention as logged: a [`GraphEditRequest`] whose node arguments are logical keys, so it addresses the same
/// entity wherever reconstruction places it.
#[derive(Clone, Debug, PartialEq)]
pub enum LoggedEdit {
    /// The Token at index `token` took word `word` (it had `old`).
    TokenSet { token: usize, old: u32, word: u32 },
    /// The mention `mention` took `value` (it had `old`).
    MentionValue {
        mention: LogicalKey,
        value: qlm_alu::Value,
        old: qlm_alu::Value,
    },
    /// The mention `mention` was identified with the committed Result `to`.
    MentionRepoint { mention: LogicalKey, to: LogicalKey },
    /// Slot `class` of entity `key` took `value` (it held `old`), written at the memory's clock `at`.
    SlotSet {
        key: u32,
        class: u32,
        value: u32,
        old: Option<u32>,
        at: u64,
    },
    /// Slot `class`'s value moved from entity `key` to `to_key`.
    SlotMove { key: u32, class: u32, to_key: u32 },
    /// Slot `class` of entity `key` was emptied.
    SlotClear { key: u32, class: u32 },
    Holders {
        mention: LogicalKey,
        holders: Vec<super::holder_edit::HolderRef<LogicalKey>>,
    },
    /// The control edge from Token `from` to Token `to` ([`super::control_edit`]).
    ControlEdge { from: LogicalKey, to: LogicalKey },
    /// The selects edges of Token `token` replaced ([`crate::compose::selects_edit`]).
    Selects {
        token: LogicalKey,
        to: Vec<(LogicalKey, f64)>,
    },
    /// Token `token` lost its word identity, or got it back ([`super::form_edit`]).
    FormLink { token: LogicalKey, attached: bool },
    OccurrenceLinks {
        distance: usize,
        changes: Vec<crate::occurrence::Change<LogicalKey>>,
    },
}

impl LoggedEdit {
    /// Its kind's name in the record ([`super::graph_edit::keys`]).
    pub fn kind(&self) -> &'static str {
        use super::graph_edit::keys as k;
        match self {
            LoggedEdit::TokenSet { .. } => k::TOKEN_SET,
            LoggedEdit::MentionValue { .. } => k::MENTION_VALUE,
            LoggedEdit::MentionRepoint { .. } => k::REPOINT,
            LoggedEdit::SlotSet { .. } => k::SLOT_SET,
            LoggedEdit::SlotMove { .. } => k::SLOT_MOVE,
            LoggedEdit::SlotClear { .. } => k::SLOT_CLEAR,
            LoggedEdit::OccurrenceLinks { .. } => k::OCCURRENCE_LINKS,
            LoggedEdit::Holders { .. } => k::HOLDERS,
            LoggedEdit::ControlEdge { .. } => k::CONTROL_EDGE,
            LoggedEdit::FormLink { .. } => k::FORM_LINK,
            LoggedEdit::Selects { .. } => k::SELECTS,
        }
    }
}

/// A committed transition with what it created: the node ids added while it ran and the number of Token nodes
/// before it (the anchor of the nodes it created: [`identity`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Committed {
    /// Bound used on this transition. Later reductions must not prevent rollback.
    pub allowance: super::StepAllowance,
    pub transition: Transition,
    pub nodes: std::ops::Range<NodeId>,
    pub tokens_before: usize,
}

/// Why a reconstruction was refused. Nothing was changed.
#[derive(Clone, Debug, PartialEq)]
pub enum ReconstructError {
    /// Running committed transition `at` refused (the session's own refusal, as text).
    Replay { at: usize, message: String },
    /// An intervention's target no longer exists after the change (`key`).
    TargetGone { at: usize, key: String },
    /// An intervention's target no longer holds what it held when the intervention was made: it no longer means the
    /// same thing.
    TargetChanged { at: usize, key: String },
    /// The entity a key names cannot be told apart from another after the change (the nodes derived from its source
    /// differ in number or kind): it is not paired by position.
    AmbiguousIdentity { key: String },
    /// Authoritative state would change: a committed fact the change does not account for (`key`, `what`).
    AuthoritativeStateDiffers { key: String, what: &'static str },
    /// A node with no logical key (an engine invariant: every node of a session's graph has one), so it cannot be
    /// compared by identity.
    Unkeyed { node: NodeId },
    /// A fault injected by a test (feature `test-support`).
    Injected { at: usize },
}

/// [`ReconstructError::kind`]'s names: what reports count refusals by, and what Python's exceptions carry.
pub mod refusal_kind {
    pub const REPLAY: &str = "replay";
    pub const TARGET_GONE: &str = "target_gone";
    pub const TARGET_CHANGED: &str = "target_changed";
    pub const AMBIGUOUS_IDENTITY: &str = "ambiguous_identity";
    pub const AUTHORITATIVE_STATE_DIFFERS: &str = "authoritative_state_differs";
    pub const UNKEYED: &str = "unkeyed";
    pub const INJECTED: &str = "injected";
    /// Every kind, in declaration order.
    pub const ALL: [&str; 7] = [
        REPLAY,
        TARGET_GONE,
        TARGET_CHANGED,
        AMBIGUOUS_IDENTITY,
        AUTHORITATIVE_STATE_DIFFERS,
        UNKEYED,
        INJECTED,
    ];
}

impl ReconstructError {
    /// The refusal's kind, by name (for reports that count refusals by kind).
    pub fn kind(&self) -> &'static str {
        match self {
            ReconstructError::Replay { .. } => refusal_kind::REPLAY,
            ReconstructError::TargetGone { .. } => refusal_kind::TARGET_GONE,
            ReconstructError::TargetChanged { .. } => refusal_kind::TARGET_CHANGED,
            ReconstructError::AmbiguousIdentity { .. } => refusal_kind::AMBIGUOUS_IDENTITY,
            ReconstructError::AuthoritativeStateDiffers { .. } => {
                refusal_kind::AUTHORITATIVE_STATE_DIFFERS
            }
            ReconstructError::Unkeyed { .. } => refusal_kind::UNKEYED,
            ReconstructError::Injected { .. } => refusal_kind::INJECTED,
        }
    }
}

impl std::fmt::Display for ReconstructError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use ReconstructError as E;
        match self {
            E::Replay { at, message } => {
                write!(f, "transition {at} refused on reconstruction: {message}")
            }
            E::TargetGone { at, key } => {
                write!(f, "intervention {at}: its target {key} no longer exists")
            }
            E::TargetChanged { at, key } => {
                write!(
                    f,
                    "intervention {at}: its target {key} no longer holds what it held"
                )
            }
            E::AmbiguousIdentity { key } => {
                write!(f, "{key} cannot be told apart after the change")
            }
            E::AuthoritativeStateDiffers { key, what } => {
                write!(f, "authoritative state of {key} would change ({what})")
            }
            E::Unkeyed { node } => write!(f, "node {node} has no logical key"),
            E::Injected { at } => write!(f, "fault injected at transition {at}"),
        }
    }
}

impl std::error::Error for ReconstructError {}

/// The request a logged edit was, on the nodes `resolve` gives its keys (a Token edit is not re-applied as a
/// request: its word is folded into its push).
pub(super) fn request_of(
    edit: &LoggedEdit,
    resolve: &dyn Fn(&LogicalKey) -> Option<NodeId>,
) -> Result<Option<GraphEditRequest>, LogicalKey> {
    let node = |k: &LogicalKey| resolve(k).ok_or_else(|| k.clone());
    Ok(Some(match edit {
        LoggedEdit::TokenSet { .. } => return Ok(None),
        LoggedEdit::MentionValue { mention, value, .. } => GraphEditRequest::MentionValue {
            mention: node(mention)?,
            value: value.clone(),
        },
        LoggedEdit::MentionRepoint { mention, to } => GraphEditRequest::MentionRepoint {
            mention: node(mention)?,
            to: node(to)?,
        },
        LoggedEdit::SlotSet {
            key, class, value, ..
        } => GraphEditRequest::SlotSet {
            key: *key,
            class: *class,
            value: *value,
        },
        &LoggedEdit::SlotMove { key, class, to_key } => {
            GraphEditRequest::SlotMove { key, class, to_key }
        }
        &LoggedEdit::SlotClear { key, class } => GraphEditRequest::SlotClear { key, class },
        LoggedEdit::OccurrenceLinks { distance, changes } => GraphEditRequest::OccurrenceLinks {
            distance: *distance,
            changes: changes
                .iter()
                .map(|c| c.by(node))
                .collect::<Result<_, _>>()?,
        },
        LoggedEdit::Holders { mention, holders } => GraphEditRequest::Holders {
            mention: node(mention)?,
            holders: holders
                .iter()
                .map(|h| h.by(node))
                .collect::<Result<_, _>>()?,
        },
        LoggedEdit::ControlEdge { from, to } => GraphEditRequest::ControlEdge {
            from: node(from)?,
            to: node(to)?,
        },
        LoggedEdit::Selects { token, to } => GraphEditRequest::Selects {
            token: node(token)?,
            to: (to.iter())
                .map(|(c, w)| Ok((node(c)?, *w)))
                .collect::<Result<_, _>>()?,
        },
        LoggedEdit::FormLink { token, attached } => GraphEditRequest::FormLink {
            token: node(token)?,
            attached: *attached,
        },
    }))
}
