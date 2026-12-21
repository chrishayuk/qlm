//! Why a cycle failed (E2, typed errors to the boundary). One type for every failure of [`super::run_cycle`] and
//! [`super::run_cycle_scoped`]; its `Display` is the message the cycle has always reported, so callers that print
//! it see no change, and callers that decide on it match a variant instead of a string.
//!
//! The [`super::Transform`] and [`super::GoalTest`] contracts' own errors are [`TransformError`] and
//! [`GoalTestError`] (`contract_error`); a step's content id refuses with [`DanglingStep`].

use super::contract_error::{GoalTestError, TransformError};
use super::search::SearchError;
use crate::slots::NotCurrentCause;
use qlm_program::template::DanglingStep;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::StateError;

/// Why a cycle failed.
#[derive(Clone, Debug, PartialEq)]
pub enum CycleError {
    /// What the search itself refuses: its configuration against the transforms, a scorer, a failed write.
    Search(SearchError),
    /// The cycle's own arguments are malformed.
    Config(ConfigError),
    /// The graph refused an operation the cycle needs (a region, a state read).
    State(StateError),
    /// A transform broke the proposal contract.
    Proposal(ProposalError),
    /// The goal test failed or broke its contract.
    Goal(GoalError),
}

/// The cycle's arguments are malformed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    /// `max_branches` of 0: the first step is a branch.
    MaxBranchesZero,
    /// The goal is not a node of the graph.
    GoalNotANode,
    /// A kind log-prior is NaN or +∞.
    KindLogPrior,
    /// The graph has no state budgets, which regions need.
    NoStateBudgets,
    /// Two transforms of one kind.
    DuplicateKind,
    /// An input or constant is not a node.
    NotANode(NodeId),
    /// A node given twice as an input or constant.
    DuplicateInput,
    /// An input or constant is a quantity that is no longer current, and why ([`crate::slots::not_current`]).
    NotCurrent {
        node: NodeId,
        cause: NotCurrentCause,
    },
}

/// A transform broke the proposal contract.
#[derive(Clone, Debug, PartialEq)]
pub enum ProposalError {
    /// A transform proposed a step of another kind.
    WrongKind {
        transform: &'static str,
        step: &'static str,
    },
    /// A proposal's log-probability is NaN or +∞.
    LogProb,
    /// A proposal reads an operand its derivation does not have.
    MissingOperand { kind: &'static str },
    /// The transform's own refusal.
    Transform(TransformError),
    /// A step's content could not be identified (the template contract's message).
    Content(DanglingStep),
}

/// The goal test failed or broke its contract.
#[derive(Clone, Debug, PartialEq)]
pub enum GoalError {
    /// A stopping log-probability that is NaN or above 0.
    StopLogProb,
    /// The goal test's own refusal.
    Test(GoalTestError),
}

impl std::fmt::Display for CycleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CycleError::Search(e) => write!(f, "{e}"),
            CycleError::Config(e) => write!(f, "{e}"),
            CycleError::State(e) => write!(f, "{e:?}"),
            CycleError::Proposal(e) => write!(f, "{e}"),
            CycleError::Goal(e) => write!(f, "{e}"),
        }
    }
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::MaxBranchesZero => {
                write!(f, "max_branches of 0 (the first step is a branch)")
            }
            ConfigError::GoalNotANode => write!(f, "the goal is not a node"),
            ConfigError::KindLogPrior => write!(f, "a kind log-prior is NaN or +inf"),
            ConfigError::NoStateBudgets => {
                write!(f, "a graph without state budgets (regions need them)")
            }
            ConfigError::DuplicateKind => write!(f, "two transforms of one kind"),
            ConfigError::NotANode(n) => write!(f, "input or constant {n} is not a node"),
            ConfigError::DuplicateInput => write!(f, "a node given twice as an input or constant"),
            ConfigError::NotCurrent { node, cause } => {
                write!(f, "input or constant {node} is no longer current: {cause}")
            }
        }
    }
}

impl std::fmt::Display for ProposalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProposalError::WrongKind { transform, step } => {
                write!(f, "a {transform} transform proposed a {step} step")
            }
            ProposalError::LogProb => write!(f, "a proposal's log-probability is NaN or +inf"),
            ProposalError::MissingOperand { kind } => {
                write!(
                    f,
                    "a {kind} proposal reads an operand the derivation does not have"
                )
            }
            ProposalError::Transform(e) => write!(f, "{e}"),
            ProposalError::Content(e) => write!(f, "{e}"),
        }
    }
}

impl std::fmt::Display for GoalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GoalError::StopLogProb => {
                write!(
                    f,
                    "the goal test: a stopping log-probability that is NaN or above 0"
                )
            }
            GoalError::Test(e) => write!(f, "the goal test: {e}"),
        }
    }
}

impl std::error::Error for CycleError {}

impl From<SearchError> for CycleError {
    fn from(e: SearchError) -> CycleError {
        CycleError::Search(e)
    }
}

impl From<StateError> for CycleError {
    fn from(e: StateError) -> CycleError {
        CycleError::State(e)
    }
}

impl From<ConfigError> for CycleError {
    fn from(e: ConfigError) -> CycleError {
        CycleError::Config(e)
    }
}

impl From<ProposalError> for CycleError {
    fn from(e: ProposalError) -> CycleError {
        CycleError::Proposal(e)
    }
}

impl From<GoalError> for CycleError {
    fn from(e: GoalError) -> CycleError {
        CycleError::Goal(e)
    }
}
