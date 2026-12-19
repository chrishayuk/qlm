//! Why a transform or a goal test refused (E2 slice 2): the errors of the [`super::Transform`] and
//! [`super::GoalTest`] contracts, typed. Each `Display` gives the message the contract has always reported.

use super::ScorerError;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::StateError;

/// Why a transform refused to propose.
#[derive(Clone, Debug, PartialEq)]
pub enum TransformError {
    /// Its scorer refused, or gave scores the contract refuses.
    Scorer(ScorerError),
    /// A step definition it offers is malformed.
    Definition(DefinitionError),
    /// Proposing would exceed a declared bound.
    Limit(LimitError),
    /// An input the transform needs a value of has none.
    InputWithoutValue(NodeId),
    /// The graph refused a state read.
    State(StateError),
    /// An effect capability is malformed (its own check's refusal).
    Effect(crate::effects::Refusal),
}

/// A step definition a transform offers is malformed. `name` is the definition's label.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DefinitionError {
    /// Its id is not its content id.
    ContentId { name: String, of: Defined },
    /// A capability without inputs, or without exactly one output, or one that is not valid.
    CapabilityShape { name: String },
    /// A capability that reads memory.
    ReadsMemory { name: String },
    /// A contract for another program.
    ForeignContract { name: String },
    /// Exhaustive binding was given an operation that is not binary.
    NotBinary { name: String },
    /// A distribution step reads a type the step before it does not write.
    ChainBreak {
        step: String,
        reads: String,
        previous_writes: String,
    },
    /// A distribution step writes a type already in the sequence.
    TypeRewritten { step: String, writes: String },
}

/// What a content id belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Defined {
    /// A dense map ([`super::DenseMap`]).
    Map,
    /// A capability's program ([`crate::invoke::Invocable`]).
    Program,
}

impl Defined {
    pub fn name(self) -> &'static str {
        match self {
            Defined::Map => "map",
            Defined::Program => "program",
        }
    }
}

/// Proposing would exceed a declared bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LimitError {
    /// More operands than `max_operands`.
    Operands { found: usize, limit: usize },
    /// More operands of a dense map's input type `from` than `max_operands`.
    MapOperands {
        found: usize,
        from: String,
        limit: usize,
    },
    /// More than `limit` bindings of `slots` slots over `operands` operands.
    Bindings {
        limit: usize,
        slots: usize,
        operands: usize,
    },
    /// More than `limit` role bindings of `roles` roles over `entities` entities.
    RoleBindings {
        limit: usize,
        roles: usize,
        entities: usize,
    },
    /// More than `limit` proposals of one effect.
    EffectProposals { limit: usize },
}

/// Why a goal test refused.
#[derive(Clone, Debug, PartialEq)]
pub enum GoalTestError {
    /// `accept_at` outside (0, 1].
    AcceptAt(f64),
    /// A stopping weight or bias that is not finite.
    StopWeights,
    /// `got` stopping features for `want` weights.
    StopFeatures { got: usize, want: usize },
    /// A stopping score that is not finite.
    StopScore,
    /// The caller's own test failed (for example a Python exception): its message, which the engine does not own.
    Caller(String),
}

impl std::fmt::Display for TransformError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TransformError::Scorer(e) => write!(f, "{e}"),
            TransformError::Definition(e) => write!(f, "{e}"),
            TransformError::Limit(e) => write!(f, "{e}"),
            TransformError::InputWithoutValue(x) => write!(f, "input {x} has no value"),
            TransformError::State(e) => write!(f, "{e:?}"),
            TransformError::Effect(r) => write!(f, "{r:?}"),
        }
    }
}

impl std::fmt::Display for DefinitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DefinitionError::ContentId { name, of } => {
                write!(
                    f,
                    "{name}: an id that is not the {}'s content id",
                    of.name()
                )
            }
            DefinitionError::CapabilityShape { name } => {
                write!(f, "{name}: a capability with inputs and one output")
            }
            DefinitionError::ReadsMemory { name } => write!(f, "{name}: reads memory"),
            DefinitionError::ForeignContract { name } => {
                write!(f, "{name}: a contract for another program")
            }
            DefinitionError::NotBinary { name } => {
                write!(f, "{name}: exhaustive binding takes binary operations")
            }
            DefinitionError::ChainBreak {
                step,
                reads,
                previous_writes,
            } => write!(
                f,
                "step '{step}' reads {reads}, but the step before it writes {previous_writes}"
            ),
            DefinitionError::TypeRewritten { step, writes } => {
                write!(
                    f,
                    "step '{step}' writes {writes}, which is already in the sequence"
                )
            }
        }
    }
}

impl std::fmt::Display for LimitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LimitError::Operands { found, limit } => write!(f, "{found} operands, at most {limit}"),
            LimitError::MapOperands { found, from, limit } => {
                write!(f, "{found} operands of {from}, at most {limit}")
            }
            LimitError::Bindings {
                limit,
                slots,
                operands,
            } => write!(
                f,
                "more than {limit} bindings of {slots} slots over {operands} operands"
            ),
            LimitError::RoleBindings {
                limit,
                roles,
                entities,
            } => write!(
                f,
                "more than {limit} role bindings of {roles} roles over {entities} entities"
            ),
            LimitError::EffectProposals { limit } => {
                write!(f, "more than {limit} proposals of one effect")
            }
        }
    }
}

impl std::fmt::Display for GoalTestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GoalTestError::AcceptAt(a) => write!(f, "accept_at {a} is not in (0, 1]"),
            GoalTestError::StopWeights => write!(f, "a stopping weight or bias that is not finite"),
            GoalTestError::StopFeatures { got, want } => {
                write!(f, "{got} stopping features for {want} weights")
            }
            GoalTestError::StopScore => write!(f, "a stopping score that is not finite"),
            GoalTestError::Caller(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for TransformError {}
impl std::error::Error for DefinitionError {}
impl std::error::Error for LimitError {}
impl std::error::Error for GoalTestError {}

impl From<ScorerError> for TransformError {
    fn from(e: ScorerError) -> TransformError {
        TransformError::Scorer(e)
    }
}

impl From<DefinitionError> for TransformError {
    fn from(e: DefinitionError) -> TransformError {
        TransformError::Definition(e)
    }
}

impl From<LimitError> for TransformError {
    fn from(e: LimitError) -> TransformError {
        TransformError::Limit(e)
    }
}

impl From<StateError> for TransformError {
    fn from(e: StateError) -> TransformError {
        TransformError::State(e)
    }
}
