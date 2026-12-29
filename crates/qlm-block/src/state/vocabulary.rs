//! What typed state is made of: node kinds, provenance, edges, budgets and refusals.

/// A token id. The end-of-sentence token is `vocab_size` (one past the last word).
pub type Token = i64;

/// An index of a node in a working graph (one node per token occurrence).
pub type NodeId = usize;

/// An interned relation, attribute or dense type name.
pub type TypeId = u16;

/// What a working-graph node stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum NodeKind {
    /// One token occurrence (the only kind [`Graph::add`] creates).
    #[default]
    Token,
    Sentence,
    Entity,
    Quantity,
    Collection,
    Event,
    /// The result of a transformation (an ALU operation or a capability call).
    Result,
    Goal,
    /// An occurrence of a model-graph capability in the working state.
    Capability,
    /// One settled read's support for the value it read under one identity assignment (several candidates for a
    /// mention): the value, the candidates taken, and what it was derived from. Derived, read only as a read's
    /// account.
    Support,
    /// One word as written, shared by every occurrence of it: the content name of the word and its surface
    /// ([`Graph::surface`]). Never a referent.
    Form,
    /// One clause of a completed sentence: its Tokens, in order, by its member edges. Its provenance's `op` says
    /// where its boundaries came from. Derived from the Tokens.
    Clause,
}

/// The content identity of an immutable model-graph object (for a capability, its
/// `qlm_program::capability::Id` bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModelRef(pub [u8; 32]);

/// How a node's content was obtained.
///
/// One vocabulary with the execution labels of `qlm_program::modes::Mode`: the four ways an
/// executed value can be obtained (supplied, acquired, verified, unverified-native) have the same
/// names and meanings here, and a node also records the two ways a value is obtained without
/// execution (statistical, observed). An executed value written to the graph keeps its label
/// (`qlm_block::labelled::provenance` is the one mapping), so a substituted value is never written
/// as supplied or acquired.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Estimated statistically (a read, a learned scorer).
    Statistical,
    /// Computed by supplied machinery (the ALU), declared as given and never learned.
    Supplied,
    /// Computed by an acquired capability's program, executed exactly.
    Acquired,
    /// Computed for an acquired capability by a primitive whose equality with the capability's
    /// program is recorded as proved, on arguments inside the proof's domain.
    Verified,
    /// Computed for an acquired capability (or a callable) by a primitive standing in for it with
    /// no proof.
    UnverifiedNative,
    /// Stated in the input text.
    Observed,
    /// Written by an experimenter's edit of the graph between pushes (an intervention), neither said by the text nor
    /// computed by the model.
    Intervention,
}

impl Mode {
    /// Every mode, in a fixed order.
    pub const ALL: [Mode; 7] = [
        Mode::Statistical,
        Mode::Supplied,
        Mode::Acquired,
        Mode::Verified,
        Mode::UnverifiedNative,
        Mode::Observed,
        Mode::Intervention,
    ];

    /// The mode's name (the execution labels use the same names).
    pub const fn name(self) -> &'static str {
        match self {
            Mode::Statistical => "statistical",
            Mode::Supplied => "supplied",
            Mode::Acquired => "acquired",
            Mode::Verified => "verified",
            Mode::UnverifiedNative => "unverified-native",
            Mode::Observed => "observed",
            Mode::Intervention => "intervention",
        }
    }

    /// The mode named `s` (`None`: no such mode).
    pub fn from_name(s: &str) -> Option<Mode> {
        Mode::ALL.into_iter().find(|m| m.name() == s)
    }
}

/// What produced a node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Provenance {
    pub mode: Mode,
    /// The model-graph object that produced it (a capability), if any.
    pub by: Option<ModelRef>,
    /// The operation's name (an ALU operation, a read), for tracing.
    pub op: String,
}

/// One typed edge. `qualifier`: an optional interned name that refines the relation (an identity candidate's
/// evidence kind, for instance). It is not part of the edge's identity: a relation's writer keeps at most one edge per
/// (source, relation, target), and the relation's owner declares the closed set of qualifiers it may carry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge {
    pub rel: TypeId,
    pub dst: NodeId,
    pub weight: f64,
    pub qualifier: Option<TypeId>,
}

impl knotrail::linked::Link for Edge {
    fn target(&self) -> NodeId {
        self.dst
    }
    fn set_target(&mut self, target: NodeId) {
        self.dst = target;
    }
}
impl knotrail::linked::Related for Edge {
    type Kind = TypeId;
    fn kind(&self) -> TypeId {
        #[cfg(test)]
        super::offset_tests::EVALUATIONS.with(|count| count.set(count.get() + 1));
        self.rel
    }
}

/// Bounds on typed state (caller-supplied; no defaults that hide limits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateBudgets {
    /// Nodes of any kind other than Token.
    pub max_nodes: usize,
    /// Edges out of one node.
    pub max_edges: usize,
    /// Dense feature values (`f64`s, rows × width) stored on the scope's nodes (`crate::state::dense`). 0 refuses every
    /// dense write.
    pub max_dense_values: usize,
}

/// Why a typed-state operation was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StateError {
    /// Typed state was used before [`Graph::set_state_budgets`].
    NoBudgets,
    /// A budget would be exceeded (the bound is named).
    Budget(&'static str),
    /// A node id outside the graph.
    NoNode(NodeId),
    /// A weight that is not finite.
    Weight,
    /// The requested positive depth has no current occurrence projection.
    OccurrenceNotPrepared,
    /// A write that is not well formed (named), e.g. an item whose operands are not yet written.
    Malformed(&'static str),
}
