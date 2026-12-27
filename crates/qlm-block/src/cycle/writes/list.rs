//! What a write list holds: the places it names, its writes, its refusals and what applying it changed.

use super::*;

/// The attribute an Entity node carries its word in.
pub const ENTITY_WORD: &str = "token";

/// A node a write names.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Place {
    /// The Token node of the word being accepted (refused where no word is being accepted).
    Token,
    /// The Token node `k` words before the accepted one (k >= 1; refused where no word is being accepted or the
    /// document holds fewer). Resolved to its node id when the list is applied: what was written names that id.
    Earlier(usize),
    /// A node already on the graph.
    Node(NodeId),
    /// The `i`-th node this list adds ([`GraphWrite::Node`], counted from 0), added by an earlier write of it.
    New(usize),
}

/// One write of a list.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphWrite {
    /// Add a node of `kind` with `provenance`; the writes after it name it [`Place::New`]. Token nodes are refused:
    /// the document adds them, in order.
    Node {
        kind: NodeKind,
        provenance: Provenance,
    },
    /// An edge `from --relation--> to` with `weight`, added beside any other `relation` edges out of `from`.
    ///
    /// **The pin (C1 contract, S3 §3).** Depending on an identified mention depends on what it is now. A `derived_from`
    /// or `identity.use` edge to a node with a current identity revision
    /// ([`identity::revision`]) also writes `from --derived_from--> revision`, the revision current when the list
    /// applies it: the one the consumer read. A later re-point supersedes that revision, so the consumer is no longer
    /// eligible ([`crate::cycle::selection::is_eligible`]) while the pin still names what it read. Each pin is reported
    /// in [`AppliedWrites::pins`] and counted in the edge budget.
    Edge {
        from: Place,
        relation: String,
        to: Place,
        weight: f64,
    },
    /// Every `relation` edge out of `from` is removed (none: nothing to remove). Edges a later write of the
    /// same list adds out of `from` take the room these held.
    RemoveEdges { from: Place, relation: String },
    /// Mark an authorised slot version retired and release any value it holds, together.
    RetireSlot(SlotRetirement),
    /// Add the form node of a word; the writes after it name it [`Place::New`]. Only the lexical writer
    /// ([`crate::lexical::write_occurrence`]) supplies one.
    Form(LexicalIdentity),
    /// Attribute `name` of the node at `at` is set to `value` (attributes take no budget).
    Attr {
        at: Place,
        name: String,
        value: Value,
    },
    /// Dense row `name` of the node at `at` is set to `values` (declared, as values, at their width if the type is
    /// new; finite values only).
    Row {
        at: Place,
        name: String,
        values: Vec<f64>,
    },
    /// The whole identity set of the mention at `mention` ([`crate::cycle::identity`]), as a new **identity revision** (C2,
    /// S3 §3): a node of [`identity::REVISION_KIND`] holding one edge to each candidate, weighted by the evidence's
    /// strength (finite, above zero, unnormalised) and qualified by its kind, `state_of` its mention, and
    /// superseding the mention's previous revision (`version_of`), which keeps its set. The mention's one `identity`
    /// edge moves to the new revision. Nothing is replaced in place: what a consumer read stays readable. Refused: an empty set, a candidate named twice, a candidate of a kind outside
    /// [`CANDIDATE_KINDS`], the mention as its own candidate, and a set that would close a cycle over
    /// [`DEPENDENCY`].
    /// The write also retires the mention's pending identity ([`GraphWrite::Pending`]).
    Identity {
        mention: Place,
        candidates: Vec<(Place, f64, IdentityReason)>,
    },
    /// The node at `at` waits in `scope` (a Sentence) for `role`: the text implies it and has not supplied it. The
    /// write that binds the role retires it in the same list. Refused: a scope of another kind, a role the node
    /// already waits for, and a pending identity on a node that has an identity set.
    Pending {
        at: Place,
        scope: Place,
        role: PendingRole,
    },
}

/// Why a list was refused (nothing was written).
#[derive(Clone, Debug, PartialEq)]
pub enum WriteRefusal {
    /// The caller refused validation of a dependency before any write.
    Traversal(crate::cycle::selection::EligibilityError),
    /// Structural relations belong to the document token writer.
    ReservedSequence,
    /// Forms and their edges belong to the lexical writer.
    ReservedLexical,
    /// Only the owning writer may detach history or a dependency.
    ProtectedRelation(String),
    /// A budget of the graph would be exceeded (named).
    Budget(&'static str),
    /// An edge names a node that is not on the graph.
    NoNode(NodeId),
    /// A write names the accepted word's Token, or one before it, where no word is being accepted or the
    /// document holds fewer Tokens.
    NoToken,
    /// An edge weight or a row value that is not finite.
    Weight,
    /// A row whose width is not its type's, or whose type holds log-values.
    RowWidth(String),
    /// An attribute names a node that is not on the graph.
    NoReference,
    /// A node of a kind a list cannot add bare (Token nodes are the document's, a Form needs its identity).
    Kind(NodeKind),
    /// A write names a node the list has not added yet ([`Place::New`]).
    NoNew(usize),
    /// An identity write is malformed ([`crate::cycle::identity`]).
    Identity(IdentityRefusal),
    /// The list would make a node depend on itself over [`DEPENDENCY`].
    Cycle,
    /// A write of joined list `list` names a node that list has not added yet ([`join_scoped`]): a fresh-node
    /// reference never reaches another list's nodes.
    NoLocalNew { list: usize, index: usize },
    /// The graph refused otherwise.
    State(StateError),
}

impl std::fmt::Display for WriteRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WriteRefusal::ProtectedRelation(name) => write!(f, "cannot clear protected relation {name}"),
            WriteRefusal::Traversal(reason) => reason.fmt(f),
            WriteRefusal::ReservedSequence => write!(f,"reserved sequence relation"),
            WriteRefusal::ReservedLexical => write!(f, "reserved lexical write"),
            WriteRefusal::Budget(b) => write!(f, "graph writes refused: budget {b}"),
            WriteRefusal::NoNode(n) => write!(f, "graph writes refused: no node {n}"),
            WriteRefusal::NoToken => write!(f, "graph writes refused: no word is being accepted"),
            WriteRefusal::Weight => write!(f, "graph writes refused: a value that is not finite"),
            WriteRefusal::RowWidth(r) => {
                write!(
                    f,
                    "graph writes refused: row {r} is not of its type's width or range"
                )
            }
            WriteRefusal::NoReference => {
                write!(
                    f,
                    "graph writes refused: an attribute names a node that is not on the graph"
                )
            }
            WriteRefusal::Kind(k) => {
                write!(f, "graph writes refused: a list cannot add a {k:?} node")
            }
            WriteRefusal::NoNew(i) => {
                write!(
                    f,
                    "graph writes refused: new node {i} is named before it is added"
                )
            }
            WriteRefusal::Identity(e) => write!(f, "graph writes refused: {e}"),
            WriteRefusal::Cycle => write!(
                f,
                "graph writes refused: a node would depend on itself (derived_from or identity)"
            ),
            WriteRefusal::NoLocalNew { list, index } => write!(
                f,
                "graph writes refused: settlement {list} names its new node {index} before adding it"
            ),
            WriteRefusal::State(e) => write!(f, "graph writes refused: {e:?}"),
        }
    }
}

pub(super) fn state(e: StateError) -> WriteRefusal {
    match e {
        StateError::Budget(b) => WriteRefusal::Budget(b),
        StateError::NoNode(n) => WriteRefusal::NoNode(n),
        StateError::Weight => WriteRefusal::Weight,
        e => WriteRefusal::State(e),
    }
}

/// What a list wrote, in order, every node by its id: the nodes it added (kind, node), its edges (from,
/// relation, to, weight), the relations it cleared (node, relation), the attributes it set
/// (node, name, value) and the rows it set (node, name). Kept by the caller for traces and replay.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AppliedWrites {
    pub nodes: Vec<(NodeKind, NodeId)>,
    pub edges: Vec<(NodeId, String, NodeId, f64)>,
    pub removed: Vec<(NodeId, String)>,
    pub attrs: Vec<(NodeId, String, Value)>,
    pub rows: Vec<(NodeId, String)>,
    /// Each identity set written: the mention and its candidates (node, weight, reason).
    pub identities: Vec<(NodeId, Vec<(NodeId, f64, IdentityReason)>)>,
    /// Each identity revision written, in order: (mention, revision node) (C2, S3 §3).
    pub revisions: Vec<(NodeId, NodeId)>,
    /// Each revision a `derived_from` edge pinned beside it, in order: (consumer, revision) ([`GraphWrite::Edge`]).
    pub pins: Vec<(NodeId, NodeId)>,
    /// Each role a node was set to wait for: (node, scope, role).
    pub pending: Vec<(NodeId, NodeId, PendingRole)>,
    /// Each pending role a write retired by binding it: (node, role).
    pub bound: Vec<(NodeId, PendingRole)>,
}

impl AppliedWrites {
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
            && self.edges.is_empty()
            && self.removed.is_empty()
            && self.attrs.is_empty()
            && self.rows.is_empty()
            && self.identities.is_empty()
            && self.revisions.is_empty()
            && self.pins.is_empty()
            && self.pending.is_empty()
            && self.bound.is_empty()
    }

    /// Adds what another list wrote after this one's.
    pub fn extend(&mut self, other: AppliedWrites) {
        self.nodes.extend(other.nodes);
        self.edges.extend(other.edges);
        self.removed.extend(other.removed);
        self.attrs.extend(other.attrs);
        self.rows.extend(other.rows);
        self.identities.extend(other.identities);
        self.revisions.extend(other.revisions);
        self.pins.extend(other.pins);
        self.pending.extend(other.pending);
        self.bound.extend(other.bound);
    }
}

/// A source of edges while a list is checked: a node on the graph, or a node the list adds.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Source {
    Old(NodeId),
    Fresh(usize),
}
