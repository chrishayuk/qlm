//! **Graph-write lists.** What an operator may ask to be written when a word is accepted, beside its rows on
//! the word's Token ([`super::Settlement`]): a list of [`GraphWrite`]s, applied by [`apply_operator_writes`], the one
//! routine every settlement's write goes through. Not every write of a push is a settlement's: the exceptions are
//! listed at [`crate::compose::ComposedSession::last_writes`].
//!
//! A write list is **not** an effect ([`crate::effects`]): it has no content id, no roles and no state versions.
//! It adds nodes, adds or removes edges, sets attributes and sets dense rows, nothing else. A
//! node the list adds is named by the writes after it as [`Place::New`]. There is no edge overwrite: a relation
//! that changes is a new version node (see [`crate::slots::versions`]), and moving a pointer to it is an explicit
//! [`GraphWrite::RemoveEdges`] then [`GraphWrite::Edge`]. A set attribute or row is an overwrite: the old value is
//! gone, not superseded by a new version.
//!
//! **All or nothing.** Every write is checked before the first one is made: against the graph's budgets in force
//! (new nodes, the edges each source node would hold at every point of the list, new dense values), that every node
//! it writes on is writable in the open scope, that an attribute's node reference names a node, and that a row has
//! its type's width and finite values (and that two rows of a type the list declares agree on its width; rows on
//! nodes the list adds count against the dense budget). A refusal names its cause and leaves the graph as it was. The
//! list has no bound of its own: the budgets bound it.
//!
//! **One list per settlement.** Every settlement of one accepted word, rows included, is folded into ONE list applied
//! once ([`crate::compose::steps::write`]): a later step's refused write leaves an earlier step's writes unmade. A
//! spelled word's rows are written on its Goal, inside the word's region, after the spelling advances and before
//! the word's settlements (the region, with them, is released when the word ends), and a read's choice is written in the read phase
//! ([`crate::cycle::selection::commit`]); each is one list of its own, recorded
//! ([`crate::compose::ComposedSession::last_writes`], [`crate::compose::ComposedSession::last_read_writes`]).
//!
//! **Replay (`Place::Earlier`).** The session's log records the pushed ids, never a write list or a `k back`: a
//! replay re-executes every push on the append-only Token sequence, so `Earlier(k)` resolves to the same Token node
//! on replay as it did when first applied (Tokens are never removed or reordered; a reconstruction preserves their
//! logical identities).

mod acyclic;
use super::identity::reference::ObservedHead;
use super::identity::{
    self, IdentityReason, IdentityRefusal, PendingRole, CANDIDATE_KINDS, DEPENDENCY,
    PENDING_SCOPE_KINDS,
};
use super::selection::names::{AWAITS, DERIVED_FROM, IDENTITY};
use crate::effects::state::names::{STATE_OF, VERSION_OF};
use crate::lexical::{LexicalIdentity, RESERVED};
use crate::slots::versions::{
    names::{RETIRED, VALUE_OF},
    SlotRetirement,
};
use identity::REVISION_EXTRA_EDGES;
use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, NodeKind, Provenance, StateError, TypedWrite};
use std::collections::{BTreeMap, BTreeSet};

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
    /// eligible ([`super::selection::is_eligible`]) while the pin still names what it read. Each pin is reported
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
    /// The whole identity set of the mention at `mention` ([`super::identity`]), as a new **identity revision** (C2,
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
    Traversal(super::selection::EligibilityError),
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
    /// An identity write is malformed ([`super::identity`]).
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

fn state(e: StateError) -> WriteRefusal {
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

    /// The record under new node ids (a region's commit renumbers its nodes): `id` maps each node, None for a node
    /// the commit released, whose entries are dropped.
    pub fn remapped(self, id: impl Fn(NodeId) -> Option<NodeId>) -> AppliedWrites {
        AppliedWrites {
            nodes: (self.nodes.into_iter())
                .filter_map(|(k, n)| Some((k, id(n)?)))
                .collect(),
            edges: (self.edges.into_iter())
                .filter_map(|(a, r, b, w)| Some((id(a)?, r, id(b)?, w)))
                .collect(),
            removed: (self.removed.into_iter())
                .filter_map(|(a, r)| Some((id(a)?, r)))
                .collect(),
            attrs: (self.attrs.into_iter())
                .filter_map(|(n, k, v)| Some((id(n)?, k, v)))
                .collect(),
            rows: (self.rows.into_iter())
                .filter_map(|(n, k)| Some((id(n)?, k)))
                .collect(),
            identities: (self.identities.into_iter())
                .filter_map(|(m, set)| {
                    let set = (set.into_iter())
                        .filter_map(|(c, w, r)| Some((id(c)?, w, r)))
                        .collect();
                    Some((id(m)?, set))
                })
                .collect(),
            revisions: (self.revisions.into_iter())
                .filter_map(|(m, r)| Some((id(m)?, id(r)?)))
                .collect(),
            pins: (self.pins.into_iter())
                .filter_map(|(c, r)| Some((id(c)?, id(r)?)))
                .collect(),
            pending: (self.pending.into_iter())
                .filter_map(|(n, sc, r)| Some((id(n)?, id(sc)?, r)))
                .collect(),
            bound: (self.bound.into_iter())
                .filter_map(|(n, r)| Some((id(n)?, r)))
                .collect(),
        }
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
enum Source {
    Old(NodeId),
    Fresh(usize),
}

/// Joins independently produced lists (one per settlement) into ONE list for one [`apply_operator_writes`], keeping each
/// list's [`Place::New`] references scoped to the list that produced them: list `k`'s `New(i)` names the `i`-th node
/// list `k` adds, never a node of another list. A reference to a node its own list has not added (yet) is refused
/// here, by list and index, before anything is applied, so an invalid local reference can never become valid
/// through an earlier list's nodes.
pub fn join_scoped<'a>(
    lists: impl IntoIterator<Item = &'a [GraphWrite]>,
) -> Result<Vec<GraphWrite>, WriteRefusal> {
    let mut out = Vec::new();
    let mut offset = 0;
    for (k, list) in lists.into_iter().enumerate() {
        let mut added = 0;
        let local = |p: &Place, added: usize| match p {
            Place::New(i) if *i < added => Ok(Place::New(offset + i)),
            Place::New(i) => Err(WriteRefusal::NoLocalNew { list: k, index: *i }),
            other => Ok(other.clone()),
        };
        for w in list {
            let w = match w {
                GraphWrite::Node { .. } | GraphWrite::Form(_) => w.clone(),
                GraphWrite::RetireSlot(r) => {
                    GraphWrite::RetireSlot(r.at(local(r.parts().0, added)?))
                }
                GraphWrite::Edge {
                    from,
                    relation,
                    to,
                    weight,
                } => GraphWrite::Edge {
                    from: local(from, added)?,
                    relation: relation.clone(),
                    to: local(to, added)?,
                    weight: *weight,
                },
                GraphWrite::RemoveEdges { from, relation } => GraphWrite::RemoveEdges {
                    from: local(from, added)?,
                    relation: relation.clone(),
                },
                GraphWrite::Attr { at, name, value } => GraphWrite::Attr {
                    at: local(at, added)?,
                    name: name.clone(),
                    value: value.clone(),
                },
                GraphWrite::Row { at, name, values } => GraphWrite::Row {
                    at: local(at, added)?,
                    name: name.clone(),
                    values: values.clone(),
                },
                GraphWrite::Identity {
                    mention,
                    candidates,
                } => GraphWrite::Identity {
                    mention: local(mention, added)?,
                    candidates: (candidates.iter())
                        .map(|(c, w, r)| Ok((local(c, added)?, *w, *r)))
                        .collect::<Result<_, WriteRefusal>>()?,
                },
                GraphWrite::Pending { at, scope, role } => GraphWrite::Pending {
                    at: local(at, added)?,
                    scope: local(scope, added)?,
                    role: *role,
                },
            };
            if matches!(w, GraphWrite::Node { .. } | GraphWrite::Form(_)) {
                added += 1;
            }
            out.push(w);
        }
        offset += added;
    }
    Ok(out)
}

/// Applies `writes` to `g` in order, with `token` the accepted word's Token node, if a word is being accepted
/// (see the module docs). Each node a write names is resolved to its id first, and the edges every node would hold
/// at any point of the list are checked against the budget before anything is written.
pub fn apply_operator_writes(
    g: &mut Graph,
    token: Option<NodeId>,
    writes: &[GraphWrite],
) -> Result<AppliedWrites, WriteRefusal> {
    apply_checked(g, token, writes, &mut |_, _| Ok(()), None)
}

pub(crate) fn inspect_head(
    g: &Graph,
    n: NodeId,
    held: u64,
    charge: &mut super::selection::Visit<'_>,
    single: Option<&mut BTreeMap<NodeId, NodeId>>,
) -> Result<ObservedHead, super::selection::EligibilityError> {
    charge(1, held)?;
    // A direct dependency on a revision is already pinned. Cache
    // the classification too, including a miss on an Event.
    let cost = identity::revision_cost(g, n);
    if cost != 0 {
        charge(cost, held)?;
    }
    let pin = if cost != 0 && identity::is_revision(g, n) {
        None
    } else {
        identity::observed_history(
            g,
            n,
            &mut |reads, extra| charge(reads, held + extra),
            single,
        )?
        .first()
        .copied()
    };
    Ok(ObservedHead { owner: n, pin })
}

pub(super) fn apply_checked(
    g: &mut Graph,
    token: Option<NodeId>,
    writes: &[GraphWrite],
    charge: &mut super::selection::Visit<'_>,
    single: Option<&mut BTreeMap<NodeId, NodeId>>,
) -> Result<AppliedWrites, WriteRefusal> {
    apply_typed(
        &mut TypedWrite::direct(g),
        token,
        writes,
        charge,
        single,
        &[],
    )
}

// A reversible edit uses the ordinary writer, including its preflight,
// pins and cycle checks. The observer reports the subset of admitted
// reads spent in preflight. Each reservation precedes the graph access.
pub(crate) fn apply_edit(
    g: &mut TypedWrite<'_>,
    writes: &[GraphWrite],
    work: &mut super::Physical,
    pins: &[ObservedHead],
    pay: &mut super::selection::Visit,
) -> Result<AppliedWrites, WriteRefusal> {
    let (prior, remaining) = g.scratch();
    let caller = prior - g.retained();
    let result = apply_typed(
        g,
        None,
        writes,
        &mut |reads, extra| {
            if extra > remaining {
                return Err(super::selection::EligibilityError::Budget);
            }
            pay(reads, prior + extra)?;
            work.nodes_read += reads;
            work.held = work.held.max(prior + extra);
            Ok(())
        },
        None,
        pins,
    );
    // Emission has dropped the head map. Keep only caller state and undo.
    g.reserve_scratch(caller).map_err(state)?;
    result
}

fn apply_typed(
    g: &mut TypedWrite<'_>,
    token: Option<NodeId>,
    writes: &[GraphWrite],
    charge: &mut super::selection::Visit<'_>,
    single: Option<&mut BTreeMap<NodeId, NodeId>>,
    pins: &[ObservedHead],
) -> Result<AppliedWrites, WriteRefusal> {
    for write in writes {
        if let GraphWrite::Edge { relation, .. } | GraphWrite::RemoveEdges { relation, .. } = write
        {
            if relation.starts_with("sequence.") {
                return Err(WriteRefusal::ReservedSequence);
            }
        }
        let lexical = match write {
            GraphWrite::Form(_) => true,
            GraphWrite::Edge { relation: name, .. }
            | GraphWrite::RemoveEdges { relation: name, .. }
            | GraphWrite::Attr { name, .. } => RESERVED.contains(&name.as_str()),
            _ => false,
        };
        if lexical {
            return Err(WriteRefusal::ReservedLexical);
        }
    }
    apply_writes(g, token, writes, charge, single, pins)
}

/// Only the token writer supplies these endpoints. No caller-provided relation names.
pub(crate) fn write_sequence(
    g: &mut Graph,
    n: NodeId,
    previous: Option<NodeId>,
    membership: Option<(NodeId, usize)>,
) -> Result<AppliedWrites, WriteRefusal> {
    use qlm_wgraph::sequence::{IN_SENTENCE, PRECEDES};
    // Standalone stage documents have no sentence model. All pushes
    // link successive occurrences through the same transaction.
    let mut writes = vec![];
    if let Some((sentence, position)) = membership {
        writes.push(GraphWrite::Attr {
            at: Place::Token,
            name: crate::token_graph::POSITION.into(),
            value: qlm_alu::Value::int(position as u64),
        });
        writes.push(GraphWrite::Edge {
            from: Place::Token,
            relation: IN_SENTENCE.into(),
            to: Place::Node(sentence),
            weight: 1.0,
        });
    }
    if let Some(p) = previous {
        writes.push(GraphWrite::Edge {
            from: Place::Node(p),
            relation: PRECEDES.into(),
            to: Place::Token,
            weight: 1.0,
        });
    }
    apply_writes(
        &mut TypedWrite::direct(g),
        Some(n),
        &writes,
        &mut |_, _| Ok(()),
        None,
        &[],
    )
}

/// Applies, as one list, what the engine's own writers plan for an occurrence beside its sequence: one list per
/// writer (the lexical form today), each with its own [`Place::New`] references. Operators write through
/// [`apply_operator_writes`], which refuses these relations.
pub(crate) fn write_occurrence_lists(
    g: &mut Graph,
    lists: &[Vec<GraphWrite>],
) -> Result<AppliedWrites, WriteRefusal> {
    let joined = join_scoped(lists.iter().map(Vec::as_slice))?;
    apply_writes(
        &mut TypedWrite::direct(g),
        None,
        &joined,
        &mut |_, _| Ok(()),
        None,
        &[],
    )
}

// A detach or reattachment changes only the label of one witness.
// Removing and appending it would reorder the graph on undo. Keep the
// same two entries in the write record and the same preflight checks.
fn move_form_link(
    g: &mut TypedWrite<'_>,
    src: NodeId,
    old: &str,
    next: &GraphWrite,
    out: &mut AppliedWrites,
) -> Result<bool, WriteRefusal> {
    use crate::lexical::{DETACHED, FORM};
    let GraphWrite::Edge {
        from: Place::Node(at),
        relation: new,
        to: Place::Node(dst),
        weight,
    } = next
    else {
        return Ok(false);
    };
    if src != *at || !matches!((old, new.as_str()), (FORM, DETACHED) | (DETACHED, FORM)) {
        return Ok(false);
    }
    let Some(rel) = g.types.get(old) else {
        return Ok(false);
    };
    if !matches!(g.edges(src,rel).as_slice(),[e] if e.dst==*dst && e.weight==*weight && e.qualifier.is_none())
        || g.types
            .get(new)
            .is_some_and(|r| !g.edges(src, r).is_empty())
    {
        return Ok(false);
    }
    let label = g.intern(new).map_err(state)?;
    g.direct_graph()
        .map_err(state)?
        .relabel_edge(src, rel, label)
        .map_err(state)?;
    out.removed.push((src, old.into()));
    out.edges.push((src, new.clone(), *dst, *weight));
    Ok(true)
}

fn check_row(
    g: &Graph,
    name: &str,
    values: &[f64],
    widths: &mut BTreeMap<String, usize>,
) -> Result<(), WriteRefusal> {
    if qlm_wgraph::occurrence::FIELDS.contains(&name) {
        return Err(WriteRefusal::ProtectedRelation(name.to_owned()));
    }
    if values.is_empty() || values.iter().any(|x| !x.is_finite()) {
        return Err(match values.is_empty() {
            true => WriteRefusal::RowWidth(name.to_owned()),
            false => WriteRefusal::Weight,
        });
    }
    let declared = g.types.get(name).and_then(|t| g.dense_declared(t));
    if declared.is_some_and(|d| d != (values.len(), false)) {
        return Err(WriteRefusal::RowWidth(name.to_owned()));
    }
    // a type the list declares takes the width of its first row: every other row of it must match
    if *widths.entry(name.to_owned()).or_insert(values.len()) != values.len() {
        return Err(WriteRefusal::RowWidth(name.to_owned()));
    }
    Ok(())
}

/// Reserve only rows for one fresh Token. There is no Token node to
/// resolve until the document has released its temporary regions.
pub(crate) fn token_row_size(
    g: &Graph,
    rows: &[(String, Vec<f64>)],
) -> Result<usize, WriteRefusal> {
    let mut widths = BTreeMap::new();
    for (name, values) in rows {
        check_row(g, name, values, &mut widths)?;
    }
    Ok(widths.values().sum())
}

fn apply_writes(
    g: &mut TypedWrite<'_>,
    token: Option<NodeId>,
    writes: &[GraphWrite],
    charge: &mut super::selection::Visit<'_>,
    mut single: Option<&mut BTreeMap<NodeId, NodeId>>,
    pins: &[ObservedHead],
) -> Result<AppliedWrites, WriteRefusal> {
    let pins = |id| pins.iter().find(|p| p.owner == id).map(|p| p.pin);
    if writes.is_empty() {
        return Ok(AppliedWrites::default());
    }
    let refusal = |e| match e {
        super::selection::EligibilityError::Identity(cause) => {
            WriteRefusal::Identity(IdentityRefusal::Malformed(cause))
        }
        other => WriteRefusal::Traversal(other),
    };
    let max_edges = g.scope_budgets().map_err(state)?.max_edges;
    // One immutable preflight proof per existing dependency. Revision
    // metadata and incoming version links are protected by writable().
    // Only Identity changes a head, and emission advances it in list order.
    let mut heads = BTreeMap::new();
    let mut initial = |n, replacing: bool| -> Result<Option<NodeId>, WriteRefusal> {
        if let Some(head) = heads.get(&n) {
            return Ok(*head);
        }
        if let Some(head) = pins(n) {
            // Emission advances this map in plan order. Seed a replaced
            // owner's first predecessor even when a pin saved the walk.
            // Read-only pins stay borrowed and need no map entry.
            if replacing {
                charge(0, (heads.len() as u64 + 1) * 3).map_err(refusal)?;
                heads.insert(n, head);
            }
            return Ok(head);
        }
        let held =
            (heads.len() as u64 + 1) * 3 + single.as_ref().map_or(0, |m| 2 * (m.len() as u64 + 1));
        let head = inspect_head(g, n, held, charge, single.as_deref_mut())
            .map_err(refusal)?
            .pin;
        heads.insert(n, head);
        Ok(head)
    };
    let earlier = |k: usize| -> Result<NodeId, WriteRefusal> {
        let t = token.ok_or(WriteRefusal::NoToken)?;
        let nodes = g.token_nodes();
        let i = nodes
            .iter()
            .rposition(|&n| n == t)
            .ok_or(WriteRefusal::NoToken)?;
        (i.checked_sub(k).filter(|_| k > 0))
            .map(|j| nodes[j])
            .ok_or(WriteRefusal::NoToken)
    };
    // check: the nodes to add, and per source the edges it holds at each point of the list
    // the nodes the list adds so far (a later write may name `Place::New(i)` for i below this)
    let mut fresh = 0usize;
    // the kind of each node the list adds, in order (an identity candidate's kind is checked against it)
    let mut fresh_kinds: Vec<NodeKind> = Vec::new();
    // the identity revisions the list adds (one per identity write; never named by a place)
    let mut revisions = 0usize;
    // dependency edges the list adds, and the mentions whose identity edges it replaces
    let mut planned: Vec<(Source, &str, Source)> = Vec::new();
    let mut cleared: BTreeSet<Source> = BTreeSet::new();
    // per node, whether the list leaves it identified, and the roles it leaves it waiting for
    let mut identified: BTreeMap<Source, bool> = BTreeMap::new();
    let mut waiting: BTreeMap<(Source, PendingRole), bool> = BTreeMap::new();
    let mut held: BTreeMap<(Source, String), usize> = BTreeMap::new();
    let mut total: BTreeMap<Source, (usize, usize)> = BTreeMap::new(); // (now, peak)
                                                                       // nodes written on without an edge (attributes, rows): checked writable; new dense values
    let mut touched: BTreeSet<NodeId> = BTreeSet::new();
    let mut new_rows: BTreeSet<(Source, String)> = BTreeSet::new();
    let mut widths: BTreeMap<String, usize> = BTreeMap::new();
    let mut dense = 0usize;
    let place = |g: &Graph, fresh: usize, p: &Place| match *p {
        Place::New(i) if i < fresh => Ok(Source::Fresh(i)),
        Place::New(i) => Err(WriteRefusal::NoNew(i)),
        // the accepted word's Token must be a Token node on the graph, checked before anything is written
        Place::Token => (token.filter(|&t| g.kind(t) == Some(NodeKind::Token)))
            .map(Source::Old)
            .ok_or(WriteRefusal::NoToken),
        Place::Earlier(k) => earlier(k).map(Source::Old),
        Place::Node(n) if g.kind(n).is_some() => Ok(Source::Old(n)),
        Place::Node(n) => Err(WriteRefusal::NoNode(n)),
    };
    // The dependency pass reads revision metadata before any writes. Only
    // Identity may extend that history. Never invalidate it during application.
    let writable = |fresh, p: &Place| {
        let src = place(g, fresh, p)?;
        if let Source::Old(n) = src {
            if identity::is_revision(g, n) {
                return Err(WriteRefusal::Identity(IdentityRefusal::ProtectedRevision(
                    n,
                )));
            }
        }
        Ok(src)
    };
    let existing = |g: &Graph, src: Source, relation: Option<&str>| match src {
        Source::Fresh(_) => 0,
        Source::Old(n) => match relation {
            None => g.out_edges(n).len(),
            Some(r) => (g.types.get(r)).map_or(0, |t| g.relation_edges(n, t).len()),
        },
    };
    for w in writes {
        // the edges `src` holds of `relation` after this write, from what it held before
        let mut change = |src: Source, relation: &str, to: &dyn Fn(usize) -> usize| {
            let key = (src, relation.to_string());
            let now = *held
                .entry(key.clone())
                .or_insert_with(|| existing(g, src, Some(relation)));
            let to = to(now);
            held.insert(key, to);
            let t = total.entry(src).or_insert_with(|| {
                let e = existing(g, src, None);
                (e, e)
            });
            t.0 = t.0 + to - now;
            t.1 = t.1.max(t.0);
        };
        match w {
            GraphWrite::Edge { relation: name, .. }
            | GraphWrite::RemoveEdges { relation: name, .. }
            | GraphWrite::Attr { name, .. }
                if qlm_wgraph::occurrence::FIELDS.contains(&name.as_str()) =>
            {
                return Err(WriteRefusal::ProtectedRelation(name.clone()));
            }
            GraphWrite::Node { kind, .. } => {
                if matches!(kind, NodeKind::Token | NodeKind::Form) {
                    return Err(WriteRefusal::Kind(*kind));
                }
                fresh += 1;
                fresh_kinds.push(*kind);
            }
            GraphWrite::Form(_) => {
                fresh += 1;
                fresh_kinds.push(NodeKind::Form);
            }
            GraphWrite::Edge {
                from,
                relation,
                to,
                weight,
            } => {
                if !weight.is_finite() {
                    return Err(WriteRefusal::Weight);
                }
                if relation == IDENTITY || relation == AWAITS {
                    return Err(WriteRefusal::Identity(IdentityRefusal::NotByEdge));
                }
                let src = writable(fresh, from)?;
                let dst = if relation == VERSION_OF {
                    writable(fresh, to)?
                } else {
                    place(g, fresh, to)?
                };
                change(src, relation, &|now| now + 1);
                // depending on an identified mention depends on what it is now: the edge pins its current revision
                if relation == DERIVED_FROM || relation == identity::IDENTITY_USE {
                    let identified_now = match dst {
                        Source::Old(n) => initial(n, false)?.is_some(),
                        _ => false,
                    };
                    let identified_now = *identified.entry(dst).or_insert(identified_now);
                    if identified_now {
                        change(src, DERIVED_FROM, &|now| now + 1);
                    }
                }
                if let Some(&rel) = DEPENDENCY.iter().find(|r| **r == relation.as_str()) {
                    planned.push((src, rel, dst));
                }
            }
            GraphWrite::RemoveEdges { from, relation } => {
                if relation == IDENTITY || relation == AWAITS {
                    return Err(WriteRefusal::Identity(IdentityRefusal::NotByEdge));
                }
                let src = writable(fresh, from)?;
                if matches!(relation.as_str(), VALUE_OF | VERSION_OF | STATE_OF)
                    || DEPENDENCY.contains(&relation.as_str())
                {
                    return Err(WriteRefusal::ProtectedRelation(relation.clone()));
                }
                change(src, relation, &|_| 0);
            }
            GraphWrite::RetireSlot(retirement) => {
                let src = writable(fresh, retirement.parts().0)?;
                if let Source::Old(n) = src {
                    touched.insert(n);
                }
                change(src, VALUE_OF, &|_| 0);
            }
            GraphWrite::Attr { at, value, .. } => {
                if let Source::Old(n) = writable(fresh, at)? {
                    touched.insert(n);
                }
                if let Value::Ref(r) = value {
                    if !(r.index()).is_some_and(|m| g.kind(m).is_some()) {
                        return Err(WriteRefusal::NoReference);
                    }
                }
            }
            GraphWrite::Row { at, name, values } => {
                check_row(g, name, values, &mut widths)?;
                let src = writable(fresh, at)?;
                let has = match src {
                    Source::Old(n) => {
                        touched.insert(n);
                        (g.types.get(name)).is_some_and(|t| g.dense(n, t).is_some())
                    }
                    // a node the list adds holds no row yet
                    Source::Fresh(_) => false,
                };
                if !has && new_rows.insert((src, name.clone())) {
                    dense += values.len();
                }
            }
            GraphWrite::Identity {
                mention,
                candidates,
            } => {
                let refuse = |e| Err(WriteRefusal::Identity(e));
                if candidates.is_empty() {
                    return refuse(IdentityRefusal::Empty);
                }
                let src = writable(fresh, mention)?;
                if let Source::Old(n) = src {
                    initial(n, true)?;
                }
                let mut set: BTreeSet<Source> = BTreeSet::new();
                for (c, w, _) in candidates {
                    if !(w.is_finite() && *w > 0.0) {
                        return refuse(IdentityRefusal::Weight(*w));
                    }
                    let dst = place(g, fresh, c)?;
                    let kind = match dst {
                        Source::Old(n) => g.kind(n).expect("placed on the graph"),

                        Source::Fresh(i) => fresh_kinds[i],
                    };
                    if !CANDIDATE_KINDS.contains(&kind) {
                        return refuse(IdentityRefusal::Kind(kind));
                    }
                    if dst == src {
                        return refuse(IdentityRefusal::SelfIdentity);
                    }
                    if !set.insert(dst) {
                        return refuse(IdentityRefusal::Duplicate);
                    }
                }
                let weights: Vec<f64> = candidates.iter().map(|c| c.1).collect();
                if identity::shares(&weights).is_none() {
                    return refuse(IdentityRefusal::Unrepresentable);
                }
                // the mention holds one head edge to its new revision; the revision holds the set, its mention and
                // its predecessor (C2: identity revisions, S3 §3)
                change(src, IDENTITY, &|_| 1);
                if candidates.len() + REVISION_EXTRA_EDGES > max_edges {
                    return Err(WriteRefusal::Budget("max_edges"));
                }
                revisions += 1;
                // the set binds the mention's pending identity: that edge goes in the same list
                let waits =
                    *(waiting.entry((src, PendingRole::Identity))).or_insert_with(|| match src {
                        Source::Old(n) => identity::pending_count(g, n, PendingRole::Identity) > 0,
                        Source::Fresh(_) => false,
                    });
                if waits {
                    change(src, AWAITS, &|now| now - 1);
                    waiting.insert((src, PendingRole::Identity), false);
                }
                identified.insert(src, true);
                // the set replaces the mention's identity, the graph's and any the list planned before
                planned.retain(|e| (e.0, e.1) != (src, IDENTITY));
                cleared.insert(src);
                planned.extend(set.into_iter().map(|d| (src, IDENTITY, d)));
            }
            GraphWrite::Pending { at, scope, role } => {
                let refuse = |e| Err(WriteRefusal::Identity(e));
                let src = writable(fresh, at)?;
                let kind = match place(g, fresh, scope)? {
                    Source::Old(n) => g.kind(n).expect("placed on the graph"),

                    Source::Fresh(i) => fresh_kinds[i],
                };
                if !PENDING_SCOPE_KINDS.contains(&kind) {
                    return refuse(IdentityRefusal::ScopeKind(kind));
                }
                let has_identity = *(identified.entry(src)).or_insert_with(|| match src {
                    Source::Old(n) => {
                        (g.types.get(IDENTITY)).is_some_and(|t| !g.edges(n, t).is_empty())
                    }
                    Source::Fresh(_) => false,
                });
                if *role == PendingRole::Identity && has_identity {
                    return refuse(IdentityRefusal::Identified);
                }
                let waits = waiting.entry((src, *role)).or_insert_with(|| match src {
                    Source::Old(n) => identity::pending_count(g, n, *role) > 0,
                    Source::Fresh(_) => false,
                });
                if *waits {
                    return refuse(IdentityRefusal::AlreadyPending);
                }
                *waits = true;
                change(src, AWAITS, &|now| now + 1);
            }
        }
    }
    let retained = 3 * heads.len() as u64 + single.as_ref().map_or(0, |m| 2 * m.len() as u64);
    let cycle = acyclic::closes_cycle(g, &planned, &cleared, &mut |n, h| charge(n, retained + h))
        .map_err(refusal)?;
    if cycle {
        return Err(WriteRefusal::Cycle);
    }
    let mut room: Vec<(NodeId, usize)> = touched.into_iter().map(|n| (n, 0)).collect();
    for (src, (_, peak)) in total {
        match src {
            Source::Old(n) => room.push((n, peak.saturating_sub(g.out_edges(n).len()))),
            Source::Fresh(_) if peak > max_edges => return Err(WriteRefusal::Budget("max_edges")),
            Source::Fresh(_) => {}
        }
    }
    // Fresh mentions enter the same map only during emission. Reserve
    // before mutating even when no old source needed a history check.
    let new_heads = identified
        .iter()
        .filter(|(s, yes)| matches!(s, Source::Fresh(_)) && **yes)
        .count();
    if new_heads > 0 {
        charge(
            0,
            3 * (heads.len() as u64 + new_heads as u64)
                + single.as_ref().map_or(0, |m| 2 * m.len() as u64),
        )
        .map_err(refusal)?;
    }
    g.room_for(fresh + revisions, &room).map_err(state)?;
    g.room_for_dense(dense).map_err(state)?;
    // Planning tables have no consumer after admission. Only the head
    // map crosses into emission, where the journal grows alongside it.
    drop((
        room,
        planned,
        cleared,
        identified,
        waiting,
        held,
        fresh_kinds,
        new_rows,
        widths,
    ));
    let caller = g.scratch().0 - g.retained();
    let entries = (heads.len() as u64).saturating_add(new_heads as u64);
    g.reserve_scratch(caller.saturating_add(entries.saturating_mul(3)))
        .map_err(state)?;
    // The cycle owns one fixed identity relation, independent of the candidate data.
    if revisions > 0 {
        crate::slots::versions::declare_in(g, &[crate::slots::Declared::Identity])
            .map_err(state)?;
    }
    // write
    let mut out = AppliedWrites::default();
    let node = |g: &Graph, out: &AppliedWrites, p: &Place| match *p {
        Place::New(i) => out.nodes[i].1,
        Place::Token => token.expect("checked"),
        Place::Earlier(k) => {
            let nodes = g.token_nodes();
            let i = (nodes.iter())
                .rposition(|&n| Some(n) == token)
                .expect("checked");
            nodes[i - k]
        }
        Place::Node(n) => n,
    };
    let mut pending = writes.iter().peekable();
    while let Some(w) = pending.next() {
        if let GraphWrite::RemoveEdges {
            from: Place::Node(src),
            relation: old,
        } = w
        {
            if let Some(next) = pending.peek() {
                if move_form_link(g, *src, old, next, &mut out)? {
                    pending.next();
                    continue;
                }
            }
        }
        match w {
            GraphWrite::Node { kind, provenance } => {
                let n = g.add_node(*kind, provenance.clone()).map_err(state)?;
                out.nodes.push((*kind, n));
            }
            GraphWrite::Form(identity) => {
                let n = g
                    .add_node(NodeKind::Form, crate::lexical::provenance())
                    .map_err(state)?;
                g.direct_graph()
                    .map_err(state)?
                    .set_model_ref(n, identity.name())
                    .map_err(state)?;
                if let Some(surface) = identity.surface() {
                    g.direct_graph()
                        .map_err(state)?
                        .set_surface(n, surface)
                        .map_err(state)?;
                }
                out.nodes.push((NodeKind::Form, n));
            }
            GraphWrite::Edge {
                from,
                relation,
                to,
                weight,
            } => {
                let (src, dst) = (node(g, &out, from), node(g, &out, to));
                let r = g.intern(relation).map_err(state)?;
                g.add_edge(src, r, dst, *weight).map_err(state)?;
                out.edges.push((src, relation.clone(), dst, *weight));
                if relation == DERIVED_FROM || relation == identity::IDENTITY_USE {
                    // A fresh endpoint starts unidentified. Every old
                    // non-revision endpoint was checked before the first write.
                    if let Some(rev) = heads
                        .get(&dst)
                        .copied()
                        .unwrap_or_else(|| pins(dst).flatten())
                    {
                        // Only an Event can acquire revision-shaped metadata
                        // elsewhere in this list. Preserve that distinction.
                        if g.kind(dst) == Some(identity::REVISION_KIND)
                            && identity::is_revision(g, dst)
                        {
                            continue;
                        }
                        let pin = g.intern(DERIVED_FROM).map_err(state)?;
                        g.add_edge(src, pin, rev, 1.0).map_err(state)?;
                        out.pins.push((src, rev));
                    }
                }
            }
            GraphWrite::RetireSlot(retirement) => {
                let (at, reason) = retirement.parts();
                let version = node(g, &out, at);
                let value = Value::Int(reason.code().into());
                let attr = g.intern(RETIRED).map_err(state)?;
                g.set_attr(version, attr, value.clone()).map_err(state)?;
                out.attrs.push((version, RETIRED.into(), value));
                let relation = g.intern(VALUE_OF).map_err(state)?;
                g.remove_edges(version, relation).map_err(state)?;
                out.removed.push((version, VALUE_OF.into()));
            }
            GraphWrite::RemoveEdges { from, relation } => {
                let src = node(g, &out, from);
                if let Some(r) = g.types.get(relation) {
                    g.remove_edges(src, r).map_err(state)?;
                }
                out.removed.push((src, relation.clone()));
            }
            GraphWrite::Attr { at, name, value } => {
                let n = node(g, &out, at);
                let t = g.intern(name).map_err(state)?;
                g.set_attr(n, t, value.clone()).map_err(state)?;
                out.attrs.push((n, name.clone(), value.clone()));
            }
            GraphWrite::Row { at, name, values } => {
                let n = node(g, &out, at);
                let t = g
                    .direct_graph()
                    .map_err(state)?
                    .declare_dense(name, values.len())
                    .map_err(state)?;
                g.direct_graph()
                    .map_err(state)?
                    .set_dense(n, t, values)
                    .map_err(state)?;
                out.rows.push((n, name.clone()));
            }
            GraphWrite::Identity {
                mention,
                candidates,
            } => {
                let m = node(g, &out, mention);
                if identity::retire_pending(g, m, PendingRole::Identity).map_err(state)? > 0 {
                    out.bound.push((m, PendingRole::Identity));
                }
                let rel = g.types.get(IDENTITY).expect("cycle declares identity");
                // the set is a new revision of the mention's identity (C2): the previous revision keeps its set
                // and is superseded; the mention's head edge moves to the new one
                let previous = heads.get(&m).copied().flatten();
                let mode = match candidates
                    .iter()
                    .any(|c| c.2 == IdentityReason::Intervention)
                {
                    true => Mode::Intervention,
                    false => Mode::Observed,
                };
                let provenance = Provenance {
                    mode,
                    by: None,
                    op: IDENTITY.into(),
                };
                let rev = g
                    .add_node(identity::REVISION_KIND, provenance)
                    .map_err(state)?;
                let key = g
                    .intern(crate::slots::versions::names::RELATION)
                    .map_err(state)?;
                g.set_attr(rev, key, Value::Int(rel.into()))
                    .map_err(state)?;
                g.remove_edges(m, rel).map_err(state)?;
                g.add_edge(m, rel, rev, 1.0).map_err(state)?;
                let state_of = g.intern(STATE_OF).map_err(state)?;
                g.add_edge(rev, state_of, m, 1.0).map_err(state)?;
                let mut set = Vec::with_capacity(candidates.len());
                for (c, w, r) in candidates {
                    let (c, q) = (node(g, &out, c), g.intern(r.qualifier()).map_err(state)?);
                    g.add_qualified_edge(rev, rel, c, *w, Some(q))
                        .map_err(state)?;
                    set.push((c, *w, *r));
                }
                if let Some(p) = previous {
                    {
                        let version_of = g.intern(VERSION_OF).map_err(state)?;
                        g.add_edge(rev, version_of, p, 1.0)
                    }
                    .map_err(state)?;
                }
                heads.insert(m, Some(rev));
                out.revisions.push((m, rev));
                out.identities.push((m, set));
            }
            GraphWrite::Pending { at, scope, role } => {
                let (n, sc) = (node(g, &out, at), node(g, &out, scope));
                let (rel, q) = (
                    g.intern(AWAITS).map_err(state)?,
                    g.intern(role.qualifier()).map_err(state)?,
                );
                g.add_qualified_edge(n, rel, sc, 1.0, Some(q))
                    .map_err(state)?;
                out.pending.push((n, sc, *role));
            }
        }
    }
    Ok(out)
}
