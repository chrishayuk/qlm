//! Typed working-graph state: nodes of any kind, exact attributes, typed edges and provenance
//! (the graph-native convergence, `docs/stocktake/03-target-architecture.md` §2).
//!
//! Token nodes (added by [`Graph::add`]) carry the statistical features that lift addressing reads.
//! Every node, of any kind, may also carry:
//! - **exact attributes**: one [`qlm_alu::Value`] per attribute type, indexed by value, so exact
//!   addressing finds the nodes holding a value without scanning;
//! - **edges** `(relation, target, weight)`, indexed in reverse, so a relation can be read in
//!   either direction;
//! - **provenance**: what produced the node and in which execution mode.
//!
//! Identity is shared with the computation crates: a node's index is the `NodeId` of this graph,
//! and [`Graph::node_ref`] / [`Graph::resolve`] convert it exactly to and from
//! [`qlm_alu::NodeId`] (`Value::Ref`, `qlm_store::Address::Node`). Objects of the immutable model
//! graph (capabilities, learned tables) are referred to by their content hash, [`ModelRef`].
//!
//! Bounds: non-token nodes, edges and dense values are bounded by caller-supplied [`StateBudgets`]; a graph whose
//! budgets were never set refuses typed writes rather than assume a limit. Attribute writes
//! *set* (an exact value replaces the previous one); edge writes either add or set (replace every
//! edge of that relation from the source), as slot state needs.

use crate::basics::{NodeId, TypeId};
use crate::Graph;
use knotrail::postings::Postings;
use qlm_alu::Value as Exact;
use std::collections::HashMap;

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
        offset_tests::EVALUATIONS.with(|count| count.set(count.get() + 1));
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
    /// Dense feature values (`f64`s, rows × width) stored on the scope's nodes (`crate::dense`). 0 refuses every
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

/// One working graph shared by the mechanisms of one document (single-threaded: a document's
/// session is not shared across threads). Every holder reads and writes the same nodes.
pub type SharedGraph = std::rc::Rc<std::cell::RefCell<Graph>>;

/// A new shared working graph with typed-state budgets.
pub fn shared_graph(budgets: StateBudgets) -> SharedGraph {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, crate::Predict::Final);
    g.set_state_budgets(budgets);
    std::rc::Rc::new(std::cell::RefCell::new(g))
}

mod journal;
mod validation;
pub use journal::{TypedWrite, WriteWork};

/// An exact value refers to a node with `Ref`.
#[derive(Debug)]
pub(crate) struct Refs;
impl knotrail::attributes::Refers<Exact> for Refs {
    fn node(value: &Exact) -> Option<NodeId> {
        match value {
            Exact::Ref(node) => node.index(),
            _ => None,
        }
    }
    fn set_node(value: &mut Exact, node: NodeId) {
        *value = Exact::Ref(qlm_alu::NodeId::from_index(node));
    }
}

/// Typed state of one graph: per-node data lives on the nodes; these are the indexes.
#[derive(Clone, Debug, Default)]
pub(crate) struct State {
    validation: Option<std::sync::Arc<validation::Validation>>,
    revision: u64,
    pub(crate) budgets: Option<StateBudgets>,
    /// The nodes of each kind, except Tokens, which the graph lists in order itself.
    kinds: Postings<NodeKind, NodeId>,
    /// The nodes that stand for each model-graph object.
    named: Postings<ModelRef, NodeId>,
    /// Edges of every node in both directions, in insertion order and including repeats.
    pub(crate) links: knotrail::linked::Linked<Edge>,
    /// (attribute type, exact value) → nodes holding it.
    pub(crate) attrs: knotrail::attributes::Attributes<TypeId, Exact, Refs>,
    /// Statistical features written on typed nodes (`crate::typed_features`): type → value → nodes. Kept apart
    /// from the token index, so token prediction never reads them.
    pub(crate) typed_index: HashMap<TypeId, Postings<crate::basics::Value, NodeId>>,
    /// Open regions, innermost last (`crate::region`).
    pub(crate) regions: Vec<crate::region::OpenRegion>,
    pub(crate) next_region: u64,
    /// Dense node features (`crate::dense`).
    pub(crate) dense: crate::dense::DenseState,
}

impl Graph {
    /// Local write detector for a single request, including temporary regions.
    /// Type interning is append-only, so each new type contributes one tick.
    /// A refused typed transaction restores the previous counter. A later
    /// write can reuse a number observed before rollback for different data.
    /// Discard observations from the abandoned branch, including cached reads.
    /// This is not a semantic version and is excluded from replay equality.
    pub fn mutation_revision(&self) -> u64 {
        self.state.revision.wrapping_add(self.types.len() as u64)
    }

    pub(crate) fn mark_write(&mut self) {
        self.state.revision = self.state.revision.wrapping_add(1);
    }

    /// Sets the typed-state budgets (required before any typed write).
    pub fn set_state_budgets(&mut self, b: StateBudgets) {
        self.state.budgets = Some(b);
        self.mark_write();
    }

    /// The typed-state budgets, if set.
    pub fn state_budgets(&self) -> Option<StateBudgets> {
        self.state.budgets
    }

    /// The budgets of the current scope: the innermost open region's, or the graph's. A caller that writes several
    /// items checks them against these, so that a refusal inside a region leaves nothing half-written.
    pub fn scope_budgets(&self) -> Result<StateBudgets, StateError> {
        Ok(self.scope()?.budgets)
    }

    /// Checks, without writing, that `new_nodes` typed nodes fit and that each `(node, k)` exists
    /// and can take `k` more edges: a caller that writes several items checks first, so a refusal
    /// leaves the graph unchanged.
    /// Inside an open region the region's budgets apply, and only its nodes can take edges.
    pub fn room_for(&self, new_nodes: usize, edges: &[(NodeId, usize)]) -> Result<(), StateError> {
        let s = self.scope()?;
        if s.used.saturating_add(new_nodes) > s.budgets.max_nodes {
            return Err(StateError::Budget("max_nodes"));
        }
        for &(n, k) in edges {
            self.writable(n)?;
            if self.out_degree(n).saturating_add(k) > s.budgets.max_edges {
                return Err(StateError::Budget("max_edges"));
            }
        }
        Ok(())
    }

    fn check(&self, n: NodeId) -> Result<(), StateError> {
        if n < self.nodes.len() {
            Ok(())
        } else {
            Err(StateError::NoNode(n))
        }
    }

    /// Adds a node of a kind other than Token (tokens enter through [`Graph::add`]). It carries no
    /// statistical features and is never the current position.
    /// Inside an open region the node belongs to the region.
    pub fn add_node(&mut self, kind: NodeKind, prov: Provenance) -> Result<NodeId, StateError> {
        let s = self.scope()?;
        if kind == NodeKind::Token {
            return Err(StateError::Budget("tokens are added with Graph::add"));
        }
        if s.used >= s.budgets.max_nodes {
            return Err(StateError::Budget("max_nodes"));
        }
        let n = self.nodes.len();
        self.nodes.push(crate::node::Node {
            kind,
            prov: Some(prov),
            ..Default::default()
        });
        self.state.links.add();
        self.state.attrs.add();
        self.index_node(n);
        self.mark_write();
        Ok(n)
    }

    /// Lists typed node `n` under its kind and the object it stands for. Every node is listed where it is made or
    /// gets its final id, and unlisted before it goes.
    pub(crate) fn index_node(&mut self, n: NodeId) {
        let node = &self.nodes[n];
        self.state.kinds.insert(node.kind, n);
        if let Some(object) = node.model {
            self.state.named.insert(object, n);
        }
    }

    pub(crate) fn unindex_node(&mut self, n: NodeId) {
        let node = &self.nodes[n];
        self.state.kinds.remove(&node.kind, n);
        if let Some(object) = node.model {
            self.state.named.remove_and_release(object, n);
        }
    }

    /// Number of Entity nodes in the current graph, including open regions.
    /// Equivalent to enumerating them for admission, without collecting IDs.
    pub fn entity_count(&self) -> usize {
        let entities = self.state.kinds.bucket(&NodeKind::Entity);
        entities.map_or(0, |b| b.owners().len())
    }

    pub fn kind(&self, n: NodeId) -> Option<NodeKind> {
        self.nodes.get(n).map(|x| x.kind)
    }

    pub fn provenance(&self, n: NodeId) -> Option<&Provenance> {
        self.nodes.get(n).and_then(|x| x.prov.as_ref())
    }

    /// Records provenance on an existing node (e.g. a token node that a read wrote state onto).
    pub fn set_provenance(&mut self, n: NodeId, prov: Provenance) -> Result<(), StateError> {
        self.writable(n)?;
        self.nodes[n].prov = Some(prov);
        self.mark_write();
        Ok(())
    }

    /// Nodes of a kind, in id order.
    pub fn nodes_of(&self, kind: NodeKind) -> Vec<NodeId> {
        if kind == NodeKind::Token {
            return self.token_nodes.clone();
        }
        let nodes = self.state.kinds.bucket(&kind);
        nodes.map_or(vec![], |b| b.owners().collect())
    }

    /// Nodes that stand for model-graph object `m`, in id order.
    pub fn nodes_named(&self, m: &ModelRef) -> impl Iterator<Item = NodeId> + '_ {
        let nodes = self.state.named.bucket(m);
        nodes.into_iter().flat_map(|b| b.owners())
    }

    // Derived occurrence fields have one writer. Arbitrary uninterned ids
    // could otherwise become a reserved name at a later interning.
    fn editable_field(&self, ty: TypeId) -> Result<(), StateError> {
        if (ty as usize) >= self.types.len() {
            return Err(StateError::Malformed("unregistered field"));
        }
        if crate::occurrence::FIELDS.contains(&self.types.name(ty)) {
            return Err(StateError::Malformed("derived occurrence field"));
        }
        Ok(())
    }

    /// Sets attribute `t` of node `n` to `v` (replacing a previous value) and indexes it. A [`Exact::Ref`] must
    /// name a node in the graph (as an edge's target must), so a region commit can keep and remap it.
    pub fn set_attr(&mut self, n: NodeId, t: TypeId, v: Exact) -> Result<(), StateError> {
        self.editable_field(t)?;
        self.put_attr(n, t, v)
    }

    pub(crate) fn put_attr(&mut self, n: NodeId, t: TypeId, v: Exact) -> Result<(), StateError> {
        self.exchange_attr(n, t, v).map(drop)
    }

    fn exchange_attr(
        &mut self,
        n: NodeId,
        t: TypeId,
        v: Exact,
    ) -> Result<knotrail::attributes::Change<TypeId, Exact>, StateError> {
        self.scope()?;
        self.writable(n)?;
        if let Exact::Ref(r) = &v {
            match r.index() {
                Some(m) => self.check(m)?,
                None => {
                    return Err(StateError::Malformed(
                        "a reference that is not a node index",
                    ))
                }
            }
        }
        self.changed_attr(n);
        let change = self.state.attrs.set(n, t, v).expect("checked nodes");
        self.mark_write();
        Ok(change)
    }

    pub fn attr(&self, n: NodeId, t: TypeId) -> Option<&Exact> {
        self.state.attrs.get(n, &t)
    }

    /// The nodes whose attribute `t` equals `v`, in id order (exact addressing's index).
    pub fn with_attr(&self, t: TypeId, v: &Exact) -> Vec<NodeId> {
        self.matching_nodes(t, v).collect()
    }

    /// Visit the exact attribute index lazily, in node order.
    pub fn matching_nodes(&self, t: TypeId, v: &Exact) -> impl Iterator<Item = NodeId> + '_ {
        self.state.attrs.holders(&t, v)
    }

    /// Adds an edge `src --rel--> dst`.
    pub fn add_edge(
        &mut self,
        src: NodeId,
        rel: TypeId,
        dst: NodeId,
        weight: f64,
    ) -> Result<(), StateError> {
        self.add_qualified_edge(src, rel, dst, weight, None)
    }

    /// [`Graph::add_edge`] with a qualifier on the edge (see [`Edge`]); the same checks and budget.
    pub fn add_qualified_edge(
        &mut self,
        src: NodeId,
        rel: TypeId,
        dst: NodeId,
        weight: f64,
        qualifier: Option<TypeId>,
    ) -> Result<(), StateError> {
        self.editable_field(rel)?;
        self.append_edge(src, rel, dst, weight, qualifier).map(drop)
    }

    pub(crate) fn append_edge(
        &mut self,
        src: NodeId,
        rel: TypeId,
        dst: NodeId,
        weight: f64,
        qualifier: Option<TypeId>,
    ) -> Result<knotrail::linked::Change<Edge>, StateError> {
        let s = self.scope()?;
        self.writable(src)?;
        self.check(dst)?;
        if !weight.is_finite() {
            return Err(StateError::Weight);
        }
        if self.out_degree(src) >= s.budgets.max_edges {
            return Err(StateError::Budget("max_edges"));
        }
        let edge = Edge {
            rel,
            dst,
            weight,
            qualifier,
        };
        let change = self.state.links.link(src, edge).expect("checked ends");
        self.changed_edge(src, rel, dst);
        self.mark_write();
        Ok(change)
    }

    /// Toggle one lexical form link in place, preserving both
    /// iteration orders. Refuse an absent, ambiguous or occupied relation.
    /// No node or edge allocation is needed, even at the edge limit.
    pub fn relabel_edge(
        &mut self,
        src: NodeId,
        old: TypeId,
        new: TypeId,
    ) -> Result<(), StateError> {
        self.editable_field(old)?;
        self.editable_field(new)?;
        use crate::occurrence::{DETACHED, FORM};
        if !matches!(
            (self.types.name(old), self.types.name(new)),
            (FORM, DETACHED) | (DETACHED, FORM)
        ) || self.kind(src) != Some(NodeKind::Token)
            || !self.relation_edges(src, old).next().is_some_and(|edge| {
                self.kind(edge.dst) == Some(NodeKind::Form) && edge.qualifier.is_none()
            })
        {
            return Err(StateError::Malformed("expected a lexical form link"));
        }
        if self.relation_edges(src, new).next().is_some() {
            return Err(StateError::Malformed(
                "expected one edge and a free relation",
            ));
        }
        self.revise_edge(src, old, |e| e.rel = new)
    }

    /// Revise one uniquely identified edge in its original position. A
    /// weight change leaves the reverse index untouched. Only a change of
    /// endpoint transfers the reverse entry to another list.
    pub(crate) fn revise_edge(
        &mut self,
        src: NodeId,
        old: TypeId,
        change: impl FnOnce(&mut Edge),
    ) -> Result<(), StateError> {
        self.check(src)?;
        self.writable(src)?;
        let missing = StateError::Malformed("expected one edge and a free relation");
        let (index, before) = {
            let mut found = self.row(src).slots(old);
            let i = found.next().ok_or_else(|| missing.clone())?;
            if found.next().is_some() {
                return Err(missing);
            }
            (i, self.out_edges(src)[i])
        };
        let mut after = before;
        change(&mut after);
        self.check(after.dst)?;
        if usize::from(after.rel) >= self.types.len() || after.qualifier != before.qualifier {
            return Err(missing);
        }
        if !after.weight.is_finite() {
            return Err(StateError::Weight);
        }
        let _ = (self.state.links)
            .replace(src, index, after)
            .expect("checked ends");
        self.changed_edge(src, before.rel, before.dst);
        self.changed_edge(src, after.rel, after.dst);
        self.mark_write();
        Ok(())
    }

    /// Replaces every `rel` edge out of `src` by one edge to `dst` (an overwrite, as a slot).
    pub fn set_edge(
        &mut self,
        src: NodeId,
        rel: TypeId,
        dst: NodeId,
        weight: f64,
    ) -> Result<(), StateError> {
        let s = self.scope()?;
        self.writable(src)?;
        self.check(dst)?;
        if !weight.is_finite() {
            return Err(StateError::Weight);
        }
        // Checked before the old edges go, so a refusal keeps the old value.
        let others = self.out_degree(src) - self.relation_edges(src, rel).len();
        if others >= s.budgets.max_edges {
            return Err(StateError::Budget("max_edges"));
        }
        self.remove_edges(src, rel)?;
        self.add_edge(src, rel, dst, weight)
    }

    /// Removes every `rel` edge out of `src`; returns how many were removed (0 for a node not in the
    /// graph). Refused for a node outside the open region.
    pub fn remove_edges(&mut self, src: NodeId, rel: TypeId) -> Result<usize, StateError> {
        self.editable_field(rel)?;
        self.erase_edges(src, rel)
    }

    pub(crate) fn erase_edges(&mut self, src: NodeId, rel: TypeId) -> Result<usize, StateError> {
        (self.erase_recording(src, rel)).map(|gone| gone.map_or(0, |change| change.uses()))
    }

    fn erase_recording(
        &mut self,
        src: NodeId,
        rel: TypeId,
    ) -> Result<Option<knotrail::linked::Change<Edge>>, StateError> {
        if src >= self.nodes.len() {
            return Ok(None);
        }
        self.writable(src)?;
        let gone = self.state.links.unlink(src, rel).expect("a checked node");
        if gone.uses() == 0 {
            return Ok(None);
        }
        for edge in gone.old() {
            self.changed_edge(src, rel, edge.dst);
        }
        self.mark_write();
        Ok(Some(gone))
    }

    /// Edges out of `n` with relation `rel`, in insertion order.
    pub fn edges(&self, n: NodeId, rel: TypeId) -> Vec<Edge> {
        self.relation_edges(n, rel).copied().collect()
    }

    /// Borrow only edges of the requested relation, in insertion order.
    /// Counting or inspecting the final entry requires no temporary row.
    pub fn relation_edges(
        &self,
        n: NodeId,
        rel: TypeId,
    ) -> impl DoubleEndedIterator<Item = &Edge> + ExactSizeIterator {
        self.row(n).of(rel)
    }

    /// Borrow the requested relation types in their joint insertion order.
    /// This preserves interleaved roles and revision pins without visiting
    /// unrelated edges in the consumer.
    pub fn relations<const N: usize>(
        &self,
        n: NodeId,
        types: [TypeId; N],
    ) -> impl DoubleEndedIterator<Item = &Edge> {
        self.relation_visits(n, types.map(Some)).flatten()
    }

    /// One visit per physical edge in insertion order. Only requested
    /// relations expose an edge. A miss carries no evidence or endpoint.
    /// An absent relation id never matches.
    pub fn relation_visits<const N: usize>(
        &self,
        n: NodeId,
        types: [Option<TypeId>; N],
    ) -> impl DoubleEndedIterator<Item = Option<&Edge>> + ExactSizeIterator {
        self.relation_visits_from(n, types, 0)
    }

    /// As [`Self::relation_visits`], starting at a physical outbound
    /// edge offset. Missing nodes and offsets past the end yield nothing.
    /// Slice before filtering. Skipping mapped entries can evaluate them.
    pub fn relation_visits_from<const N: usize>(
        &self,
        n: NodeId,
        types: [Option<TypeId>; N],
        start: usize,
    ) -> impl DoubleEndedIterator<Item = Option<&Edge>> + ExactSizeIterator {
        self.row(n).visits(types, start)
    }

    /// Every edge out of `n`, in insertion order (empty for a node not in the graph).
    pub fn out_edges(&self, n: NodeId) -> &[Edge] {
        self.row(n).as_slice()
    }

    fn row(&self, n: NodeId) -> &knotrail::linked::Outgoing<Edge> {
        static EMPTY: knotrail::linked::Outgoing<Edge> = knotrail::linked::Outgoing::EMPTY;
        self.state.links.outgoing(n).unwrap_or(&EMPTY)
    }

    /// Outgoing occurrence count for scratch and traversal reservations.
    /// Includes repeats. An unknown node has no outgoing occurrences.
    pub fn out_degree(&self, n: NodeId) -> usize {
        self.out_edges(n).len()
    }

    /// Sources of `rel` edges into `n`, in insertion order.
    pub fn incoming(&self, n: NodeId, rel: TypeId) -> Vec<NodeId> {
        self.incoming_sources(n, rel).collect()
    }

    /// Reverse counterpart of [`Graph::relation_visits`]. Each matching
    /// edge yields its source, including repetitions in different roles.
    pub fn incoming_visits<const N: usize>(
        &self,
        n: NodeId,
        types: [Option<TypeId>; N],
    ) -> impl ExactSizeIterator<Item = Option<NodeId>> + '_ {
        self.reverse(n).visits(types)
    }

    /// As incoming_visits, also returning the relation of each hit.
    /// A reverse walk can then skip just the relations replaced by an edit.
    pub fn incoming_typed_visits<const N: usize>(
        &self,
        n: NodeId,
        types: [Option<TypeId>; N],
    ) -> impl ExactSizeIterator<Item = Option<(TypeId, NodeId)>> + '_ {
        self.reverse(n).typed_visits(types)
    }

    fn reverse(&self, n: NodeId) -> &crate::Incoming {
        static EMPTY: crate::Incoming = crate::Incoming::EMPTY;
        self.state.links.incoming(n).unwrap_or(&EMPTY)
    }

    /// Sources for one relation. The reverse index skips unrelated entries.
    pub fn incoming_sources(
        &self,
        n: NodeId,
        rel: TypeId,
    ) -> impl ExactSizeIterator<Item = NodeId> + '_ {
        self.reverse(n).sources(rel)
    }

    /// The shared identity of node `n` as the computation crates see it (`Value::Ref`).
    pub fn node_ref(&self, n: NodeId) -> Option<qlm_alu::NodeId> {
        (n < self.nodes.len()).then(|| qlm_alu::NodeId::from_index(n))
    }

    /// The node a computation-side reference denotes, if it is in this graph.
    pub fn resolve(&self, r: qlm_alu::NodeId) -> Option<NodeId> {
        r.index().filter(|&n| n < self.nodes.len())
    }

    /// Sets the model-graph object a node stands for (a capability occurrence).
    pub fn set_model_ref(&mut self, n: NodeId, m: ModelRef) -> Result<(), StateError> {
        self.writable(n)?;
        if let Some(old) = self.nodes[n].model.replace(m) {
            self.state.named.remove_and_release(old, n);
        }
        self.state.named.insert(m, n);
        self.mark_write();
        Ok(())
    }

    /// Gives Form `n` its surface, once: a form's identity does not change.
    pub fn set_surface(&mut self, n: NodeId, surface: &str) -> Result<(), StateError> {
        self.writable(n)?;
        let node = &mut self.nodes[n];
        if node.kind != NodeKind::Form || surface.is_empty() {
            return Err(StateError::Malformed("a surface needs a Form and a text"));
        }
        if node.surface.is_some() {
            return Err(StateError::Malformed("the Form already has a surface"));
        }
        node.surface = Some(surface.into());
        self.mark_write();
        Ok(())
    }

    /// The word that Form `n` is, as written (`None`: not a Form, or one that is no text).
    pub fn surface(&self, n: NodeId) -> Option<&str> {
        self.nodes.get(n).and_then(|x| x.surface.as_deref())
    }

    pub fn model_ref(&self, n: NodeId) -> Option<ModelRef> {
        self.nodes.get(n).and_then(|x| x.model)
    }
}

#[cfg(test)]
mod offset_tests {
    use super::*;

    // Count evaluation of the predicate, including any discarded outputs.
    std::thread_local! {
        pub(super) static EVALUATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[test]
    fn a_typed_suffix_filters_only_the_requested_physical_edges() {
        let mut g = Graph::new(&[], vec![], vec![], 0, true, crate::Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 2,
            max_edges: 32,
            max_dense_values: 0,
        });
        g.add(1);
        let source = g.token_nodes()[0];
        let noise = g.types.id("noise");
        let selected = g.types.id("selected");
        for i in 0..21 {
            let rel = if i == 17 || i == 19 { selected } else { noise };
            g.add_edge(source, rel, source, f64::from(i + 1)).unwrap();
        }

        for start in (0..=22).chain([usize::MAX]) {
            EVALUATIONS.with(|c| c.set(0));
            let mut it = g.relation_visits_from(source, [None, Some(selected)], start);
            let len = 21usize.saturating_sub(start);
            assert_eq!(it.len(), len);
            let mut offsets = start..21;
            for i in 0..len {
                let (edge, at) = if i % 2 == 0 {
                    (it.next(), offsets.next())
                } else {
                    (it.next_back(), offsets.next_back())
                };
                let at = at.unwrap();
                let expected = matches!(at, 17 | 19).then_some((at + 1) as f64);
                assert_eq!(edge.unwrap().map(|e| e.weight), expected);
                assert_eq!(it.len(), len - i - 1);
                assert_eq!(EVALUATIONS.with(|c| c.get()), i + 1);
            }
            assert!(it.next().is_none());
            assert_eq!(EVALUATIONS.with(|c| c.get()), len);
        }
        assert_eq!(
            g.relation_visits_from(usize::MAX, [Some(noise)], 0).len(),
            0
        );
    }

    #[test]
    fn ordered_relation_index_tracks_duplicate_removal_relabelling_and_remapping() {
        let mut g = Graph::new(&[], vec![], vec![], 0, true, crate::Predict::Final);
        let limits = StateBudgets {
            max_nodes: 20,
            max_edges: 64,
            max_dense_values: 0,
        };
        g.set_state_budgets(limits);
        let rels = ["a", "b", "c", "d", "e", "empty"].map(|name| g.types.id(name));
        let check = |doc: &Graph| {
            for n in (0..=doc.len()).chain([usize::MAX]) {
                assert_eq!(doc.out_degree(n), doc.out_edges(n).len());
                for r in rels {
                    let expected = doc.out_edges(n).iter().filter(|e| e.rel == r);
                    let actual = doc.relation_edges(n, r);
                    assert_eq!(actual.len(), expected.clone().count());
                    assert!(actual.eq(expected.clone()));
                    assert!(doc.relation_edges(n, r).rev().eq(expected.rev()));
                }
            }
        };
        let new = |g: &mut Graph| {
            g.add_node(
                NodeKind::Event,
                Provenance {
                    mode: Mode::Supplied,
                    by: None,
                    op: "test".into(),
                },
            )
            .unwrap()
        };
        let a = new(&mut g);
        let b = new(&mut g);
        let mut x = 11u64;
        for i in 0..256 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            let rel = rels[(x >> 32) as usize % 5];
            let target = if x & 8 == 0 { a } else { b };
            match x & 3 {
                0 => {
                    g.remove_edges(a, rel).unwrap();
                }
                1 => {
                    g.set_edge(a, rel, target, i as f64).unwrap();
                }
                2 => {
                    let _ = g.revise_edge(a, rel, |e| e.rel = rels[0]);
                }
                _ => {
                    g.add_edge(a, rel, target, i as f64).unwrap();
                }
            }
            check(&g);
        }
        let before = g.clone();
        let region = g.open_region(limits).unwrap();
        let discarded = new(&mut g);
        let source = new(&mut g);
        let dest = new(&mut g);
        for r in [rels[3], rels[1], rels[3]] {
            g.add_edge(source, r, dest, 1.).unwrap();
            g.add_edge(discarded, r, a, 1.).unwrap();
        }
        check(&g);
        let remap = g.commit_region(&region, &[source]).unwrap();
        check(&g);
        assert_eq!(remap.get(source), Some(discarded));
        assert_eq!(
            g.relation_edges(discarded, rels[3])
                .map(|e| e.dst)
                .collect::<Vec<_>>(),
            vec![source, source]
        );
        check(&before);
    }
}
