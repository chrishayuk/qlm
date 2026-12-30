//! The session's working state: Token occurrences in text order, and the typed nodes, exact attributes, relations and
//! dense rows written around them. Knotrail holds the relations, attributes, rows and indexes. This module holds what
//! QLM adds: the kinds and provenance of nodes, the budgets and scopes of writes, and the Token order and lexical runs
//! that those writes keep true.
//!
//! Every node, of any kind, may also carry:
//! - **exact attributes**: one [`qlm_alu::Value`] per attribute type, indexed by value, so exact
//!   addressing finds the nodes holding a value without scanning;
//! - **edges** `(relation, target, weight)`, indexed in reverse, so a relation can be read in
//!   either direction;
//! - **provenance**: what produced the node and in which execution mode.
//!
//! Identity is shared with the computation crates: a node's index is the `NodeId` of this graph,
//! and `qlm_alu::NodeId::from_index` and [`Graph::resolve`] convert it exactly to and from
//! [`qlm_alu::NodeId`] (`Value::Ref`, `qlm_program::store::Address::Node`). Objects of the immutable model
//! graph (capabilities, learned tables) are referred to by their content hash, [`ModelRef`].
//!
//! Bounds: non-token nodes, edges and dense values are bounded by caller-supplied [`StateBudgets`]; a graph whose
//! budgets were never set refuses typed writes rather than assume a limit. Attribute writes
//! *set* (an exact value replaces the previous one); edge writes either add or set (replace every
//! edge of that relation from the source), as slot state needs.

use knotrail::postings::Postings;
use qlm_alu::Value as Exact;

mod dense;
mod difference;
mod edges;
mod graph;
mod journal;
mod node;
mod region;
pub mod runs;
pub mod sequence;
mod validation;
pub use validation::Watched;
mod vocabulary;

pub use dense::DenseRows;
pub use difference::{GraphDifference, StatePart};
pub use graph::Graph;
pub use journal::{TypedWrite, WriteWork};
pub use node::Types;
pub use region::Region;
pub use vocabulary::{
    Edge, Mode, ModelRef, NodeId, NodeKind, Provenance, StateBudgets, StateError, Token, TypeId,
};

/// The relations that arrive at one node.
pub type Incoming = knotrail::linked::Incoming<TypeId, NodeId>;

/// One working graph shared by the mechanisms of one document (single-threaded: a document's
/// session is not shared across threads). Every holder reads and writes the same nodes.
pub type SharedGraph = std::rc::Rc<std::cell::RefCell<Graph>>;

/// A new shared working graph with typed-state budgets.
pub fn shared_graph(budgets: StateBudgets) -> SharedGraph {
    let mut g = Graph::new();
    g.set_state_budgets(budgets);
    std::rc::Rc::new(std::cell::RefCell::new(g))
}

/// An exact value refers to a node with `Ref`.
#[derive(Debug)]
pub(in crate::state) struct Refs;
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
pub(in crate::state) struct State {
    validation: Option<std::sync::Arc<validation::Validation>>,
    /// How much of the Token order is known from the links.
    pub(in crate::state) line: crate::state::sequence::line::Line,
    revision: u64,
    pub(in crate::state) budgets: Option<StateBudgets>,
    /// The nodes of each kind, except Tokens, which the graph lists in order itself.
    kinds: Postings<NodeKind, NodeId>,
    /// The nodes that stand for each model-graph object.
    named: Postings<ModelRef, NodeId>,
    /// Edges of every node in both directions, in insertion order and including repeats.
    pub(in crate::state) links: knotrail::linked::Linked<Edge>,
    /// (attribute type, exact value) → nodes holding it.
    pub(in crate::state) attrs: knotrail::attributes::Attributes<TypeId, Exact, Refs>,
    /// Open regions, innermost last (`crate::state::region`).
    pub(in crate::state) regions: Vec<crate::state::region::OpenRegion>,
    pub(in crate::state) next_region: u64,
    /// Dense node features (`crate::state::dense`).
    pub(in crate::state) dense: crate::state::dense::DenseState,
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

    pub(in crate::state) fn mark_write(&mut self) {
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
            if self.outgoing(n).as_slice().len().saturating_add(k) > s.budgets.max_edges {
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
        self.append_node(kind, prov)
    }

    fn append_node(&mut self, kind: NodeKind, prov: Provenance) -> Result<NodeId, StateError> {
        let s = self.scope()?;
        if kind == NodeKind::Token {
            return Err(StateError::Budget("tokens are added with Graph::add"));
        }
        if s.used >= s.budgets.max_nodes {
            return Err(StateError::Budget("max_nodes"));
        }
        let n = self.nodes.len();
        self.nodes.push(crate::state::node::Node {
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
    pub(in crate::state) fn index_node(&mut self, n: NodeId) {
        let node = &self.nodes[n];
        self.state.kinds.insert(node.kind, n);
        if let Some(object) = node.model {
            self.state.named.insert(object, n);
        }
    }

    pub(in crate::state) fn unindex_node(&mut self, n: NodeId) {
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
        if crate::state::runs::FIELDS.contains(&self.types.name(ty)) {
            return Err(StateError::Malformed("derived occurrence field"));
        }
        Ok(())
    }

    /// Sets attribute `t` of node `n` to `v` (replacing a previous value) and indexes it. A [`Exact::Ref`] must
    /// name a node in the graph (as an edge's target must), so nothing kept refers to a node that a region discards.
    pub fn set_attr(&mut self, n: NodeId, t: TypeId, v: Exact) -> Result<(), StateError> {
        self.put_free_attr(n, t, v).map(drop)
    }

    /// [`Graph::set_attr`], returning what undoes it.
    fn put_free_attr(
        &mut self,
        n: NodeId,
        t: TypeId,
        v: Exact,
    ) -> Result<knotrail::attributes::Change<TypeId, Exact>, StateError> {
        self.editable_field(t)?;
        self.exchange_attr(n, t, v)
    }

    pub(in crate::state) fn put_attr(
        &mut self,
        n: NodeId,
        t: TypeId,
        v: Exact,
    ) -> Result<(), StateError> {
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
        self.changed_attr(n, t);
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
        let mut g = Graph::new();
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
            let mut it = g.outgoing(source).visits([None, Some(selected)], start);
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
        assert_eq!(g.outgoing(usize::MAX).visits([Some(noise)], 0).len(), 0);
    }

    #[test]
    fn ordered_relation_index_tracks_duplicate_removal_relabelling_and_remapping() {
        let mut g = Graph::new();
        let limits = StateBudgets {
            max_nodes: 20,
            max_edges: 64,
            max_dense_values: 0,
        };
        g.set_state_budgets(limits);
        let rels = ["a", "b", "c", "d", "e", "empty"].map(|name| g.types.id(name));
        let check = |doc: &Graph| {
            for n in (0..=doc.len()).chain([usize::MAX]) {
                for r in rels {
                    let expected = doc.outgoing(n).as_slice().iter().filter(|e| e.rel == r);
                    let actual = doc.outgoing(n).of(r);
                    assert_eq!(actual.len(), expected.clone().count());
                    assert!(actual.eq(expected.clone()));
                    assert!(doc.outgoing(n).of(r).rev().eq(expected.rev()));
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
                    g.remove_edges(a, rel).unwrap();
                    g.add_edge(a, rel, target, i as f64).unwrap();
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
        let mut kept = g.clone();
        kept.keep_region(&region).unwrap();
        check(&kept);
        assert_eq!(
            (kept.outgoing(source).of(rels[3]))
                .map(|e| e.dst)
                .collect::<Vec<_>>(),
            vec![dest, dest]
        );
        g.discard_region(&region).unwrap();
        check(&g);
        assert_eq!(g.first_difference(&before, &|_| false), None);
        check(&before);
    }
}
