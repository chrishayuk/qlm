//! One derived index per graph. A client can remember a successful
//! validation only with its own private marker. Any relevant mutation
//! of the inputs invalidates the group. No model decisions are stored.
use super::{Graph, NodeId, TypeId};
use std::{any::TypeId as Kind, collections::BTreeSet};

#[derive(Clone, Debug)]
pub(super) struct Validation {
    tag: Kind,
    prefix: usize,
    mapping: std::sync::Arc<()>,
    roots: BTreeSet<NodeId>,
    inputs: BTreeSet<NodeId>,
    edges: &'static [&'static str],
    reverse: &'static str,
}

impl Validation {
    fn same_types(&self, g: &Graph) -> bool {
        g.types
            .prefixes
            .get(self.prefix)
            .is_some_and(|id| std::sync::Arc::ptr_eq(id, &self.mapping))
    }
}
impl Graph {
    /// Install a group of positive proofs, valid only on this graph.
    /// Roots subscribe to outgoing edges. Inputs also subscribe to
    /// attributes and the specified incoming relation, which must be
    /// empty at admission. Retain at most two marks per resident node.
    pub fn remember_checked<T: 'static>(
        &mut self,
        _tag: T,
        roots: &BTreeSet<NodeId>,
        inputs: &BTreeSet<NodeId>,
        edges: &'static [&'static str],
        reverse: &'static str,
    ) {
        if !self.state.regions.is_empty()
            || roots.is_empty()
            || roots.iter().chain(inputs).any(|&n| n >= self.len())
            || self.types.get(reverse).is_some_and(|ty| {
                inputs
                    .iter()
                    .any(|&n| self.incoming_sources(n, ty).len() > 0)
            })
        {
            return;
        }
        let Some(mapping) = self.types.prefixes.last().cloned() else {
            return;
        };
        let prefix = self.types.len() - 1;
        let tag = Kind::of::<T>();
        if self
            .state
            .validation
            .as_ref()
            .is_some_and(|v| !v.same_types(self))
        {
            self.state.validation = None;
        }
        let index = self.state.validation.get_or_insert_with(|| Validation {
            tag,
            prefix,
            mapping: mapping.clone(),
            roots: Default::default(),
            inputs: Default::default(),
            edges,
            reverse,
        });
        if index.tag == tag && index.edges == edges && index.reverse == reverse {
            index.prefix = prefix;
            index.mapping = mapping;
            index.roots.extend(roots);
            index.inputs.extend(inputs);
        }
    }
    /// A hit is meaningful only under the contract of the private marker.
    pub fn checked<T: 'static>(&self, _tag: T, n: NodeId) -> bool {
        self.state
            .validation
            .as_ref()
            .is_some_and(|v| v.tag == Kind::of::<T>() && v.same_types(self) && v.roots.contains(&n))
    }
    pub(super) fn changed_attr(&mut self, n: NodeId) {
        if self
            .state
            .validation
            .as_ref()
            .is_some_and(|v| v.inputs.contains(&n) || v.roots.contains(&n))
        {
            self.state.validation = None;
        }
    }
    pub(super) fn changed_edge(&mut self, n: NodeId, rel: TypeId, dst: NodeId) {
        if self.state.validation.as_ref().is_some_and(|v| {
            !v.same_types(self)
                || usize::from(rel) >= self.types.len()
                || (v.edges.contains(&self.types.name(rel))
                    && (v.roots.contains(&n) || v.inputs.contains(&n)))
                || (self.types.name(rel) == v.reverse && v.inputs.contains(&dst))
        }) {
            self.state.validation = None;
        }
    }
}

#[test]
fn a_proof_belongs_to_one_type_prefix_and_one_validation_rule() {
    use crate::{Mode, NodeKind, Predict, Provenance, StateBudgets};
    struct Read;
    struct Other;
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 5,
        max_edges: 6,
        max_dense_values: 0,
    });
    for _ in 0..3 {
        g.add_node(
            NodeKind::Event,
            Provenance {
                mode: Mode::Supplied,
                by: None,
                op: "test".into(),
            },
        )
        .unwrap();
    }
    let mut alternate = g.types.clone();
    let read = g.types.id("read");
    let other = g.types.id("other");
    alternate.id("other");
    alternate.id("read");
    assert_eq!(alternate.len(), g.types.len());
    g.add_edge(0, read, 1, 1.).unwrap();
    let install =
        |g: &mut Graph| g.remember_checked(Read, &[0].into(), &[1].into(), &["read"], "next");
    install(&mut g);
    assert!(g.checked(Read, 0));
    assert!(!g.checked(Other, 0));
    assert!(!g.checked(Read, 1));
    let mut fork = g.clone();
    let original = std::mem::replace(&mut fork.types, alternate);
    assert!(!fork.checked(Read, 0));
    fork.set_edge(0, other, 2, 1.).unwrap();
    fork.types = original;
    assert!(!fork.checked(Read, 0));
    let mut fork = g.clone();
    let later = fork.types.id("next");
    assert!(fork.checked(Read, 0));
    fork.add_edge(2, later, 1, 1.).unwrap();
    assert!(!fork.checked(Read, 0));
    install(&mut fork);
    assert!(!fork.checked(Read, 0));
    fork.remove_edges(2, later).unwrap();
    assert!(!fork.checked(Read, 0));
    install(&mut fork);
    assert!(fork.checked(Read, 0));
    fork.set_edge(0, read, 2, 1.).unwrap();
    assert!(!fork.checked(Read, 0));
    assert!(g.checked(Read, 0));
}
