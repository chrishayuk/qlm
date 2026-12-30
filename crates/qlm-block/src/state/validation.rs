//! One derived index per graph. A client can remember a successful
//! validation only with its own private marker. Any relevant mutation
//! of the inputs invalidates the group. No model decisions are stored.
use super::{Edge, Graph, NodeId, TypeId};
use std::collections::BTreeMap;
use std::{any::TypeId as Kind, collections::BTreeSet};

/// The names a proof depends on. A write under another name leaves it standing; a write under one of these drops it,
/// also when the node had nothing under that name before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Watched {
    /// Relations out of a root or an input.
    pub edges: &'static [&'static str],
    /// The relation into an input.
    pub reverse: &'static str,
    /// Attributes of a root or an input.
    pub attributes: &'static [&'static str],
}

#[derive(Clone, Debug)]
pub(super) struct Validation {
    tag: Kind,
    /// The type ids it was made with.
    types: knotrail::names::Stamp,
    roots: BTreeMap<NodeId, Option<usize>>,
    inputs: BTreeSet<NodeId>,
    watched: Watched,
}

impl Validation {
    fn same_types(&self, g: &Graph) -> bool {
        g.types.is_known(&self.types)
    }
}
impl Graph {
    /// Install a group of positive proofs, valid only on this graph.
    /// Roots and inputs subscribe to the watched outgoing edges and
    /// attributes, inputs also to the watched incoming relation. The caller names
    /// the subset whose currency requires no existing incoming edge.
    /// Invalidate on future incoming edges to any input, including leaves.
    /// One mark per root and input. A private rule may include one exact
    /// functional edge on a root, proved during emission. Its relation
    /// must be watched. It is usable only with that same rule.
    pub fn remember_checked<T: 'static>(
        &mut self,
        _tag: T,
        roots: &BTreeMap<NodeId, Option<TypeId>>,
        inputs: &BTreeSet<NodeId>,
        watched: Watched,
        current: &BTreeSet<NodeId>,
    ) {
        if !self.state.regions.is_empty()
            || roots.is_empty()
            || roots.keys().chain(inputs).any(|&n| n >= self.len())
            || !current.is_subset(inputs)
            || roots.values().flatten().any(|&rel| {
                usize::from(rel) >= self.types.len()
                    || !watched.edges.contains(&self.types.name(rel))
            })
            || self.types.get(watched.reverse).is_some_and(|ty| {
                current
                    .iter()
                    .any(|&n| self.arrivals(n).sources(ty).len() > 0)
            })
        {
            return;
        }
        if self.types.is_empty() {
            return;
        }
        let types = self.types.stamp();
        let tag = Kind::of::<T>();
        if self
            .state
            .validation
            .as_ref()
            .is_some_and(|v| !v.same_types(self))
        {
            self.state.validation = None;
        }
        // Only this graph can supply an ordinal. Each request costs one
        // typed index probe. Even a custom marker cannot manufacture a
        // through edge, change its weight or hide duplicates.
        let links = &self.state.links;
        let index = std::sync::Arc::make_mut(self.state.validation.get_or_insert_with(|| {
            std::sync::Arc::new(Validation {
                tag,
                types: types.clone(),
                roots: Default::default(),
                inputs: Default::default(),
                watched,
            })
        }));
        if index.tag == tag && index.watched == watched {
            index.types = types;
            for (&n, &link) in roots {
                let ordinal = link.and_then(|rel| {
                    let mut slots = links.outgoing(n).expect("a checked root").slots(rel);
                    slots.next().filter(|_| slots.next().is_none())
                });
                index.roots.insert(n, ordinal);
            }
            index.inputs.extend(inputs);
        }
    }
    /// A hit is meaningful only under the contract of the private marker.
    pub fn checked<T: 'static>(&self, _tag: T, n: NodeId) -> bool {
        self.checked_link(_tag, n).is_some()
    }
    pub(crate) fn checked_link<T: 'static>(&self, _tag: T, n: NodeId) -> Option<Option<&Edge>> {
        let v = self.state.validation.as_ref()?;
        if v.tag != Kind::of::<T>() || !v.same_types(self) {
            return None;
        }
        Some(v.roots.get(&n)?.map(|i| &self.outgoing(n).as_slice()[i]))
    }
    pub(super) fn changed_attr(&mut self, n: NodeId, attribute: TypeId) {
        if self.state.validation.as_ref().is_some_and(|v| {
            !v.same_types(self)
                || usize::from(attribute) >= self.types.len()
                || (v.watched.attributes.contains(&self.types.name(attribute))
                    && (v.inputs.contains(&n) || v.roots.contains_key(&n)))
        }) {
            self.state.validation = None;
        }
    }
    pub(super) fn changed_edge(&mut self, n: NodeId, rel: TypeId, dst: NodeId) {
        self.changed_line(n, rel, dst);
        if self.state.validation.as_ref().is_some_and(|v| {
            !v.same_types(self)
                || usize::from(rel) >= self.types.len()
                // Even an unrelated deletion can shift an ordinal.
                || v.roots.get(&n).is_some_and(Option::is_some)
                || (v.watched.edges.contains(&self.types.name(rel))
                    && (v.roots.contains_key(&n) || v.inputs.contains(&n)))
                || (self.types.name(rel) == v.watched.reverse && v.inputs.contains(&dst))
        }) {
            self.state.validation = None;
        }
    }
}

#[test]
fn a_proof_belongs_to_one_type_prefix_and_one_validation_rule() {
    use crate::state::{Mode, NodeKind, Provenance, StateBudgets};
    struct Read;
    struct Other;
    const RULE: Watched = Watched {
        edges: &["read"],
        reverse: "next",
        attributes: &["ended"],
    };
    let mut g = Graph::new();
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
    assert!(g.types.get("next").is_none());
    g.remember_checked(Read, &[(0, None)].into(), &[1].into(), RULE, &[2].into());
    assert!(!g.checked(Read, 0));
    let install = |g: &mut Graph| {
        g.remember_checked(Read, &[(0, None)].into(), &[1].into(), RULE, &[1].into())
    };
    install(&mut g);
    assert!(g.checked(Read, 0));
    assert!(!g.checked(Other, 0));
    assert!(!g.checked(Read, 1));
    let mut fork = g.clone();
    let original = std::mem::replace(&mut fork.types, alternate);
    assert!(!fork.checked(Read, 0));
    fork.remove_edges(0, other).unwrap();
    fork.add_edge(0, other, 2, 1.).unwrap();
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
    fork.remove_edges(0, read).unwrap();
    fork.add_edge(0, read, 2, 1.).unwrap();
    assert!(!fork.checked(Read, 0));
    assert!(g.checked(Read, 0));
    // an attribute that no rule reads leaves the proof standing, on a root and on an input
    let mut fork = g.clone();
    let mark = fork.types.id("mark");
    let ended = fork.types.id("ended");
    for n in [0, 1] {
        fork.set_attr(n, mark, qlm_alu::Value::Bool(true)).unwrap();
        assert!(fork.checked(Read, 0));
    }
    // one that a rule reads drops it, though neither node had it when the proof was made
    for n in [0, 1] {
        let mut fork = fork.clone();
        fork.set_attr(n, ended, qlm_alu::Value::Bool(true)).unwrap();
        assert!(!fork.checked(Read, 0));
    }
    fork.set_attr(2, ended, qlm_alu::Value::Bool(true)).unwrap();
    assert!(fork.checked(Read, 0));
}
