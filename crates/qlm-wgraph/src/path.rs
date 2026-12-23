//! **A weighted path**: from a node, follow named relations in order and multiply the weights of the edges taken.
//! A reached node contributes once. Convergent routes must agree on its weight. The relation names are data, so any writer of weighted edges is
//! read the same way. A relation not declared on the graph has no edges: nothing is reached.
use crate::basics::NodeId;
use crate::policies::ReadAddress;
use crate::{Address, Graph, StateError};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightedPath {
    /// The relations followed, in order (none: the start itself, with weight 1).
    pub relations: Vec<String>,
}

/// Complete support for one successful walk. No prefix escapes on failure.
#[derive(Debug, PartialEq)]
pub struct PathTrace {
    pub scores: Vec<(NodeId, f64)>,
    pub links: Vec<Support>,
}

type Support = (usize, NodeId, crate::Edge);
impl WeightedPath {
    pub fn new(relations: &[&str]) -> Self {
        WeightedPath {
            relations: relations.iter().map(|r| r.to_string()).collect(),
        }
    }

    /// Retain at most max_links directed edges across all layers. Each
    /// frontier has at most one entry per node. At a layer each source
    /// is expanded once, bounded by the graph's outgoing edge budget.
    pub fn trace(
        &self,
        g: &Graph,
        from: NodeId,
        max_links: usize,
    ) -> Result<PathTrace, StateError> {
        let mut links = vec![];
        let scores = self.walk(g, from, Some((&mut links, max_links)))?;
        Ok(PathTrace { scores, links })
    }

    fn walk(
        &self,
        g: &Graph,
        from: NodeId,
        mut record: Option<(&mut Vec<Support>, usize)>,
    ) -> Result<Vec<(NodeId, f64)>, StateError> {
        if g.kind(from).is_none() {
            return Err(StateError::NoNode(from));
        }
        let mut at = vec![(from, 1.0)];
        for (depth, name) in self.relations.iter().enumerate() {
            let Some(rel) = g.types.get(name) else {
                return Ok(vec![]);
            };
            let mut next = BTreeMap::new();
            for (n, w) in at {
                let mut seen = std::collections::BTreeSet::new();
                for e in g.edges(n, rel) {
                    if !seen.insert((e.dst, e.qualifier)) {
                        return Err(StateError::Malformed("duplicate weighted edge"));
                    }
                    let score: f64 = w * e.weight;
                    if e.weight < 0. || !score.is_finite() {
                        return Err(StateError::Weight);
                    }
                    if let Some((links, limit)) = record.as_mut() {
                        if links.len() >= *limit {
                            return Err(StateError::Budget("weighted path links"));
                        }
                        links.push((depth, n, e));
                    }
                    // No policy here can assign different odds to the same
                    // evidence. Never choose one route by insertion order.
                    if next.insert(e.dst, score).is_some_and(|old| old != score) {
                        return Err(StateError::Malformed(
                            "conflicting weights for one endpoint",
                        ));
                    }
                }
            }
            at = next.into_iter().collect();
            at.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        }
        Ok(at)
    }
}
impl ReadAddress for WeightedPath {
    fn scores(&self, g: &Graph, from: NodeId) -> Result<Vec<(NodeId, f64)>, StateError> {
        self.walk(g, from, None)
    }
}

impl Address for WeightedPath {
    fn address(&self, g: &mut Graph, from: NodeId) -> Result<Vec<(NodeId, f64)>, StateError> {
        self.scores(g, from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Mode, NodeKind, Predict, Provenance, StateBudgets};

    fn graph() -> (Graph, Vec<NodeId>) {
        let mut g = Graph::new(&[], vec![], vec![0; 4], 3, true, Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 16,
            max_edges: 8,
            max_dense_values: 0,
        });
        (0..3).for_each(|w| g.add(w));
        let t = g.token_nodes().to_vec();
        let prov = Provenance {
            mode: Mode::Statistical,
            by: None,
            op: String::new(),
        };
        let a = g.add_node(NodeKind::Clause, prov.clone()).unwrap();
        let b = g.add_node(NodeKind::Clause, prov).unwrap();
        let (sel, mem) = (g.types.id("sel"), g.types.id("mem"));
        g.add_edge(t[2], sel, a, 0.75).unwrap();
        g.add_edge(t[2], sel, b, 0.25).unwrap();
        g.add_edge(a, mem, t[0], 1.0).unwrap();
        g.add_edge(a, mem, t[1], 1.0).unwrap();
        g.add_edge(b, mem, t[1], 1.0).unwrap();
        (g, vec![t[0], t[1], t[2], a, b])
    }

    #[test]
    fn a_shared_endpoint_keeps_its_witnesses_and_contributes_once() {
        let (mut g, n) = graph();
        assert_eq!(
            WeightedPath::new(&["sel"]).scores(&g, n[2]).unwrap(),
            [(n[3], 0.75), (n[4], 0.25)]
        );
        let path = WeightedPath::new(&["sel", "mem"]);
        // Previously 0.75+0.25 silently turned this into a score of 1.
        assert!(matches!(
            path.scores(&g, n[2]),
            Err(StateError::Malformed(_))
        ));
        let mem = g.types.id("mem");
        g.remove_edges(n[4], mem).unwrap();
        g.add_edge(n[4], mem, n[1], 3.).unwrap();
        let trace = path.trace(&g, n[2], 5).unwrap();
        let got = trace.scores;
        let links: Vec<_> = trace
            .links
            .iter()
            .map(|(d, src, e)| (*d, *src, e.dst))
            .collect();
        assert_eq!(got, [(n[0], 0.75), (n[1], 0.75)]);
        assert_eq!(links.len(), 5);
        assert!(links.contains(&(1, n[3], n[1])) && links.contains(&(1, n[4], n[1])));
        g.remove_edges(n[4], mem).unwrap();
        assert_eq!(path.scores(&g, n[2]).unwrap(), got);
        assert_eq!(
            WeightedPath::new(&[]).scores(&g, n[2]).unwrap(),
            [(n[2], 1.0)]
        );
    }

    #[test]
    fn an_undeclared_relation_or_a_node_without_edges_reaches_nothing() {
        let (g, n) = graph();
        assert!(WeightedPath::new(&["absent"])
            .scores(&g, n[2])
            .unwrap()
            .is_empty());
        assert!(WeightedPath::new(&["sel"])
            .scores(&g, n[0])
            .unwrap()
            .is_empty());
    }

    #[test]
    fn a_negative_weight_is_refused() {
        let (mut g, n) = graph();
        let sel = g.types.id("sel");
        g.add_edge(n[1], sel, n[3], -1.0).unwrap();
        assert_eq!(
            WeightedPath::new(&["sel"]).scores(&g, n[1]),
            Err(StateError::Weight)
        );
    }
    #[test]
    fn a_dependency_cannot_be_retyped_or_forged_by_relabeling() {
        use crate::occurrence::{DETACHED, FORM};
        let (mut g, n) = graph();
        let form = g.types.id(FORM);
        let detached = g.types.id(DETACHED);
        let free = g.types.id("free");
        let dst = g
            .add_node(
                NodeKind::Form,
                Provenance {
                    mode: Mode::Observed,
                    by: None,
                    op: "test".into(),
                },
            )
            .unwrap();
        g.add_edge(n[0], form, dst, 1.).unwrap();
        for name in ["derived_from", "version_of", "identity.use"] {
            let mut g = g.clone();
            let pin = g.types.id(name);
            g.add_edge(n[1], pin, dst, 1.).unwrap();
            let before = g.clone();
            for (src, old, new) in [(n[1], pin, free), (n[1], pin, form), (n[0], form, pin)] {
                assert!(g.relabel_edge(src, old, new).is_err());
                assert_eq!(g.first_difference(&before, &|_| false), None);
                assert_eq!(g.mutation_revision(), before.mutation_revision());
            }
        }
        let before = g.clone();
        g.relabel_edge(n[0], form, detached).unwrap();
        g.relabel_edge(n[0], detached, form).unwrap();
        assert_eq!(g.first_difference(&before, &|_| false), None);
    }

    #[test]
    fn relabel_preserves_both_orders_and_refuses_ambiguous_edges() {
        let (mut g, n) = graph();
        use crate::occurrence::{DETACHED, FORM};
        let form = g.types.id(FORM);
        let detached = g.types.id(DETACHED);
        let dst = g
            .add_node(
                NodeKind::Form,
                Provenance {
                    mode: Mode::Observed,
                    by: None,
                    op: "test".into(),
                },
            )
            .unwrap();
        assert!(g.relabel_edge(n[0], form, detached).is_err());
        g.add_edge(n[0], form, dst, 1.).unwrap();
        g.add_edge(n[2], form, dst, 1.).unwrap();
        let before = g.clone();
        g.relabel_edge(n[0], form, detached).unwrap();
        assert_eq!(g.incoming(dst, form), [n[2]]);
        assert_eq!(g.incoming(dst, detached), [n[0]]);
        g.relabel_edge(n[0], detached, form).unwrap();
        assert_eq!(g.first_difference(&before, &|_| false), None);
        assert_eq!(g.incoming(dst, form), [n[0], n[2]]);
        for extra in [form, detached] {
            let mut bad = g.clone();
            bad.add_edge(n[0], extra, dst, 1.).unwrap();
            let snapshot = bad.clone();
            assert!(bad.relabel_edge(n[0], form, detached).is_err());
            assert_eq!(bad.first_difference(&snapshot, &|_| false), None);
            assert_eq!(bad.mutation_revision(), snapshot.mutation_revision());
        }
    }

    #[test]
    fn repeated_edge_refuses_instead_of_multiplying_support() {
        let (mut g, n) = graph();
        let rel = g.types.id("selects");
        let path = WeightedPath::new(&["selects"]);
        g.add_edge(n[0], rel, n[1], 0.5).unwrap();
        assert_eq!(path.scores(&g, n[0]).unwrap(), vec![(n[1], 0.5)]);
        g.add_edge(n[0], rel, n[1], 0.5).unwrap();
        assert!(matches!(
            path.scores(&g, n[0]),
            Err(StateError::Malformed(_))
        ));
    }

    #[test]
    fn qualified_roles_are_distinct_but_retries_are_refused() {
        let (mut g, n) = graph();
        let rel = g.types.id("role");
        let left = Some(g.types.id("left"));
        let right = Some(g.types.id("right"));
        let path = WeightedPath::new(&["role"]);
        for role in [left, right] {
            g.add_qualified_edge(n[0], rel, n[1], 0.5, role).unwrap();
        }
        let trace = path.trace(&g, n[0], 2).unwrap();
        assert_eq!(trace.scores, [(n[1], 0.5)]);
        assert_eq!(
            trace
                .links
                .iter()
                .map(|x| x.2.qualifier)
                .collect::<Vec<_>>(),
            [left, right]
        );
        g.add_qualified_edge(n[0], rel, n[1], 0.5, left).unwrap();
        assert_eq!(
            path.trace(&g, n[0], 3),
            Err(StateError::Malformed("duplicate weighted edge"))
        );
        assert_eq!(
            path.trace(&g, usize::MAX, 3),
            Err(StateError::NoNode(usize::MAX))
        );
    }

    #[test]
    fn a_diamond_shares_its_suffix_or_refuses_the_entire_walk() {
        for reverse in [false, true] {
            let (mut g, n) = graph();
            let (sel, mem, end) = (g.types.id("sel"), g.types.id("mem"), g.types.id("end"));
            g.remove_edges(n[2], sel).unwrap();
            let mut arms = [n[3], n[4]];
            if reverse {
                arms.reverse();
            }
            for a in arms {
                g.add_edge(n[2], sel, a, 0.5).unwrap();
            }
            g.add_edge(n[1], end, n[0], 0.25).unwrap();
            let p = WeightedPath::new(&["sel", "mem", "end"]);
            let t = p.trace(&g, n[2], 6).unwrap();
            assert_eq!(t.scores, [(n[0], 0.125)]);
            assert_eq!(t.links.len(), 6);
            assert_eq!(t.links.iter().filter(|x| x.0 == 2).count(), 1);
            assert_eq!(
                p.trace(&g, n[2], 5),
                Err(StateError::Budget("weighted path links"))
            );
            g.remove_edges(arms[0], mem).unwrap();
            g.add_edge(arms[0], mem, n[1], 2.).unwrap();
            assert_eq!(
                p.trace(&g, n[2], 6),
                Err(StateError::Malformed(
                    "conflicting weights for one endpoint"
                ))
            );
        }
    }
}
