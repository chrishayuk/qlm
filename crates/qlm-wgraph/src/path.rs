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

impl WeightedPath {
    pub fn new(relations: &[&str]) -> Self {
        WeightedPath {
            relations: relations.iter().map(|r| r.to_string()).collect(),
        }
    }

    /// Stream the support DAG in relation order, including both incoming
    /// edges of a join. The layer distinguishes repeated visits. Expand a
    /// shared suffix once. A caller must discard a trace on refusal.
    pub fn trace(
        &self,
        g: &Graph,
        from: NodeId,
        mut visit: impl FnMut(usize, NodeId, crate::Edge),
    ) -> Result<Vec<(NodeId, f64)>, StateError> {
        let mut at = vec![(from, 1.0)];
        for (depth, name) in self.relations.iter().enumerate() {
            let Some(rel) = g.types.get(name) else {
                return Ok(vec![]);
            };
            let mut next = BTreeMap::new();
            for (n, w) in at {
                let mut seen = std::collections::BTreeSet::new();
                for e in g.edges(n, rel) {
                    if !seen.insert(e.dst) {
                        return Err(StateError::Malformed("duplicate weighted edge"));
                    }
                    let score: f64 = w * e.weight;
                    if e.weight < 0. || !score.is_finite() {
                        return Err(StateError::Weight);
                    }
                    visit(depth, n, e);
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
        self.trace(g, from, |_, _, _| {})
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
        let mut links = vec![];
        let got = path
            .trace(&g, n[2], |depth, src, e| links.push((depth, src, e.dst)))
            .unwrap();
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
    fn relabel_preserves_both_orders_and_refuses_ambiguous_edges() {
        let (mut g, n) = graph();
        let (mem, other) = (g.types.id("mem"), g.types.id("other"));
        assert!(g.relabel_edge(n[3], mem, other).is_err());
        assert!(g.relabel_edge(n[4], other, mem).is_err());
        g.add_edge(n[4], other, n[0], 1.).unwrap();
        assert!(g.relabel_edge(n[4], mem, other).is_err());
        let moved = g.types.id("moved");
        let copy = g.clone();
        g.relabel_edge(n[4], mem, moved).unwrap();
        assert_eq!(g.incoming(n[1], moved), [n[4]]);
        assert_eq!(g.incoming(n[1], mem), [n[3]]);
        g.relabel_edge(n[4], moved, mem).unwrap();
        assert_eq!(g.first_difference(&copy, &|_| false), None);
        assert_eq!(g.incoming(n[1], mem), copy.incoming(n[1], mem));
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
}
