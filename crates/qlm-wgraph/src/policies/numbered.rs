//! An immutable walk can validate and score a row without selecting it twice.
use super::{numbered, BTreeMap, Graph, NodeId, StateError};
use crate::Edge;
use std::collections::btree_map::Entry;

pub struct NumberedRows<'g> {
    graph: &'g Graph,
    prefix: &'g str,
    rows: BTreeMap<NodeId, Vec<usize>>,
    held: u64,
}
impl std::fmt::Debug for NumberedRows<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NumberedRows")
            .field("prefix", &self.prefix)
            .field("rows", &self.rows)
            .finish()
    }
}
impl<'g> NumberedRows<'g> {
    pub fn new(graph: &'g Graph, prefix: &'g str) -> Self {
        Self {
            graph,
            prefix,
            rows: BTreeMap::new(),
            held: 0,
        }
    }
    /// Number of retained sources and edge ordinals.
    pub fn held(&self) -> u64 {
        self.held
    }
    /// Charge the complete scan (at least one read even on a miss) and
    /// temporary class map before construction. Never publish a partial row.
    pub fn prepare<E>(
        &mut self,
        n: NodeId,
        mut charge: impl FnMut(u64, u64) -> Result<(), E>,
    ) -> Result<(), E> {
        match self.rows.entry(n) {
            Entry::Occupied(_) => charge(1, self.held)?,
            Entry::Vacant(slot) => {
                let width = self.graph.out_degree(n) as u64;
                charge(width.max(1), self.held + 1 + 3 * width)?;
                let row: Vec<_> = numbered(self.graph, n, self.prefix).into_values().collect();
                self.held += 1 + row.len() as u64;
                slot.insert(row);
            }
        }
        Ok(())
    }
    /// References are always to the original graph. No identity is inferred
    /// from matching ordinals or revision numbers on a different graph.
    pub fn selected<'a, 'b>(
        &'a self,
        g: &'b Graph,
        n: NodeId,
    ) -> Result<impl ExactSizeIterator<Item = &'b Edge> + 'a, StateError>
    where
        'b: 'a,
    {
        if n >= g.len() {
            return Err(StateError::NoNode(n));
        }
        if !std::ptr::eq(g, self.graph) {
            return Err(StateError::Malformed("foreign walk graph"));
        }
        let row = self
            .rows
            .get(&n)
            .ok_or(StateError::Malformed("unprepared walk source"))?;
        let edges = g.out_edges(n);
        Ok(row.iter().map(move |&i| &edges[i]))
    }
}

#[test]
fn validate_then_walk_reuses_only_the_charged_graph_and_row() {
    use super::{select, Relations};
    use crate::{Mode, NodeKind, Predict, Provenance, StateBudgets};
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 8,
        max_edges: 8,
        max_dense_values: 0,
    });
    for _ in 0..4 {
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
    for (name, d) in [("q3", 1), ("other", 3), ("q1", 2), ("q3", 3)] {
        let t = g.types.id(name);
        g.add_edge(0, t, d, 1.).unwrap();
    }
    let mut rows = NumberedRows::new(&g, "q");
    assert!(rows.selected(&g, 0).is_err());
    assert!(rows.prepare(0, |r, h| Err((r, h))).is_err());
    assert_eq!(rows.held(), 0);
    assert!(rows.selected(&g, 0).is_err());
    let mut seen = vec![];
    for n in [0, 0, 1] {
        rows.prepare(n, |r, h| {
            seen.push((r, h));
            Ok::<_, ()>(())
        })
        .unwrap();
    }
    assert_eq!(seen, [(4, 13), (1, 3), (1, 4)]);
    assert_eq!(rows.held(), 4);
    assert!(rows.selected(&g, 1).unwrap().next().is_none());
    assert_eq!(
        rows.selected(&g, 0)
            .unwrap()
            .map(|e| e.dst)
            .collect::<Vec<_>>(),
        [2, 3]
    );
    let skip = std::collections::BTreeSet::from([2]);
    let read = Relations::Prepared(&rows, &skip);
    assert_eq!(
        select(&g, 0, read).unwrap(),
        select(&g, 0, Relations::NumberedExcept("q", &skip)).unwrap()
    );
    assert!(select(&g.clone(), 0, read).is_err());
    assert!(select(&g, 2, read).is_err());
    assert!(select(&g, usize::MAX, read).is_err());
}
