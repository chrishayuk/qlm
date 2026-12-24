//! An immutable walk can validate and score a row without selecting it twice.
use super::{numbered, BTreeMap, Graph, NodeId, StateError};
use crate::{basics::TypeId, Edge};
use std::cell::RefCell;
use std::collections::btree_map::Entry;

type Row<'g> = std::sync::Arc<[(usize, &'g Edge)]>;

pub struct NumberedRows<'g> {
    graph: &'g Graph,
    prefix: &'g str,
    rows: BTreeMap<NodeId, Row<'g>>,
    held: u64,
    links: BTreeMap<(NodeId, TypeId), Option<&'g Edge>>,
    clocks: RefCell<BTreeMap<(NodeId, TypeId), u64>>,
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
            clocks: Default::default(),
            links: Default::default(),
        }
    }
    /// Read a clock once for this immutable projection. Validation and
    /// scoring use the same exact attribute of the same graph node.
    pub fn clock(&self, g: &Graph, node: NodeId, attr: TypeId) -> Result<u64, StateError> {
        if !std::ptr::eq(g, self.graph) {
            return Err(StateError::Malformed("foreign walk graph"));
        }
        Ok(match self.clocks.borrow_mut().entry((node, attr)) {
            Entry::Occupied(c) => *c.get(),
            Entry::Vacant(c) => *c.insert(super::clock_of(g, node, attr)?),
        })
    }
    /// Inspect a functional relation once. Keep its exact edge, including
    /// the absence of an edge. Duplicates are invalid even at equal values.
    /// The caller reserves one relation lookup and three fields per entry.
    pub fn functional(
        &mut self,
        g: &Graph,
        node: NodeId,
        rel: TypeId,
    ) -> Result<Option<&'g Edge>, StateError> {
        if !std::ptr::eq(g, self.graph) {
            return Err(StateError::Malformed("foreign walk graph"));
        }
        if node >= self.graph.len() {
            return Err(StateError::NoNode(node));
        }
        let entry = self.links.entry((node, rel));
        Ok(match entry {
            Entry::Occupied(slot) => *slot.get(),
            Entry::Vacant(slot) => {
                let mut edges = self.graph.relation_edges(node, rel);
                if edges.len() > 1 {
                    return Err(StateError::Malformed(
                        "multiple edges for functional relation",
                    ));
                }
                *slot.insert(edges.next())
            }
        })
    }
    /// Probe a private validation rule once. Install its exact through
    /// edge only when the rule proved a single occurrence for this row.
    /// A proof without an edge still requires ordinary structural checks.
    pub fn checked_link<T: 'static>(
        &mut self,
        tag: T,
        node: NodeId,
        rel: Option<TypeId>,
    ) -> Option<Option<NodeId>> {
        let proof = self.graph.checked_link(tag, node)?;
        Some(proof.filter(|edge| Some(edge.rel) == rel).map(|edge| {
            self.links.insert((node, edge.rel), Some(edge));
            edge.dst
        }))
    }
    pub(super) fn projected(&self, node: NodeId, rel: TypeId) -> Option<Option<&'g Edge>> {
        self.links.get(&(node, rel)).copied()
    }
    /// Number of retained sources, edge ordinals, references, functional links and clock fields.
    pub fn held(&self) -> u64 {
        self.held + 3 * (self.clocks.borrow().len() + self.links.len()) as u64
    }
    /// Additional space for one scored row per source and four
    /// logical values per hop for a functional through relation.
    pub fn walk_scratch(&self) -> u64 {
        self.held() + self.held * 2 - self.rows.len() as u64
    }
    /// Charge the complete scan (at least one read even on a miss) and
    /// temporary class map before construction. Never publish a partial row.
    pub fn prepare<E>(
        &mut self,
        n: NodeId,
        mut charge: impl FnMut(u64, u64) -> Result<(), E>,
    ) -> Result<(), E> {
        let held = self.held();
        match self.rows.entry(n) {
            Entry::Occupied(_) => charge(1, held)?,
            Entry::Vacant(slot) => {
                let width = self.graph.out_degree(n) as u64;
                charge(width.max(1), held + 1 + 4 * width)?;
                let row: Vec<_> = numbered(self.graph, n, self.prefix).into_values().collect();
                self.held += 1 + 2 * row.len() as u64;
                slot.insert(row.into());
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
        let row = self.get(g, n)?;
        let edges = g.out_edges(n);
        Ok(row.iter().map(move |&(i, _)| &edges[i]))
    }

    fn get(&self, g: &Graph, n: NodeId) -> Result<&Row<'g>, StateError> {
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
        Ok(row)
    }
    /// Reuse the exact references obtained in the charged scan. They
    /// cannot outlive the graph borrowed when this projection was built.
    pub fn borrowed(
        &self,
        g: &Graph,
        n: NodeId,
    ) -> Result<impl ExactSizeIterator<Item = &'g Edge> + use<'g>, StateError> {
        let row = self.get(g, n)?.clone();
        Ok((0..row.len()).map(move |i| row[i].1))
    }
    /// Score against this projection. The walk must name these very rows.
    pub fn scores_with<T>(
        &self,
        walk: &super::Walk<'_>,
        support: T,
        observe: impl FnMut(&mut T, super::WalkPath<'g>) -> Result<(), StateError>,
    ) -> Result<(super::Scores, T), StateError> {
        if !matches!(walk.relations, super::Relations::Prepared(rows,_) if std::ptr::eq(rows,self))
        {
            return Err(StateError::Malformed("foreign walk projection"));
        }
        walk.score_rows(self.graph, Some(self), support, observe)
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
    assert_eq!(seen, [(4, 17), (1, 5), (1, 6)]);
    assert_eq!(rows.held(), 6);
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
    assert!(rows.borrowed(&g.clone(), 0).is_err());
    assert!(rows
        .clock(&g.clone(), 0, g.types.get("q1").unwrap())
        .is_err());
    assert!(rows.clock(&g, 0, g.types.get("q1").unwrap()).is_err());
    assert_eq!(rows.held(), 6);
    let single = g.types.get("q1").unwrap();
    let multi = g.types.get("q3").unwrap();
    assert!(rows.functional(&g.clone(), 0, single).is_err());
    assert!(rows.functional(&g, g.len(), single).is_err());
    assert!(rows.functional(&g, 0, multi).is_err());
    assert!(rows.projected(0, multi).is_none());
    assert_eq!(rows.walk_scratch(), 16);
    assert!(rows.functional(&g, 1, single).unwrap().is_none());
    assert!(matches!(rows.projected(1, single), Some(None)));
    let link = rows.functional(&g, 0, single).unwrap().unwrap();
    assert!(std::ptr::eq(
        link,
        g.relation_edges(0, single).next().unwrap()
    ));
    assert!(std::ptr::eq(
        link,
        rows.functional(&g, 0, single).unwrap().unwrap()
    ));
    assert_eq!(rows.held(), 12);
    assert_eq!(rows.walk_scratch(), 22);
    for (a, b) in rows
        .borrowed(&g, 0)
        .unwrap()
        .zip(rows.selected(&g, 0).unwrap())
    {
        assert!(std::ptr::eq(a, b));
    }
    let read = Relations::Prepared(&rows, &skip);
    assert!(select(&g.clone(), 0, read).is_err());
    assert!(select(&g, 2, read).is_err());
    assert!(select(&g, usize::MAX, read).is_err());
}

#[test]
fn valid_clock_rejects_another_graph_before_and_after_cache_fill() {
    use crate::{Predict, StateBudgets};
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 2,
        max_edges: 1,
        max_dense_values: 0,
    });
    g.add(1);
    let node = g.token_nodes()[0];
    let attr = g.types.id("clock");
    g.set_attr(node, attr, qlm_alu::Value::int(17)).unwrap();
    let other = g.clone();
    let rows = NumberedRows::new(&g, "q");
    assert_eq!(
        NumberedRows::new(&other, "q").clock(&other, node, attr),
        Ok(17)
    );
    let foreign = Err(StateError::Malformed("foreign walk graph"));
    assert_eq!(rows.clock(&other, node, attr), foreign);
    assert_eq!(rows.held(), 0);
    assert_eq!(rows.clock(&g, node, attr), Ok(17));
    assert_eq!(rows.clock(&other, node, attr), foreign);
    assert_eq!(rows.clock(&g, node, attr), Ok(17));
    assert_eq!(rows.held(), 3);
}
