//! The working graph's derived relation from the gap after the last Token
//! to each earlier Token. A witness is the follower of a matched stretch.
//! Order and form edges are the dependencies. The graph retains only the
//! current prefix, with all overlapping matches sharing its ordered nodes.
use crate::{basics::NodeId, Graph, NodeKind, StateError};
mod relation;
pub use relation::{Demand, FIELDS, MATCH};

/// The reversible labels of the same Token-to-Form witness.
pub const FORM: &str = "lexical.form";
pub const DETACHED: &str = "lexical.detached";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Occurrence {
    pub token: NodeId,
    pub form: Option<NodeId>,
    pub boundary: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Limit,
    Graph(StateError),
    Malformed(NodeId),
    OutsideVocabulary,
}

/// A validated path borrowed from one graph. Only the graph constructs it.
pub struct Path<'g> {
    graph: &'g Graph,
    order: Vec<Occurrence>,
}

impl Graph {
    /// A missing edge is unresolved. Multiple or mistyped targets are invalid.
    pub fn token_form(&self, token: NodeId, relation: &str) -> Result<Option<NodeId>, Error> {
        self.form_for(token, self.types.get(relation))
    }

    fn form_for(
        &self,
        token: NodeId,
        relation: Option<crate::basics::TypeId>,
    ) -> Result<Option<NodeId>, Error> {
        if self.kind(token) != Some(NodeKind::Token) {
            return Err(Error::Malformed(token));
        }
        let Some(rel) = relation else {
            return Ok(None);
        };
        let mut edges = self.nodes[token].edges.iter().filter(|e| e.rel == rel);
        match (edges.next(), edges.next()) {
            (None, None) => Ok(None),
            (Some(e), None) if self.kind(e.dst) == Some(NodeKind::Form) => Ok(Some(e.dst)),
            _ => Err(Error::Malformed(token)),
        }
    }

    /// Resolve in directed sequence order. No allocation for a refused size.
    pub fn occurrences(
        &self,
        relation: &str,
        width: usize,
        limit: usize,
    ) -> Result<Path<'_>, Error> {
        self.occurrences_in(relation, width, limit, width)
    }

    /// An extended input alphabet need not change the boundary of the
    /// original vocabulary. See DB-70 for the document END convention.
    pub fn occurrences_in(
        &self,
        relation: &str,
        width: usize,
        limit: usize,
        input_width: usize,
    ) -> Result<Path<'_>, Error> {
        if self.token_nodes().len() > limit {
            return Err(Error::Limit);
        }
        if width == 0 || input_width < width {
            return Err(Error::OutsideVocabulary);
        }
        let nodes = self.token_sequence().map_err(Error::Graph)?;
        let mut order = Vec::with_capacity(nodes.len());
        let rel = self.types.get(relation);
        for token in nodes {
            let id = self
                .token(token)
                .and_then(|t| usize::try_from(t).ok())
                .filter(|&i| i < input_width)
                .ok_or(Error::OutsideVocabulary)?;
            order.push(Occurrence {
                token,
                form: self.form_for(token, rel)?,
                boundary: Some(id) == width.checked_sub(1),
            });
        }
        Ok(Path { graph: self, order })
    }
}

/// Matching resolved forms and matching through structural boundaries
/// can stop at different depths if an END loses its form edge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub forms: usize,
    pub length: usize,
    first_end: Option<usize>,
}

impl Span {
    /// Number of contiguous resolved links strictly inside the current sentence.
    pub fn within_sentence(self) -> usize {
        self.first_end.map_or(self.length, |k| k - 1)
    }
    pub fn crosses_end(self) -> bool {
        self.first_end.is_some()
    }
    fn clipped(self, depth: usize) -> Self {
        Self {
            forms: self.forms.min(depth),
            length: self.length.min(depth),
            first_end: self.first_end.filter(|&k| k <= depth),
        }
    }

    fn extend(
        &mut self,
        previous: usize,
        through: usize,
        mut compare: impl FnMut(usize) -> (bool, bool, bool),
    ) {
        for k in previous + 1..=through {
            if self.forms < k - 1 && self.length < k - 1 {
                break;
            }
            let (same, left_end, right_end) = compare(k);
            if self.forms == k - 1 && same {
                self.forms = k;
            }
            let aligned = left_end == right_end && (left_end || same);
            if self.length == k - 1 && aligned {
                self.length = k;
                if left_end {
                    self.first_end.get_or_insert(k);
                }
            }
        }
    }
}

/// Scratch bound for order, spans and relation replacement. Retained edges
/// are accounted separately under the working graph edge limit.
pub const RUN_VALUES: usize = 2
    * (std::mem::size_of::<Occurrence>() + std::mem::size_of::<Span>())
        .div_ceil(std::mem::size_of::<f64>());

#[derive(Clone, Debug, Default)]
struct Row {
    order: Vec<Occurrence>,
    spans: Vec<Span>,
    depth: usize,
}

/// A bounded snapshot. The returned source path retains each distinct
/// occurrence, including those sharing a lexical form or a vocabulary row.
pub struct Runs<'g> {
    graph: &'g Graph,
    row: Row,
    stored: bool,
    depth: usize,
}
impl Runs<'_> {
    /// True when every requested span was read from the materialised relation.
    pub fn stored(&self) -> bool {
        self.stored
    }
    /// The last occurrence before the pending gap.
    pub fn anchor(&self) -> Option<NodeId> {
        self.row.order.last().map(|o| o.token)
    }
    /// Resolve a particular follower without reducing by form.
    pub fn witness(&self, token: NodeId) -> Option<Span> {
        self.row
            .order
            .iter()
            .position(|w| w.token == token)
            .and_then(|i| self.at(i))
            .map(|(_, s)| s)
    }

    /// The snapshot borrows its graph so an edit cannot invalidate a live handle.
    pub fn provenance(&self, place: usize) -> Option<&crate::Provenance> {
        self.graph.provenance(self.row.order.get(place)?.token)
    }
    /// The revision of the borrowed graph, including unrelated changes.
    /// It does not identify when the projection was materialised.
    pub fn revision(&self) -> u64 {
        self.graph.mutation_revision()
    }
    pub fn at(&self, place: usize) -> Option<(NodeId, Span)> {
        let span = self.row.spans.get(place)?;
        Some((self.row.order[place].token, span.clipped(self.depth)))
    }
    pub fn sources(&self) -> &[Occurrence] {
        &self.row.order
    }
}

impl<'g> Path<'g> {
    pub(crate) fn graph(&self) -> &'g Graph {
        self.graph
    }

    pub fn sources(&self) -> &[Occurrence] {
        &self.order
    }
    /// Read a prepared projection. A read cannot extend its own search
    /// budget or silently replace stale support. At depth zero only the
    /// validated source order is needed, with no comparisons.
    pub fn runs(self, depth: usize) -> Result<Runs<'g>, StateError> {
        let n = self.order.len();
        let depth = depth.min(n);
        let mut row = self.graph.read_relation(self.order)?;
        let stored = row.depth >= depth && n > 0 && row.spans.len() == n;
        if depth > 0 && !stored {
            return Err(StateError::OccurrenceNotPrepared);
        }
        if !stored {
            row.spans.resize(n, Span::default());
        }
        Ok(Runs {
            graph: self.graph,
            row,
            depth,
            stored,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Predict;

    #[test]
    fn bounds_extend_each_pair_once_and_shorter_reads_hide_later_boundaries() {
        let mut span = Span::default();
        let mut steps = vec![];
        let mut compare = |k| {
            steps.push(k);
            (true, k == 2, k == 2)
        };
        span.extend(0, 1, &mut compare);
        span.extend(1, 4, &mut compare);
        assert_eq!(steps, [1, 2, 3, 4]);
        assert_eq!(span.length, 4);
        assert_eq!(span.within_sentence(), 1);
        assert!(!span.clipped(1).crosses_end());
        assert!(span.clipped(2).crosses_end());
    }

    #[test]
    fn match_uses_the_actual_follower_and_clips_at_zero() {
        let mut g = Graph::new(&[], vec![], vec![0; 4], 3, true, Predict::Final);
        g.set_state_budgets(crate::StateBudgets {
            max_nodes: 4,
            max_edges: 7,
            max_dense_values: 0,
        });
        let r = g.types.id("form");
        let next = g.types.id(crate::sequence::PRECEDES);
        let mut form = || {
            g.add_node(
                NodeKind::Form,
                crate::Provenance {
                    mode: crate::Mode::Observed,
                    by: None,
                    op: String::new(),
                },
            )
            .unwrap()
        };
        let (a, b) = (form(), form());
        let mut previous = None;
        for f in [Some(a), Some(b), None, Some(a), Some(b)] {
            g.add(1);
            let t = g.current().unwrap();
            if let Some(n) = previous {
                g.add_edge(n, next, t, 1.).unwrap();
            }
            if let Some(n) = f {
                g.add_edge(t, r, n, 1.).unwrap();
            }
            previous = Some(t);
        }
        assert!(matches!(
            g.occurrences("form", 4, 5).unwrap().runs(2),
            Err(StateError::OccurrenceNotPrepared)
        ));
        g.prepare_runs(
            "form",
            Demand {
                width: 4,
                input_width: 4,
                limit: 5,
                depth: 2,
            },
        )
        .unwrap();
        let spans = |d| g.occurrences("form", 4, 5).unwrap().runs(d).unwrap();
        assert_eq!(spans(2).at(2).unwrap().1.forms, 2);
        assert_eq!(spans(0).at(2).unwrap().1.forms, 0);
        assert_eq!(spans(2).at(5), None);
    }

    #[test]
    fn graph_relation_ignores_non_dependencies_and_extends_only_to_requested_depth() {
        let mut g = Graph::new(&[], vec![], vec![0; 4], 3, true, Predict::Final);
        g.set_state_budgets(crate::StateBudgets {
            max_nodes: 32,
            max_edges: 9, // eight witnesses plus the source pin
            max_dense_values: 0,
        });
        for w in [0, 1, 2, 3, 0, 1, 2, 3] {
            g.add(w);
        }
        let t = g.token_nodes().to_vec();
        let follows = g.types.id(crate::sequence::PRECEDES);
        for ab in t.windows(2) {
            g.add_edge(ab[0], follows, ab[1], 1.).unwrap();
        }
        let mut form = || {
            g.add_node(
                NodeKind::Form,
                crate::Provenance {
                    mode: crate::Mode::Observed,
                    by: None,
                    op: String::new(),
                },
            )
            .unwrap()
        };
        let (a, b) = (form(), form());
        let r = g.types.id("form");
        g.add_edge(t[1], r, a, 1.).unwrap();
        let get = |g: &Graph, d| g.occurrences("form", 4, 8).unwrap().runs(d).unwrap().row;
        let demand = |depth| Demand {
            width: 4,
            input_width: 4,
            limit: 8,
            depth,
        };
        assert!(g.prepare_runs("form", demand(2)).unwrap());
        assert!(g.occurrences("form", 4, 8).unwrap().runs(3).is_err());
        let row = get(&g, 2);
        assert_eq!(row.depth, 2);
        let anchor = t[7];
        assert_eq!(g.edges(anchor, g.types.get(MATCH).unwrap()).len(), 8);
        let other = g.types.id("test.irrelevant");
        g.add_edge(t[1], other, a, 1.).unwrap();
        g.add_edge(a, other, b, 1.).unwrap();
        g.set_attr(t[1], other, qlm_alu::Value::Int(7.into()))
            .unwrap();
        let rev = g.mutation_revision();
        assert!(!g.prepare_runs("form", demand(2)).unwrap());
        assert_eq!(rev, g.mutation_revision());
        assert!(g.prepare_runs("form", demand(8)).unwrap());
        assert_eq!(get(&g, 8).depth, 8);
        assert_eq!(get(&g, 2).depth, 8);
        g.add_edge(t[1], r, b, 1.).unwrap();
        assert!(matches!(g.occurrences("form",4,8),Err(Error::Malformed(n)) if n==t[1]));
    }

    #[test]
    fn extended_tokens_do_not_change_the_original_boundary() {
        let mut g = Graph::new(&[], vec![], vec![0; 4], 3, true, Predict::Final);
        g.set_state_budgets(crate::StateBudgets {
            max_nodes: 8,
            max_edges: 8,
            max_dense_values: 0,
        });
        g.add(2);
        g.add(3);
        let t = g.token_nodes().to_vec();
        let follows = g.types.id(crate::sequence::PRECEDES);
        g.add_edge(t[0], follows, t[1], 1.).unwrap();
        assert!(matches!(
            g.occurrences("form", 3, 2),
            Err(Error::OutsideVocabulary)
        ));
        assert!(matches!(
            g.occurrences_in("form", 3, 2, 2),
            Err(Error::OutsideVocabulary)
        ));
        let path = g.occurrences_in("form", 3, 2, 4).unwrap();
        assert!(path.sources()[0].boundary);
        assert!(!path.sources()[1].boundary);
    }

    #[test]
    fn stored_relationship_is_bounded_and_clones_retain_its_support() {
        let mut g = Graph::new(&[], vec![], vec![], 2, true, Predict::Final);
        g.add(0);
        let d = Demand {
            width: 3,
            input_width: 3,
            limit: 1,
            depth: 2,
        };
        let budgets = crate::StateBudgets {
            max_nodes: 1,
            max_edges: 1,
            max_dense_values: 0,
        };
        g.set_state_budgets(budgets);
        let before = g.clone();
        assert_eq!(
            g.prepare_runs("form", d),
            Err(Error::Graph(StateError::Budget("max_edges")))
        );
        assert_eq!(g.first_difference(&before, &|_| false), None);
        assert_eq!(g.mutation_revision(), before.mutation_revision());
        g.set_state_budgets(crate::StateBudgets {
            max_edges: 2, // exactly the witness and its source pin
            ..budgets
        });
        assert!(g.prepare_runs("form", d).unwrap());
        let copy = g.clone();
        let runs = copy.occurrences("form", 3, 1).unwrap().runs(2).unwrap();
        assert!(runs.stored());
        assert_eq!(runs.witness(0), Some(Span::default()));
        assert_eq!(runs.anchor(), Some(0));
        assert!(matches!(g.occurrences("form", 3, 0), Err(Error::Limit)));
        assert!(matches!(
            g.occurrences("form", 0, 1),
            Err(Error::OutsideVocabulary)
        ));
        assert!(matches!(
            g.token_form(999, "form"),
            Err(Error::Malformed(999))
        ));
    }
}
