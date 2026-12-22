//! The working graph's derived relation from the gap after the last Token
//! to each earlier Token. A witness is the follower of a matched stretch.
//! Order and form edges are the dependencies. The graph retains only the
//! current prefix, with all overlapping matches sharing its ordered nodes.
use crate::{basics::NodeId, Graph, NodeKind, StateError};
use std::sync::{Arc, Mutex};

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
        if self.kind(token) != Some(NodeKind::Token) {
            return Err(Error::Malformed(token));
        }
        let Some(rel) = self.types.get(relation) else {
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
        for token in nodes {
            let id = self
                .token(token)
                .and_then(|t| usize::try_from(t).ok())
                .filter(|&i| i < input_width)
                .ok_or(Error::OutsideVocabulary)?;
            order.push(Occurrence {
                token,
                form: self.token_form(token, relation)?,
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

    /// Flat parity fixtures use the same traversal as the graph.
    pub fn resolved<T: PartialEq>(
        words: &[Option<T>],
        witness: usize,
        depth: usize,
    ) -> Option<Self> {
        if witness >= words.len() {
            return None;
        }
        let mut span = Self::default();
        span.extend(0, depth.min(witness), |k| {
            let a = &words[witness - k];
            (a.is_some() && a == &words[words.len() - k], false, false)
        });
        Some(span)
    }
}

/// Peak storage in f64-sized values per Token during replacement. Includes
/// both the previous source path and spans and their replacements.
pub const RUN_VALUES: usize = 2
    * (std::mem::size_of::<Occurrence>() + std::mem::size_of::<Span>())
        .div_ceil(std::mem::size_of::<f64>());

#[derive(Clone, Debug, Default)]
struct Row {
    order: Vec<Occurrence>,
    spans: Vec<Span>,
    depth: usize,
}

/// Clones and replay rebuild from the authoritative graph. A derived
/// index is excluded from semantic equality and the graph write counter.
#[derive(Debug, Default)]
pub(crate) struct Index(Mutex<Arc<Row>>);
impl Clone for Index {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// A bounded snapshot. The returned source path retains each distinct
/// occurrence, including those sharing a lexical form or a vocabulary row.
pub struct Runs<'g> {
    graph: &'g Graph,
    row: Arc<Row>,
    depth: usize,
}
impl Runs<'_> {
    /// The snapshot borrows its graph so an edit cannot invalidate a live handle.
    pub fn provenance(&self, place: usize) -> Option<&crate::Provenance> {
        self.graph.provenance(self.row.order.get(place)?.token)
    }
    /// The revision at which the source path was validated, local to this graph.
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
    pub fn sources(&self) -> &[Occurrence] {
        &self.order
    }
    /// At most one comparison per witness per additional depth. Exact
    /// dependency comparison handles rewrites, rollback and reused node IDs.
    pub fn runs(self, depth: usize) -> Result<Runs<'g>, StateError> {
        let mut stored = self
            .graph
            .state
            .runs
            .0
            .lock()
            .map_err(|_| StateError::Malformed("invalid occurrence index"))?;
        let n = self.order.len();
        let depth = depth.min(n);
        if self.order != stored.order {
            *stored = Arc::new(Row {
                order: self.order,
                spans: vec![Span::default(); n],
                depth: 0,
            });
        }
        if depth > stored.depth {
            let row = Arc::make_mut(&mut stored);
            let order = &row.order;
            for (i, span) in row.spans.iter_mut().enumerate() {
                span.extend(row.depth, depth.min(i), |k| {
                    let (a, b) = (order[i - k], order[n - k]);
                    (a.form.is_some() && a.form == b.form, a.boundary, b.boundary)
                });
            }
            row.depth = depth;
        }
        Ok(Runs {
            graph: self.graph,
            row: Arc::clone(&stored),
            depth,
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
        let forms = [Some(1), Some(2), None, Some(1), Some(2)];
        assert_eq!(Span::resolved(&forms, 2, 2).unwrap().forms, 2);
        assert_eq!(Span::resolved(&forms, 2, 0).unwrap().forms, 0);
        assert_eq!(Span::resolved(&forms, 5, 2), None);
    }

    #[test]
    fn cache_ignores_non_dependencies_and_extends_only_to_requested_depth() {
        let mut g = Graph::new(&[], vec![], vec![0; 4], 3, true, Predict::Final);
        g.set_state_budgets(crate::StateBudgets {
            max_nodes: 32,
            max_edges: 8,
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
        let row = get(&g, 2);
        let other = g.types.id("test.irrelevant");
        g.add_edge(t[1], other, a, 1.).unwrap();
        g.add_edge(a, other, b, 1.).unwrap();
        g.set_attr(t[1], other, qlm_alu::Value::Int(7.into()))
            .unwrap();
        assert!(Arc::ptr_eq(&row, &get(&g, 2)));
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
    fn same_dependencies_reuse_the_graph_row_and_clones_rebuild() {
        let mut g = Graph::new(&[], vec![], vec![], 2, true, Predict::Final);
        g.add(0);
        let get = |graph: &Graph| {
            graph
                .occurrences("form", 3, 1)
                .unwrap()
                .runs(2)
                .unwrap()
                .row
        };
        let first = get(&g);
        assert!(Arc::ptr_eq(&first, &get(&g)));
        assert!(!Arc::ptr_eq(&first, &get(&g.clone())));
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
