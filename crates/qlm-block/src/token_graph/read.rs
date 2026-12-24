//! **Graph-addressed reads.** The weighted read `Σ weight · value(node)` over the nodes a route
//! addresses, with the value rows taken from the Token and Sentence nodes of the token graph
//! ([`Graph::read_dense`]) instead of from a table indexed by the token array.
//!
//! The route's slots name sentence positions ([`crate::route::Slot::node`], or
//! [`crate::START_NODE`]); each is the token node at that position of the current sentence (the
//! sentence node for START). The read sums the rows in slot order with the same arithmetic as
//! the array read (`read::read`: `out += w · x`, from zero), so the two agree bit for
//! bit (a sparse table's skipped zeros add `±0`, which changes no sum).

use super::TokenGraph;
#[cfg(feature = "reconstruct-fault")]
use crate::embed::Embeddings;
use crate::heads::Head;
use crate::model::Model;
#[cfg(feature = "reconstruct-fault")]
use crate::read;
use crate::route::{Route, START_NODE};
use qlm_wgraph::basics::{NodeId, TypeId};
use qlm_wgraph::{Graph, StateError};

/// The table a read takes its rows from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Table {
    /// The value table ([`Model::value_table`]): the primary read.
    Values,
    /// The embedding (a first-pass state's read on a model with a value table).
    Embed,
    /// Further head `i`'s values.
    Head(usize),
}

/// Where a position's reads take their rows (and its further heads their routes) from: the
/// token array (the parity reference), or a token graph and its borrowed graph.
#[derive(Clone, Copy)]
pub(crate) enum Reads<'a> {
    #[cfg(feature = "reconstruct-fault")]
    Array,
    Graph {
        tg: &'a TokenGraph,
        g: &'a Graph,
    },
}

impl TokenGraph {
    /// For frozen routes, materialise only the ordered table rows that
    /// precede the consumer. Never run the addressing policy again.
    pub(crate) fn extend_prefix(&mut self, m: &Model, prefix: &[usize]) -> Result<(), StateError> {
        for &tok in &prefix[self.len()..] {
            if tok > m.v {
                return Err(StateError::Malformed("prefix token out of range"));
            }
            self.append(m, tok)?.without_text();
        }
        Ok(())
    }

    /// The dense type holding `table`'s rows (`None`: a table this graph does not carry).
    pub(crate) fn table_type(&self, table: Table) -> Option<TypeId> {
        match table {
            Table::Values => Some(self.rows.value),
            Table::Embed => self.rows.embed,
            Table::Head(i) => self.rows.heads.get(i).copied(),
        }
    }

    /// The node at sentence position `pos` of the current sentence (the sentence node for
    /// [`START_NODE`]). Refused: a position past the sentence's tokens.
    pub fn node_at(&self, g: &Graph, pos: usize) -> Result<NodeId, StateError> {
        if pos == START_NODE {
            return Ok(self.sentence);
        }
        let toks = g.sentence_order(self.sentence)?;
        (toks.get(pos).copied()).ok_or(StateError::Malformed("a route position past the sentence"))
    }

    /// The route's slots as (node, weight) pairs, in slot order.
    pub fn route_nodes(&self, g: &Graph, route: &Route) -> Result<Vec<(NodeId, f64)>, StateError> {
        let toks = g.sentence_order(self.sentence)?;
        let at = |p: usize| match p {
            START_NODE => Ok(self.sentence),
            p => (toks.get(p).copied())
                .ok_or(StateError::Malformed("a route position past the sentence")),
        };
        route.iter().map(|s| Ok((at(s.node)?, s.weight))).collect()
    }

    /// `Σ weight · row(node)` over the route's nodes, with rows of `table`. Refused: a table the
    /// graph does not carry, or a route past the sentence.
    pub(crate) fn read(
        &self,
        g: &Graph,
        table: Table,
        route: &Route,
    ) -> Result<Vec<f64>, StateError> {
        let t = (self.table_type(table)).ok_or(StateError::Malformed(
            "a table the token graph does not carry",
        ))?;
        g.read_dense(&self.route_nodes(g, route)?, t)
    }
}

impl Model {
    /// Weighted retrieval for the inspection interfaces. The input contains
    /// only visible rows. START may be given as a sentinel or a table index.
    pub fn read_values(&self, tokens: &[usize], route: &Route) -> Result<Vec<f64>, StateError> {
        crate::route::validate_route(tokens.len(), route)
            .map_err(|_| StateError::Malformed("invalid value route"))?;
        let mut tg = TokenGraph::new(self, tokens.len())?;
        for &tok in tokens {
            if tok > self.start() {
                return Err(StateError::Malformed("value index out of range"));
            }
            tg.append(self, tok)?.without_text();
        }
        let graph = tg.graph_ref();
        tg.read(&graph, Table::Values, route)
    }

    #[cfg(feature = "reconstruct-fault")]
    fn table(&self, table: Table) -> &Embeddings {
        match table {
            Table::Values => self.value_table(),
            Table::Embed => &self.embed,
            Table::Head(i) => &self.heads[i].values,
        }
    }

    /// The weighted read of `table` through `route`: from the token array `seq`, or from the
    /// rows on the token graph's nodes.
    pub(crate) fn read_from(
        &self,
        reads: Reads<'_>,
        table: Table,
        _seq: &[usize],
        route: &Route,
    ) -> Vec<f64> {
        match reads {
            #[cfg(feature = "reconstruct-fault")]
            Reads::Array => read::read(self.table(table), _seq, route),
            Reads::Graph { tg, g } => (tg.read(g, table, route))
                .expect("a session's token graph holds the rows its routes address"),
        }
    }

    /// Further head `i`'s route at position `t`: addressed over the token array, or over the
    /// token graph's nodes (the same scores, [`super::BlockAttention`] under the head's relevance
    /// and candidates; equal bit for bit).
    pub(crate) fn head_route_from(
        &self,
        reads: Reads<'_>,
        h: &Head,
        _seq: &[usize],
        _t: usize,
    ) -> Route {
        match reads {
            #[cfg(feature = "reconstruct-fault")]
            Reads::Array => self.head_route(h, _seq, _t),
            Reads::Graph { tg, g } => (self.head_route_on_graph(h, tg, g))
                .expect("a session's token graph is well formed"),
        }
    }
}
