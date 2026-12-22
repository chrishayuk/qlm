//! **The selects edit** ([`GraphEditRequest::Selects`](super::edit_request::GraphEditRequest::Selects)): the clause
//! read's choice at a Token ([`crate::clause_read::SELECTS`]) replaced by an intervention: these edges, to these
//! Clause nodes, with these weights. None is allowed: the Token then selects nothing. The Token is marked as read
//! ([`crate::clause_read::READ_MADE`]), so the clause read does not write its own choice there again. The edit is
//! logged like every graph edit and re-applied by reconstruction after the read that wrote the edges it replaces.
//!
//! It is how every other writer of these edges is tried: a writer of equal weights, a rule, the clause the text
//! makes right, the edges removed or re-pointed. The reader ([`crate::selected_read`]) is the same in each.

use super::graph_edit::GraphEdit;
use crate::clause_read::{READ_MADE, SELECTS};
use crate::cycle::{apply_writes, GraphWrite, Place, WriteRefusal};
use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind};

/// Why a selects edit was refused. Nothing was changed.
#[derive(Clone, Debug, PartialEq)]
pub enum SelectsEditError {
    /// The edges start at a node that is not a Token.
    NotAToken(NodeId),
    /// A target is not a Clause node.
    NotAClause(NodeId),
    /// A target is named twice.
    Repeated(NodeId),
    /// A weight is not finite or not above zero.
    Weight(NodeId),
    /// A region is open on the graph.
    RegionOpen,
    /// The writer refused the edges (a budget, typed).
    Write(WriteRefusal),
}

impl std::fmt::Display for SelectsEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SelectsEditError::NotAToken(n) => {
                write!(f, "selects edges start at a Token: node {n} is not one")
            }
            SelectsEditError::NotAClause(n) => {
                write!(f, "selects edges end at a Clause: node {n} is not one")
            }
            SelectsEditError::Repeated(n) => write!(f, "Clause {n} is named twice"),
            SelectsEditError::Weight(n) => {
                write!(f, "the weight to Clause {n} is not finite and above zero")
            }
            SelectsEditError::RegionOpen => f.write_str("a selects edit while a region is open"),
            SelectsEditError::Write(e) => write!(f, "the selects edges were refused: {e}"),
        }
    }
}

impl std::error::Error for SelectsEditError {}

/// Replaces the selects edges of Token `token` with `to` (Clause, weight), through the writer; its record.
pub(super) fn set_selects(
    g: &mut Graph,
    token: NodeId,
    to: &[(NodeId, f64)],
) -> Result<GraphEdit, SelectsEditError> {
    if g.kind(token) != Some(NodeKind::Token) {
        return Err(SelectsEditError::NotAToken(token));
    }
    let mut seen = std::collections::BTreeSet::new();
    for &(c, w) in to {
        if g.kind(c) != Some(NodeKind::Clause) {
            return Err(SelectsEditError::NotAClause(c));
        }
        if !seen.insert(c) {
            return Err(SelectsEditError::Repeated(c));
        }
        if !(w.is_finite() && w > 0.0) {
            return Err(SelectsEditError::Weight(c));
        }
    }
    if g.open_regions() > 0 {
        return Err(SelectsEditError::RegionOpen);
    }
    let mut writes = vec![GraphWrite::RemoveEdges {
        from: Place::Node(token),
        relation: SELECTS.into(),
    }];
    writes.extend(to.iter().map(|&(c, weight)| GraphWrite::Edge {
        from: Place::Node(token),
        relation: SELECTS.into(),
        to: Place::Node(c),
        weight,
    }));
    writes.push(GraphWrite::Attr {
        at: Place::Node(token),
        name: READ_MADE.into(),
        value: Value::int(crate::clause_read::INTERVENTION),
    });
    apply_writes(g, None, &writes).map_err(SelectsEditError::Write)?;
    Ok(GraphEdit::Selects {
        token,
        to: to.to_vec(),
    })
}
