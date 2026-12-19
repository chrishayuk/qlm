//! **The control edit** ([`GraphEditRequest::ControlEdge`](super::edit_request::GraphEditRequest::ControlEdge)): an
//! edge of [`CONTROL_RELATION`], a relation no read addresses, between two existing Token nodes. It is the control arm
//! of a graph-dependence comparison (E-control: "an edit to a relation no read uses"). An edit through the same route
//! as every other graph edit (checked whole, written through the C1 writer, logged, marked, re-applied by
//! reconstruction) changes the graph, and a session's predictions afterwards must be bit-identical, with nothing that
//! depended on the graph before the edit changed. A difference is a finding: some read consumes what it should not.
//!
//! Nothing in the engine may read [`CONTROL_RELATION`]: `tests/control_edit.rs` checks that its name appears only in
//! this module and in the authority table, and that every caller of `Graph::out_edges` (the untyped edge reader) is
//! on a reviewed list. That scan is a tripwire; the evidence is the bit-identity of the control arm.
//!
//! **Valid only while no budget binds.** A control edge takes room: the newest Token's out-degree against the graph's
//! `max_edges` (the numeric read's offer room, the C1 writer's budget checks). Where a budget binds, the edited
//! session can be refused where its twin is not. A control comparison therefore asserts equal refusals as well as
//! equal probabilities, and reports any budget that bound.
//!
//! A self-loop and a duplicate of an edge already written are refused: neither is a relation between two occurrences
//! that the treatment arm could write.

use super::graph_edit::GraphEdit;
use crate::cycle::{apply_writes, GraphWrite, Place, WriteRefusal};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;

/// The control edit's relation. No read addresses it.
pub const CONTROL_RELATION: &str = "control.unused";

/// The control edge's weight (a weight no read sees: the relation is never addressed).
const CONTROL_WEIGHT: f64 = 1.0;

/// Why a control edit was refused. Nothing was changed.
#[derive(Clone, Debug, PartialEq)]
pub enum ControlEditError {
    /// An end of the edge is not a Token node.
    NotAToken(NodeId),
    /// Both ends are the same Token.
    SelfLoop(NodeId),
    /// The control edge `from --> to` is already on the graph.
    Duplicate { from: NodeId, to: NodeId },
    /// A region is open on the graph.
    RegionOpen,
    /// The C1 writer refused the edge (a budget, typed).
    Write(WriteRefusal),
}

impl std::fmt::Display for ControlEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ControlEditError::NotAToken(n) => {
                write!(f, "a control edge joins Token nodes: node {n} is not one")
            }
            ControlEditError::SelfLoop(n) => {
                write!(f, "a control edge joins two Tokens: both ends are node {n}")
            }
            ControlEditError::Duplicate { from, to } => {
                write!(f, "the control edge {from} -> {to} is already on the graph")
            }
            ControlEditError::RegionOpen => f.write_str("a control edit while a region is open"),
            ControlEditError::Write(e) => write!(f, "the control edge was refused: {e}"),
        }
    }
}

impl std::error::Error for ControlEditError {}

/// Writes the control edge `from --control.unused--> to` between two Token nodes through the C1 writer; its record.
pub(super) fn add_control_edge(
    g: &mut Graph,
    from: NodeId,
    to: NodeId,
) -> Result<GraphEdit, ControlEditError> {
    for n in [from, to] {
        if g.token_nodes().binary_search(&n).is_err() {
            return Err(ControlEditError::NotAToken(n));
        }
    }
    if from == to {
        return Err(ControlEditError::SelfLoop(from));
    }
    let written = (g.types.get(CONTROL_RELATION))
        .is_some_and(|rel| g.edges(from, rel).iter().any(|e| e.dst == to));
    if written {
        return Err(ControlEditError::Duplicate { from, to });
    }
    if g.open_regions() > 0 {
        return Err(ControlEditError::RegionOpen);
    }
    let edge = GraphWrite::Edge {
        from: Place::Node(from),
        relation: CONTROL_RELATION.into(),
        to: Place::Node(to),
        weight: CONTROL_WEIGHT,
    };
    apply_writes(g, None, &[edge]).map_err(ControlEditError::Write)?;
    Ok(GraphEdit::ControlEdge { from, to })
}
