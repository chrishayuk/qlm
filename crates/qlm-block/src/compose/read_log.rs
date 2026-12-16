//! The per-read account of a composed session's numeric read (R-PY-3), for audit: every read that wrote a Goal, at
//! which step, which operands it took, every Result it wrote (said, committed or orphaned), what it committed and
//! what was said in answer, and who wrote each saying.
//!
//! The session logs only what the graph does not keep: a read's Goal and its candidates as the read wrote them. When
//! the offer expires, the Goal's candidate edges are cut back to the committed Result (`NumericStep::settle`). The
//! rest is read from the graph when asked for: `asked` (committed), `responds_to` and `expresses` (said),
//! `said/author`. Logging writes nothing and changes no read.

use super::numeric_step::author;
use crate::quantity::graph::QuantityTypes;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, NodeKind};

/// What the session logs of one read.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadEntry {
    /// The session's step: the number of ids pushed when the read was made.
    pub step: usize,
    pub goal: NodeId,
    /// The Goal's candidate edges as the read wrote them: (node, probability).
    pub candidates: Vec<(NodeId, f64)>,
}

/// A read's account, from its entry and the graph now.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadView {
    pub step: usize,
    pub goal: NodeId,
    /// The nodes the read computed from: its frame's mentions, or the Results those mentions are (identity).
    pub operands: Vec<NodeId>,
    /// Every Result the read wrote, with its probability: said, committed or orphaned.
    pub results: Vec<(NodeId, f64)>,
    /// The Results the selector committed for the Goal.
    pub committed: Vec<NodeId>,
    /// Each saying in answer: (its first Token, the Results it expresses, its author).
    pub said: Vec<Saying>,
}

/// A saying in answer to a read.
#[derive(Clone, Debug, PartialEq)]
pub struct Saying {
    pub token: NodeId,
    pub expresses: Vec<NodeId>,
    pub author: Option<Mode>,
}

/// The entry of a read just made: `Some` when the newest Goal is newer than `last` (the last logged one).
pub fn capture(g: &Graph, step: usize, last: Option<NodeId>) -> Option<ReadEntry> {
    let goal = *g.nodes_of(NodeKind::Goal).last()?;
    if last.is_some_and(|l| goal <= l) {
        return None;
    }
    let t = QuantityTypes::lookup(g)?;
    let candidates = g
        .edges(goal, t.candidate)
        .iter()
        .map(|e| (e.dst, e.weight))
        .collect();
    Some(ReadEntry {
        step,
        goal,
        candidates,
    })
}

/// A read's account now. A candidate written after its Goal is a Result of this read; an earlier one is an operand
/// (node ids only grow).
pub fn view(g: &Graph, e: &ReadEntry) -> ReadView {
    let (mut operands, mut results) = (vec![], vec![]);
    for &(n, w) in &e.candidates {
        if n > e.goal && g.kind(n) == Some(NodeKind::Result) {
            results.push((n, w));
        } else {
            operands.push(n);
        }
    }
    let Some(t) = QuantityTypes::lookup(g) else {
        return ReadView {
            step: e.step,
            goal: e.goal,
            operands,
            results,
            committed: vec![],
            said: vec![],
        };
    };
    let committed = g.edges(e.goal, t.asked).iter().map(|x| x.dst).collect();
    let said_author = g.types.get(author::SAID_AUTHOR);
    let said = (g.incoming(e.goal, t.responds_to).into_iter())
        .map(|token| Saying {
            token,
            expresses: g.edges(token, t.expresses).iter().map(|x| x.dst).collect(),
            author: said_author
                .and_then(|a| g.attr(token, a))
                .and_then(author::decode),
        })
        .collect();
    ReadView {
        step: e.step,
        goal: e.goal,
        operands,
        results,
        committed,
        said,
    }
}
