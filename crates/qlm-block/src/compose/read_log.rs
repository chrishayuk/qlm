//! The per-read account of a composed session's numeric read (R-PY-3), for audit: every read that kept a Goal, at
//! which step, which operands it took, every Result it wrote (said, committed or orphaned), what it committed and
//! what was said in answer, and who wrote each saying.
//!
//! The session logs only what the graph does not keep: a read's Goal and its candidates as the read wrote them. When
//! the offer expires, the Goal's candidate edges are cut back to the committed Result (`NumericStep::settle`). The
//! rest is read from the graph when asked for: `asked` (committed), `responds_to` and `expresses` (said),
//! `said/author`. Logging writes nothing and changes no read.
//!
//! A read that kept no Goal is not listed: one gated off (below the read's threshold), one whose frame has no
//! quantity, or one that offered nothing. Such a read still leaves its weight on the Token (`numeric.read`).

use super::numeric_step::author;
use super::reconstruct::{Epoch, StampedNode};
use super::NUMERIC_OFFER;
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

/// A read's account, from its entry and the graph now. Its ids are bare node ids (`N = NodeId`, read off a graph)
/// or, as a session hands them out, stamped with the epoch they were taken in (`N = StampedNode`).
#[derive(Clone, Debug, PartialEq)]
pub struct ReadView<N = NodeId> {
    pub step: usize,
    pub goal: N,
    /// The nodes the read computed from: its frame's mentions, or the Results those mentions are (identity).
    pub operands: Vec<N>,
    /// Every Result the read wrote, with its probability: said, committed or orphaned.
    pub results: Vec<(N, f64)>,
    /// The Results the selector committed for the Goal.
    pub committed: Vec<N>,
    /// Each saying in answer: (its first Token, the Results it expresses, its author).
    pub said: Vec<Saying<N>>,
}

/// A saying in answer to a read.
#[derive(Clone, Debug, PartialEq)]
pub struct Saying<N = NodeId> {
    pub token: N,
    pub expresses: Vec<N>,
    pub author: Option<Mode>,
}

impl ReadView {
    /// This account, every id stamped with `epoch` (the epoch of the graph it was read from).
    pub fn stamped(self, epoch: Epoch) -> ReadView<StampedNode> {
        let s = |n| StampedNode::new(n, epoch);
        let all = |ns: Vec<NodeId>| ns.into_iter().map(s).collect();
        ReadView {
            step: self.step,
            goal: s(self.goal),
            operands: all(self.operands),
            results: self.results.into_iter().map(|(n, p)| (s(n), p)).collect(),
            committed: all(self.committed),
            said: (self.said.into_iter())
                .map(|x| Saying {
                    token: s(x.token),
                    expresses: all(x.expresses),
                    author: x.author,
                })
                .collect(),
        }
    }
}

/// The entry of the read just made at the word start after the newest Token: its own Goal, the one the read's offer
/// edge from that Token names (`NUMERIC_OFFER`). None when the read kept no Goal (it offered nothing), and for an
/// offer that is not new (one carried over to a sign word's Token is the earlier read's, already logged).
pub fn capture(g: &Graph, step: usize, last: Option<NodeId>) -> Option<ReadEntry> {
    let &token = g.token_nodes().last()?;
    let offer = g.types.get(NUMERIC_OFFER)?;
    let goal = g.edges(token, offer).first()?.dst;
    if last.is_some_and(|l| goal <= l) {
        return None;
    }
    let t = QuantityTypes::lookup(g)?;
    let candidates = (g.edges(goal, t.candidate).iter())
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

impl<M: std::ops::Deref<Target = crate::Model> + Clone> super::ComposedSession<M> {
    /// Logs the read just made, if it kept a Goal ([`capture`]).
    pub(super) fn log_read(&mut self) {
        let last = self.read_log.last().map(|e| e.goal);
        let entry = capture(&self.document().graph(), self.pushed(), last);
        self.read_log.extend(entry);
    }

    /// The account of every numeric read that kept a Goal, in order ([`view`]), its ids stamped with the current
    /// epoch. Reads that kept none are not listed.
    pub fn reads(&self) -> Vec<ReadView<StampedNode>> {
        let (g, epoch) = (self.document().graph(), self.epoch());
        (self.read_log.iter())
            .map(|e| view(&g, e).stamped(epoch))
            .collect()
    }
}
