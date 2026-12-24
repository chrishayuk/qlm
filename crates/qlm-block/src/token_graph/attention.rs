//! The block's attention as an [`Address`] over Token nodes, and the route it gives.
//!
//! `s(q, j) = (q M) . k_j + bb[band(d)] + q . qb[band(d)]`, where `q` is the query node's
//! [`super::KEY`] row, `k_j` a candidate's, and `d` their distance in the graph's token index
//! (the sentence node, START, is one token before the sentence's first). This is the scoring of
//! [`crate::Addressing::scores`] (earlier words) and [`crate::Addressing::score`] (self and START),
//! computed by the same functions on rows read from the graph.
//!
//! Relation to [`qlm_wgraph::DenseBilinear`]: the content term is `DenseBilinear` with `Q = M`
//! and `K = I` (bit for bit; checked in the tests); the band term is not expressible as its
//! per-candidate attribute bias, as the band depends on the query-candidate distance and, with
//! `qb`, on the query too. The self and START candidates keep the array path's summation order
//! ([`crate::Addressing::pair_score`]).

use crate::address::{Addressing, Relevance};
use crate::attention::{slots, Candidates};
use crate::model::Model;
use crate::route::{matched_route, Policy, Route};
use qlm_wgraph::basics::{NodeId, TypeId};
use qlm_wgraph::{Address, DenseRows, Graph, StateError};

use super::TokenGraph;

/// The block's bilinear attention over the token nodes of one sentence.
#[derive(Clone, Copy, Debug)]
pub struct BlockAttention<'a> {
    pub addressing: &'a Addressing,
    pub rel: &'a Relevance,
    /// Which candidates beyond the earlier words, and the window.
    pub candidates: Candidates,
    /// The dense type of the addressing rows.
    pub key: TypeId,
    /// The sentence node: the candidates are its member Tokens (and it, as START).
    pub sentence: NodeId,
}

fn row<'a>(rows: &DenseRows<'a>, n: NodeId) -> Result<&'a [f64], StateError> {
    (rows.row_of(n))
        .map(|r| rows.row(r))
        .ok_or(StateError::Malformed(
            "an addressed node without an addressing row",
        ))
}

impl BlockAttention<'_> {
    /// Every candidate for query node `from` with its score, in the array path's candidate
    /// order: the earlier token nodes of the sentence (within the window, if any) in token
    /// order, then `from` itself and the sentence node (START) when the candidates include them.
    /// The sentence node as query (a sentence's first position) addresses nothing.
    ///
    /// Refused: an undeclared key type or one whose width is not q1, a query that is neither the
    /// sentence node nor one of its token nodes, a candidate without a row.
    pub fn scored(&self, g: &Graph, from: NodeId) -> Result<Vec<(NodeId, f64)>, StateError> {
        self.score_with_order(g, from, None)
    }

    fn score_with_order(
        &self,
        g: &Graph,
        from: NodeId,
        tg: Option<&TokenGraph>,
    ) -> Result<Vec<(NodeId, f64)>, StateError> {
        let rows =
            (g.dense_rows(self.key)).ok_or(StateError::Malformed("an undeclared dense type"))?;
        let a = self.addressing;
        if rows.width() != a.q1 {
            return Err(StateError::Malformed(
                "addressing rows whose width is not q1",
            ));
        }
        if from == self.sentence {
            return Ok(Vec::new());
        }
        let toks = match tg {
            Some(tg) => tg.order(g)?,
            None => std::borrow::Cow::Owned(g.sentence_order(self.sentence)?),
        };
        let oq = if toks.last() == Some(&from) {
            toks.len() - 1
        } else {
            toks.iter()
                .position(|&n| n == from)
                .ok_or(StateError::Malformed(
                    "a query that is not a token node of the sentence",
                ))?
        };
        let q = row(&rows, from)?;
        // the prediction's position t: the query is the token at sentence position t - 1
        let t = oq + 1;
        let c = self.candidates;
        let lo = match c.window {
            Some(w) => oq.saturating_sub(w),
            None => 0,
        };
        let mut out = Vec::with_capacity(oq - lo + 2);
        if lo < oq {
            let qy = a.query(q, self.rel);
            // a sentence's rows are written in token order: the next row is the usual place of
            // the next token's (checked by its owner; otherwise looked up)
            let mut r = rows.row_of(toks[lo]).unwrap_or(0);
            for (o, &n) in toks.iter().enumerate().take(oq).skip(lo) {
                if rows.owner(r) != Some(n) {
                    r = (rows.row_of(n)).ok_or(StateError::Malformed(
                        "an addressed node without an addressing row",
                    ))?;
                }
                out.push((n, a.key_score(&qy, rows.row(r), oq - o, self.rel)));
                r += 1;
            }
        }
        if c.self_node {
            out.push((from, a.pair_score(q, q, 0, self.rel)));
        }
        if c.start {
            let s = row(&rows, self.sentence)?;
            out.push((self.sentence, a.pair_score(q, s, t, self.rel)));
        }
        Ok(out)
    }
}

impl Address for BlockAttention<'_> {
    /// [`BlockAttention::scored`], highest first, ties in sentence order with START first.
    fn address(&self, g: &mut Graph, from: NodeId) -> Result<Vec<(NodeId, f64)>, StateError> {
        let mut out = self.scored(g, from)?;
        out.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| (b.0 == self.sentence).cmp(&(a.0 == self.sentence)))
        });
        Ok(out)
    }
}

impl Model {
    /// The block's attention over a token graph's current sentence under a relevance and
    /// candidate set (the primary head's: `self.relevance`, `self.attention.candidates`).
    pub fn graph_attention<'a>(
        &'a self,
        tg: &TokenGraph,
        rel: &'a Relevance,
        candidates: Candidates,
    ) -> BlockAttention<'a> {
        BlockAttention {
            addressing: &self.address,
            rel,
            candidates,
            key: tg.key(),
            sentence: tg.sentence(),
        }
    }

    /// The route at the token graph's next position: [`Model::route_at`] with the candidates
    /// addressed on the graph ([`BlockAttention`]) instead of the token array. Equal to it bit
    /// for bit. Refused: an `Explicit` policy (a session never holds one) or a malformed graph.
    pub fn route_on_graph(&self, tg: &TokenGraph, policy: &Policy) -> Result<Route, StateError> {
        self.route_recorded(tg, policy, None)
    }

    pub(crate) fn route_recorded(
        &self,
        tg: &TokenGraph,
        policy: &Policy,
        mut record: Option<&mut Vec<(usize, f64)>>,
    ) -> Result<Route, StateError> {
        if !self.arm.attention {
            return Ok(Vec::new());
        }
        let g = tg.graph_ref();
        let from = tg.query_in(&g)?;
        let at = self.graph_attention(tg, &self.relevance, self.attention.candidates);
        let mut fitted = || -> Result<Route, StateError> {
            let cand = at.score_with_order(&g, from, Some(tg))?;
            let scores: Vec<f64> = cand.iter().map(|&(_, s)| s).collect();
            let pos = tg.positions_of(&g, cand.iter().map(|c| c.0));
            if let Some(out) = record.as_deref_mut() {
                out.extend(pos.iter().copied().zip(scores.iter().copied()));
            }
            Ok(slots(self.attention.weigh(&scores), |i| pos[i]))
        };
        match policy {
            Policy::Explicit(_) => Err(StateError::Malformed(
                "explicit routes are not addressed on the graph",
            )),
            Policy::Threshold => fitted(),
            Policy::Matched(rank) => {
                let tpl = fitted()?;
                if tpl.is_empty() {
                    return Ok(tpl);
                }
                // every earlier word, in position order (index = position)
                let words = self.graph_attention(tg, rank, Candidates::default());
                let rank: Vec<f64> = words
                    .score_with_order(&g, from, Some(tg))?
                    .iter()
                    .map(|x| x.1)
                    .collect();
                Ok(matched_route(&tpl, &rank))
            }
        }
    }
}

impl Model {
    /// Further head `h`'s route at the token graph's next position: [`Model::head_route`] with
    /// the candidates addressed on the graph `g` (borrowed from `tg`) under the head's relevance
    /// and candidates. Equal to it bit for bit.
    pub fn head_route_on_graph(
        &self,
        h: &crate::heads::Head,
        tg: &TokenGraph,
        g: &Graph,
    ) -> Result<Route, StateError> {
        let at = self.graph_attention(tg, &h.relevance, h.attention.candidates);
        let cand = at.score_with_order(g, tg.query_in(g)?, Some(tg))?;
        let scores: Vec<f64> = cand.iter().map(|&(_, s)| s).collect();
        let pos = tg.positions_of(g, cand.iter().map(|c| c.0));
        Ok(slots(h.attention.weigh(&scores), |i| pos[i]))
    }
}
