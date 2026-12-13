//! The evidence read as the operator of a distribution step ([`crate::cycle::DistributionSteps`]): the input row
//! is the distribution below, the evidence comes from the graph's Token nodes and the position node's rows, and
//! the output row is the mixed distribution.

use super::{evidence, history, mix, state, EvidenceParams};
use crate::cycle::Operator;
use qlm_program::capability::Id;
use qlm_program::template::ContentHasher;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;
use std::sync::Arc;

/// The version of what an evidence read's content means. Part of its id.
pub const EVIDENCE_READ_SEMANTICS: &str = "qlm-block/evidence-read/1";

/// An evidence read with its content id (SHA-256 over [`EVIDENCE_READ_SEMANTICS`] and every item of its model
/// data, numbers by their IEEE-754 bits).
#[derive(Clone, Debug)]
pub struct EvidenceRead {
    params: Arc<EvidenceParams>,
    id: Id,
}

impl EvidenceRead {
    /// Checks the model data and takes its content id.
    pub fn new(params: Arc<EvidenceParams>) -> Result<EvidenceRead, String> {
        params.check()?;
        let p = &*params;
        let mut h = ContentHasher::new(EVIDENCE_READ_SEMANTICS);
        for n in [p.words, p.d, p.window, p.end as usize] {
            h.n(n as u64);
        }
        let arrays: [&[f64]; 16] = [
            &p.vectors,
            &p.bias,
            &p.rec,
            &p.rec_word,
            &p.word_free,
            &p.count,
            &p.gate,
            &p.state_word,
            &p.match1,
            &p.match1_word,
            &p.match2,
            &p.context,
            &p.topic,
            &p.topic_scale,
            &p.fades,
            &p.state_scale,
        ];
        for a in arrays {
            h.n(a.len() as u64);
            a.iter().for_each(|&x| h.f64(x));
        }
        h.f64(p.scale);
        h.n(u64::from(p.floor.is_some()));
        h.f64(p.floor.unwrap_or(0.0));
        h.n(p.edges.len() as u64);
        p.edges.iter().for_each(|&e| h.n(e as u64));
        h.n(p.cleared.len() as u64);
        p.cleared.iter().for_each(|&c| h.n(c as u64));
        h.n(p.trust.len() as u64);
        for (mode, t) in &p.trust {
            h.text(mode.name());
            (t.rows().into_iter().flatten()).for_each(|&x| h.f64(x));
        }
        p.state.content_into(&mut h);
        Ok(EvidenceRead {
            id: h.finish(),
            params,
        })
    }

    pub fn params(&self) -> &EvidenceParams {
        &self.params
    }
}

impl Operator for EvidenceRead {
    fn content(&self) -> Id {
        self.id
    }

    fn apply(
        &self,
        g: &Graph,
        position: NodeId,
        _newest: NodeId,
        row: &[f64],
    ) -> Result<crate::cycle::Output, String> {
        let p = &*self.params;
        let h = history(g, p.end)?;
        let st = state(p, g, position)?;
        let ev = evidence(p, &h, &st)?;
        // counted as it ran: every Token node and the position; the uses (four numbers each), the state, the
        // evidence and the input row it mixes into
        let counted = crate::cycle::Physical {
            nodes_read: h.uses.len() as u64 + 1,
            held: 4 * h.uses.len() as u64 + st.len() as u64 + ev.len() as u64 + row.len() as u64,
        };
        // the arithmetic is charged at its declared bound: the read does not count its own multiply-adds
        Ok(crate::cycle::Output {
            row: mix(p, row, ev)?,
            work: self.work(),
            counted,
        })
    }

    fn accepts(&self, origin: Option<qlm_wgraph::Mode>) -> Result<(), String> {
        self.params.accepts(origin)
    }

    /// Every Token node is traversed once (the read is linear in the document; the arithmetic is bounded by the
    /// window). Held: one use per Token (four numbers), the distinct-word counts, the state, and three rows over
    /// the words (evidence, input copy, output: an input row of up to twice the words fits the bound).
    fn physical(&self, g: &Graph) -> crate::cycle::Physical {
        let p = &*self.params;
        let n = g.token_nodes().len() as u64;
        let (d, s, w) = (p.d as u64, p.state_width() as u64, p.words as u64);
        crate::cycle::Physical {
            nodes_read: n + 1,
            held: 4 * n
                + 2 * n.min(w)
                + 2 * s
                + p.buckets() as u64
                + (4 + p.fades.len() as u64) * d
                + p.window as u64
                + 3 * w,
        }
    }

    /// Multiply-adds of one application, at most: the state's products, the window's uses, the topic sums and
    /// the product with every word vector.
    fn work(&self) -> u64 {
        let p = &*self.params;
        let (d, s, w) = (p.d as u64, p.state_width() as u64, p.window as u64);
        p.state.work()
            + s * (p.buckets() as u64 + d)
            + w * 4 * d
            + d * d
            + w * d * p.fades.len() as u64
            + (p.fades.len() as u64 * d) * d
            + p.words as u64 * d
    }
}
