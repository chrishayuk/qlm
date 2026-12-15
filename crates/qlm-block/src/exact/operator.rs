//! The exact-context memory as the operator of a distribution step ([`crate::cycle::DistributionSteps`]): the
//! context is read from the working graph's Token nodes (the last `order − 1` words, after a configured prefix),
//! the memory's distribution for it is mixed into the input row as its [`ExactMix`] says: log-linearly
//! ([`crate::mix::log_linear`]) or linearly with λ from a gate over the memory's evidence ([`crate::mix::linear`]).
//! It keeps no state: the graph is the only place the document's words are read from.

use super::ExactMemory;
use crate::cycle::{Operator, Output, Physical};
use crate::mix::ExactMix;
use qlm_program::capability::Id;
use qlm_program::template::ContentHasher;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;
use std::sync::Arc;

/// The version of what an exact mix's content means. Part of its id.
pub const EXACT_MIX_SEMANTICS: &str = "qlm-block/exact-mix/1";

/// The version of what a LINEAR exact mix's content means (a log-linear one keeps [`EXACT_MIX_SEMANTICS`] and its
/// id).
pub const EXACT_LINEAR_SEMANTICS: &str = "qlm-block/exact-mix-linear/1";

/// The mixture: `mix` (log-linear: log q = `k_base` · input + `w` · log max(memory, `floor`), normalised; linear:
/// q = (1 − λ) · input + λ · max(memory, `floor`) with λ from the gate). `prefix`: the words the context starts
/// with at the start of a document.
#[derive(Clone, Debug, PartialEq)]
pub struct ExactMixConfig {
    pub mix: ExactMix,
    pub prefix: Vec<u32>,
}

impl ExactMixConfig {
    /// A log-linear mixture (the stage before the linear one existed).
    pub fn log_linear(k_base: f64, w: f64, floor: f64, prefix: Vec<u32>) -> ExactMixConfig {
        ExactMixConfig {
            mix: ExactMix::LogLinear { k_base, w, floor },
            prefix,
        }
    }

    /// The stage's kind as a composition names it.
    pub fn kind(&self) -> &'static str {
        match self.mix {
            ExactMix::LogLinear { .. } => "exact_log_linear",
            ExactMix::Linear { .. } => "exact_linear",
        }
    }
}

/// An exact-context memory with its mixture, and the content id of both (SHA-256 over
/// [`EXACT_MIX_SEMANTICS`], the count tables, the unigram, the memory's configuration and the mixture).
#[derive(Clone, Debug)]
pub struct ExactMixStep {
    mem: Arc<ExactMemory>,
    params: ExactMixConfig,
    id: Id,
}

impl ExactMixStep {
    /// Checks the mixture against the memory and takes the content id.
    pub fn new(mem: Arc<ExactMemory>, params: ExactMixConfig) -> Result<ExactMixStep, String> {
        params.mix.check().map_err(|e| format!("exact mix: {e}"))?;
        if let Some(&t) = params.prefix.iter().find(|&&t| t as usize >= mem.vocab()) {
            return Err(format!("prefix token {t} outside the memory's vocabulary"));
        }
        let c = mem.config();
        let mut h = ContentHasher::new(match params.mix {
            ExactMix::LogLinear { .. } => EXACT_MIX_SEMANTICS,
            ExactMix::Linear { .. } => EXACT_LINEAR_SEMANTICS,
        });
        for n in [mem.vocab(), c.order, mem.tables().len()] {
            h.n(n as u64);
        }
        match &params.mix {
            ExactMix::LogLinear { k_base, w, floor } => {
                for x in [c.discount, c.floor, *k_base, *w, *floor] {
                    h.f64(x);
                }
            }
            ExactMix::Linear {
                floor,
                gate,
                features,
            } => {
                for x in [c.discount, c.floor, *floor, gate.bias] {
                    h.f64(x);
                }
                h.n(gate.coef.len() as u64);
                gate.coef.iter().for_each(|&x| h.f64(x));
                h.n(features.len() as u64);
                features.iter().for_each(|f| h.text(&f.name()));
            }
        }
        for rows in mem.tables() {
            h.n(rows.len() as u64);
            rows.ctx.iter().for_each(|&k| h.n(k));
            rows.next.iter().for_each(|&t| h.n(u64::from(t)));
            rows.count.iter().for_each(|&n| h.n(u64::from(n)));
        }
        h.n(mem.unigram().len() as u64);
        mem.unigram().iter().for_each(|&x| h.f64(x));
        h.n(params.prefix.len() as u64);
        params.prefix.iter().for_each(|&t| h.n(u64::from(t)));
        // class keys only when present: a memory without them keeps its id
        if let Some(k) = mem.classes() {
            h.text("key_classes");
            h.n(k.offsets.len() as u64);
            k.offsets
                .iter()
                .for_each(|o| h.n(o.map_or(0, |j| j as u64 + 1)));
            h.n(k.tables.len() as u64);
            for t in &k.tables {
                h.n(t.len() as u64);
                t.iter().for_each(|&c| h.n(u64::from(c)));
            }
        }
        Ok(ExactMixStep {
            id: h.finish(),
            mem,
            params,
        })
    }

    pub fn memory(&self) -> &Arc<ExactMemory> {
        &self.mem
    }

    pub fn params(&self) -> &ExactMixConfig {
        &self.params
    }

    /// The context the memory reads on `g`: the last `order − 1` words of prefix + the graph's Token nodes.
    pub fn context(&self, g: &Graph) -> Result<Vec<u32>, String> {
        let keep = self.mem.config().order.saturating_sub(1);
        let nodes = g.token_nodes();
        let last = &nodes[nodes.len().saturating_sub(keep)..];
        let from_prefix = (keep - last.len()).min(self.params.prefix.len());
        let mut c = self.params.prefix[self.params.prefix.len() - from_prefix..].to_vec();
        for &n in last {
            let t = g.token(n).and_then(|t| u32::try_from(t).ok());
            c.push(t.ok_or("exact mix: a Token node without a word")?);
        }
        Ok(c)
    }
}

impl Operator for ExactMixStep {
    fn content(&self) -> Id {
        self.id
    }

    fn apply(
        &self,
        g: &Graph,
        _position: NodeId,
        _newest: NodeId,
        row: &[f64],
    ) -> Result<Output, String> {
        let context = self.context(g)?;
        // the words taken from Token nodes (the rest of the context is the configured prefix)
        let keep = self.mem.config().order.saturating_sub(1);
        let nodes_read = g.token_nodes().len().min(keep) as u64;
        let memory = self.mem.dist(&context)?;
        Ok(Output {
            row: self.params.mix.apply(row, &memory, &self.mem, &context)?,
            // charged at its declared bound: the lookup and the mixture do not count their own operations
            work: self.work(),
            counted: Physical {
                nodes_read,
                held: (memory.len() + context.len()) as u64,
            },
        })
    }

    /// Per word of the vocabulary: one back-off term per order and the mixture's two terms (the linear gate's
    /// features are per context, not per word).
    fn work(&self) -> u64 {
        self.mem.vocab() as u64 * (self.mem.config().order as u64 + 2)
    }

    /// The last `order − 1` Token nodes; the memory's distribution and the context held.
    fn physical(&self, _g: &Graph) -> Physical {
        let keep = self.mem.config().order.saturating_sub(1) as u64;
        Physical {
            nodes_read: keep,
            held: self.mem.vocab() as u64 + keep,
        }
    }
}
