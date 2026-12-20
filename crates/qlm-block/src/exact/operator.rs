//! The exact-context memory as the operator of a distribution step ([`crate::cycle::DistributionSteps`]): the
//! context is read from the working graph's Token nodes (the last `order − 1` words, after a configured prefix),
//! the memory's distribution for it is mixed log-linearly ([`crate::mix::log_linear`]) into the input row.
//! It keeps no state: the graph is the only place the document's words are read from.

use super::ExactMemory;
use crate::cycle::{Operator, Output, Physical};
use crate::mix;
use qlm_program::capability::Id;
use qlm_program::template::ContentHasher;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, StateError};
use std::sync::Arc;

/// The version of what an exact mix's content means. Part of its id.
pub const EXACT_MIX_SEMANTICS: &str = "qlm-block/exact-mix/1";

/// The mixture's constants: log q = `k_base` · input + `w` · log max(memory, `floor`), normalised. `prefix`: the
/// words the context starts with at the start of a document.
#[derive(Clone, Debug, PartialEq)]
pub struct ExactMixConfig {
    pub k_base: f64,
    pub w: f64,
    pub floor: f64,
    pub prefix: Vec<u32>,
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
        if !(params.k_base.is_finite() && params.w.is_finite()) {
            return Err("exact mix: weights must be finite".into());
        }
        if !(params.floor > 0.0 && params.floor.is_finite()) {
            return Err("exact mix: floor must be finite and > 0".into());
        }
        if let Some(&t) = params.prefix.iter().find(|&&t| t as usize >= mem.vocab()) {
            return Err(format!("prefix token {t} outside the memory's vocabulary"));
        }
        let c = mem.config();
        let mut h = ContentHasher::new(EXACT_MIX_SEMANTICS);
        for n in [mem.vocab(), c.order, mem.tables().len()] {
            h.n(n as u64);
        }
        for x in [c.discount, c.floor, params.k_base, params.w, params.floor] {
            h.f64(x);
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
    pub fn context(&self, g: &Graph) -> Result<Vec<u32>, StateError> {
        let keep = self.mem.config().order.saturating_sub(1);
        if keep == 0 {
            return Ok(Vec::new());
        }
        let nodes = g.token_sequence()?;
        let last = &nodes[nodes.len().saturating_sub(keep)..];
        let from_prefix = (keep - last.len()).min(self.params.prefix.len());
        let mut c = self.params.prefix[self.params.prefix.len() - from_prefix..].to_vec();
        for &n in last {
            let t = g.token(n).and_then(|t| u32::try_from(t).ok());
            c.push(t.ok_or(StateError::Malformed(
                "exact mix: a Token node without a word",
            ))?);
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
        let p = &self.params;
        let context = self
            .context(g)
            .map_err(|e| format!("exact context: {e:?}"))?;
        // the words taken from Token nodes (the rest of the context is the configured prefix)
        let keep = self.mem.config().order.saturating_sub(1);
        // Validate incoming links, follow the chain, then read the suffix.
        let n = if keep == 0 { 0 } else { g.token_nodes().len() };
        let nodes_read = (2 * n + n.min(keep)) as u64;
        let memory = self.mem.dist(&context)?;
        Ok(Output {
            row: mix::log_linear(row, &memory, p.k_base, p.w, p.floor)?,
            // charged at its declared bound: the lookup and the mixture do not count their own operations
            work: self.work(),
            counted: Physical {
                nodes_read,
                held: (memory.len().max(n) + context.len()) as u64,
            },
        })
    }

    /// Per word of the vocabulary: one back-off term per order and the mixture's two terms.
    fn work(&self) -> u64 {
        self.mem.vocab() as u64 * (self.mem.config().order as u64 + 2)
    }

    /// Ordering workspace is released before the distribution is built.
    fn physical(&self, g: &Graph) -> Physical {
        let keep = self.mem.config().order.saturating_sub(1) as u64;
        let n = if keep == 0 {
            0
        } else {
            g.token_nodes().len() as u64
        };
        Physical {
            nodes_read: 2 * n + keep,
            held: (self.mem.vocab() as u64).max(n) + keep,
        }
    }
}
