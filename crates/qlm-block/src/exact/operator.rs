//! The exact-context memory as the operator of a distribution step ([`crate::cycle::DistributionSteps`]): the
//! context is addressed on the working graph (the `order − 1` Tokens before the position, [`Preceding`], after a
//! configured prefix), the memory's distribution for it is mixed log-linearly ([`crate::mix::log_linear`]) into the input row.
//! It keeps no state: the graph is the only place the document's words are read from.

use super::ExactMemory;
use crate::cycle::{Operator, Output, Physical};
use crate::mix;
use qlm_program::capability::Id;
use qlm_program::template::ContentHasher;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::policies::Preceding;
use qlm_wgraph::Address;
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

    /// How many words of context the memory uses.
    fn reach(&self) -> usize {
        self.mem.config().order.saturating_sub(1)
    }

    /// The Token nodes the memory reads at `position`, oldest first.
    pub fn address(&self, g: &Graph, position: NodeId) -> Result<Vec<NodeId>, StateError> {
        let nearest = Preceding { most: self.reach() }.scores(g, position)?;
        Ok(nearest.into_iter().rev().map(|(n, _)| n).collect())
    }

    /// What the memory says at `position`. The prediction, its evidence and the fit all read it here.
    pub fn read(&self, g: &Graph, position: NodeId) -> Result<ExactReading, String> {
        self.read_recorded(g, position, |_, _, _, _| {})
    }

    /// [`Self::read`], with each count used: (context length, next word, count, back-off weight).
    pub(crate) fn read_recorded(
        &self,
        g: &Graph,
        position: NodeId,
        record: impl FnMut(usize, u32, u64, f64),
    ) -> Result<ExactReading, String> {
        let nodes = (self.address(g, position)).map_err(|e| format!("exact context: {e:?}"))?;
        let prefix = &self.params.prefix;
        let from_prefix = (self.reach().saturating_sub(nodes.len())).min(prefix.len());
        let mut context = prefix[prefix.len() - from_prefix..].to_vec();
        for &n in &nodes {
            let word = g.token(n).and_then(|t| u32::try_from(t).ok());
            context.push(word.ok_or_else(|| format!("exact context: Token {n} has no word"))?);
        }
        Ok(ExactReading {
            memory: self.mem.dist_recorded(&context, |_| {}, record)?,
            nodes,
            context,
        })
    }

    /// The input row with a reading mixed in.
    pub(crate) fn mix(&self, row: &[f64], reading: &ExactReading) -> Result<Vec<f64>, String> {
        self.mix_recorded(row, reading, |_, _| {})
    }

    /// [`Self::mix`], with each outcome's two terms: the input's, then the memory's.
    pub(crate) fn mix_recorded(
        &self,
        row: &[f64],
        reading: &ExactReading,
        record: impl FnMut(f64, f64),
    ) -> Result<Vec<f64>, String> {
        let p = &self.params;
        mix::log_linear_recorded(row, &reading.memory, p.k_base, p.w, p.floor, record)
    }
}

/// One read of the memory.
#[derive(Clone, Debug, PartialEq)]
pub struct ExactReading {
    /// The Tokens read, oldest first: the witnesses of the prediction.
    pub nodes: Vec<NodeId>,
    /// Their words, after the words of the prefix that fill a context the document is too short for.
    pub context: Vec<u32>,
    /// The memory's probabilities after that context.
    pub memory: Vec<f64>,
}

impl Operator for ExactMixStep {
    fn content(&self) -> Id {
        self.id
    }

    fn apply(
        &self,
        g: &Graph,
        position: NodeId,
        _newest: NodeId,
        row: &[f64],
    ) -> Result<Output, String> {
        let reading = self.read(g, position)?;
        // Validate incoming links, follow the chain, then read the suffix.
        let n = if self.reach() == 0 {
            0
        } else {
            g.token_nodes().len()
        };
        let nodes_read = (2 * n + reading.nodes.len()) as u64;
        Ok(Output {
            row: self.mix(row, &reading)?,
            // charged at its declared bound: the lookup and the mixture do not count their own operations
            work: self.work(),
            counted: Physical {
                nodes_read,
                held: (reading.memory.len().max(n) + reading.context.len()) as u64,
            },
        })
    }

    /// Per word of the vocabulary: one back-off term per order and the mixture's two terms.
    fn work(&self) -> u64 {
        self.mem.vocab() as u64 * (self.mem.config().order as u64 + 2)
    }

    /// Ordering workspace is released before the distribution is built.
    fn physical(&self, g: &Graph) -> Physical {
        let keep = self.reach() as u64;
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
