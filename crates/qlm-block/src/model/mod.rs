//! **The block:** the stages composed. The model holds one value per stage of the
//! architecture and runs them in order; it adds no computation of its own beyond assembling
//! the state x = [e_cur; r; f; g] (the arm's blocks, and the optional role block g).
//!
//! Layout: this module holds the model's parts and accessors; `load` (from a checkpoint),
//! `routing` (addressing and routes), `execute` (the per-position code path, execution modes,
//! evaluation), `intervene` (counterfactuals on a recorded provenance).

mod execute;
mod intervene;
mod load;
mod routing;

use crate::address::{Addressing, Relevance};
use crate::attention::AttentionConfig;
use crate::embed::Embeddings;
use crate::memory::Memory;
use crate::readout::Readout;
use crate::role::{Role, RoleFilter};

/// Which stages the block uses (the FBLOCK arms: F0 [e], F1 [e; r], F2 [e; f(e)], F3 [e; r; f([e; r])]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arm {
    pub attention: bool,
    pub memory: bool,
}

impl Arm {
    pub fn name(&self) -> &'static str {
        match (self.attention, self.memory) {
            (false, false) => "F0",
            (true, false) => "F1",
            (false, true) => "F2",
            (true, true) => "F3",
        }
    }
    pub fn blocks(&self) -> usize {
        1 + self.attention as usize + self.memory as usize
    }
}

#[derive(Clone, Debug)]
pub struct Model {
    pub id: String,
    pub arm: Arm,
    /// Words; END = v (output only), START = v + 1 (input only).
    pub v: usize,
    pub embed: Embeddings,
    /// The value table: what a read returns for each token. `None` means the embedding itself
    /// (every model so far). Replaceable independently of addressing, routing and memory.
    pub values: Option<Embeddings>,
    pub address: Addressing,
    pub relevance: Relevance,
    /// Read budget of the fitted routing rule (the checkpoint's `top`).
    pub top: usize,
    /// How a position's read is formed: candidates, selection, weighting
    /// ([`AttentionConfig`]). From the checkpoint's `attention` section, or the fitted rule.
    pub attention: AttentionConfig,
    pub memory: Option<Memory>,
    /// The optional role block ([`Role`]): the checkpoint's `role` section. `None` for every
    /// checkpoint without one (their states and results are unchanged).
    pub role: Option<Role>,
    pub readout: Readout,
}

impl Model {
    /// The role columns at positions 0..n of `seq` (n <= seq.len() + 1): the filter reads
    /// `seq[t - 1]` before position t, from a sentence start. Empty rows without a role block.
    pub fn role_features(&self, seq: &[usize], n: usize) -> Vec<Vec<f64>> {
        let Some(role) = &self.role else {
            return vec![Vec::new(); n];
        };
        let mut f = role.start();
        (0..n)
            .map(|t| {
                if t > 0 {
                    role.push(&mut f, seq[t - 1]);
                }
                role.feature(&f, if t == 0 { self.start() } else { seq[t - 1] })
            })
            .collect()
    }

    /// A role filter at a sentence start (sessions), if the model has a role block.
    pub(crate) fn role_filter(&self) -> Option<RoleFilter> {
        self.role.as_ref().map(Role::start)
    }

    /// Width of the role columns (0 without a role block).
    pub fn role_width(&self) -> usize {
        self.role.as_ref().map_or(0, |r| r.dim)
    }

    /// The same model with sparse embedding storage (identical results).
    pub fn with_sparse_embeddings(mut self) -> Self {
        self.embed = self.embed.to_sparse();
        self
    }

    /// The table reads take their vectors from.
    pub fn value_table(&self) -> &Embeddings {
        self.values.as_ref().unwrap_or(&self.embed)
    }

    /// The same model with another value table (same rows and width as the embedding).
    pub fn with_values(mut self, values: Embeddings) -> Self {
        assert_eq!(
            (values.rows(), values.d()),
            (self.embed.rows(), self.embed.d()),
            "a value table has the embedding's shape"
        );
        self.values = Some(values);
        self
    }

    pub fn d(&self) -> usize {
        self.embed.d()
    }
    pub fn v1(&self) -> usize {
        self.readout.v1
    }
    pub fn end(&self) -> usize {
        self.v
    }
    pub fn start(&self) -> usize {
        self.v + 1
    }
    /// State width D.
    pub fn width(&self) -> usize {
        self.readout.din
    }

    pub fn cur(&self, seq: &[usize]) -> Vec<usize> {
        (0..seq.len())
            .map(|t| if t == 0 { self.start() } else { seq[t - 1] })
            .collect()
    }
}
