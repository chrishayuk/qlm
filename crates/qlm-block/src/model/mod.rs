//! **The block:** the stages composed. The model holds one value per stage of the
//! architecture and runs them in order; it adds no computation of its own beyond assembling
//! the state x = [e_cur; r; f] (the arm's blocks).
//!
//! Layout: this module holds the model's parts and accessors; `load` (from a checkpoint),
//! `routing` (addressing and routes), `execute` (the per-position code path, execution modes,
//! evaluation), `intervene` (counterfactuals on a recorded provenance).

mod execute;
mod identity;
mod intervene;
mod load;
pub mod native_config;
mod routing;

pub use load::{composition_features, COMPOSED_REFUSED, SUPPORTED};

pub use identity::Derivation;

use crate::address::{Addressing, Relevance};
use crate::attention::AttentionConfig;
use crate::embed::Embeddings;
use crate::memory::Memory;
use crate::readout::Readout;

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
    /// The checkpoint's id, or a changed model's own ([`Model::derived_from`]).
    pub id: String,
    /// What was changed since the checkpoint; `None` for a model as its checkpoint gives it.
    pub derivation: Option<Derivation>,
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
    pub readout: Readout,
    /// Story memory ([`crate::story`]): the checkpoint's `config.story` section, `None` for
    /// sentence-level models. Sentence execution (`run`, `Session`) gives the block's own
    /// distribution; story execution applies it.
    pub story: Option<crate::story::StoryMemory>,
    /// Readout terms over named rows ([`crate::readout::rows`]), added to the logits in story execution: `None`
    /// for every checkpoint without `readout-rows/1` (set with [`Model::with_readout_rows`]).
    pub readout_rows: Option<crate::readout::rows::ReadoutRows>,
}

impl Model {
    /// The same model with sparse embedding storage (identical results).
    pub fn with_sparse_embeddings(mut self) -> Self {
        self.embed = self.embed.to_sparse();
        self
    }

    /// The same model with readout terms over named rows ([`crate::readout::rows`]), or without (`None`).
    /// Refused: terms over another number of outcomes, or a table without a row for every word and END.
    pub fn with_readout_rows(
        mut self,
        rows: Option<crate::readout::rows::ReadoutRows>,
    ) -> Result<Self, String> {
        if let Some(r) = &rows {
            if r.v1() != self.v1() {
                return Err(format!(
                    "readout rows over {} outcomes; the model has {}",
                    r.v1(),
                    self.v1()
                ));
            }
            // every token a story can push (words and END, `0..=end`) and every outcome needs a row: with this,
            // no row read can fall outside a table
            let need = self.v1().max(self.end() + 1);
            if let Some(t) = r.tables.iter().find(|t| t.rows < need) {
                return Err(format!(
                    "table {} has {} rows; a story's tokens (words and END, 0..={}) need {need}",
                    t.name,
                    t.rows,
                    self.end()
                ));
            }
        }
        self.readout_rows = rows;
        Ok(self)
    }

    /// The last step of a position's state `x` (one state row), after the sentence's own reads: the state the
    /// readout decodes, recorded in `parts` when asked. Shared by every execution mode and by sessions.
    pub(crate) fn finish_recorded(
        &self,
        x: &[f64],
        parts: Option<&mut crate::read_parts::ReadParts>,
    ) {
        if let Some(p) = parts {
            p.combined = x.to_vec();
        }
    }

    /// Whether interventions and explanations cover this model: one read, decoded directly
    /// (no readout rows).
    pub(crate) fn single_read(&self) -> bool {
        self.readout_rows.is_none()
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
