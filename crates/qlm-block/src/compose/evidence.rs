//! **Mask evidence.** A log-linear term over a supplied token mask, split by whether the token
//! has occurred in the document:
//!
//! log q(x) = log p(x) + g_new · [mask(x) ∧ x unseen] + g_old · [mask(x) ∧ x seen] - log Z,
//!
//! active once `after_segments` segments (end tokens) have completed; before that the
//! distribution is unchanged. The mask is data (e.g. a research heuristic's name-like tokens);
//! "seen" is every token pushed to the document, the end token included.
//!
//! Reference: `q-lm-arch/v6/entcons.py` (`EntBackend`, `_ES`: `after_segments` 1).

use super::config::MaskEvidenceConfig;
use super::stage::{ComposeStage, Pushed};
use crate::readout::logsumexp;
use std::sync::Arc;

/// The term with its document state.
#[derive(Clone, Debug)]
pub struct MaskEvidence {
    cfg: MaskEvidenceConfig,
    mask: Arc<Vec<bool>>,
    end: u32,
    seen: Vec<bool>,
    segments: usize,
}

impl MaskEvidence {
    /// A fresh document. `mask` covers the vocabulary the term acts on.
    pub fn new(cfg: MaskEvidenceConfig, mask: Arc<Vec<bool>>, end: u32) -> Result<Self, String> {
        if !(cfg.g_new.is_finite() && cfg.g_old.is_finite()) {
            return Err("mask evidence coefficients must be finite".into());
        }
        if mask.is_empty() || end as usize >= mask.len() {
            return Err(format!(
                "a mask over {} tokens does not cover the end token {end}",
                mask.len()
            ));
        }
        let n = mask.len();
        Ok(MaskEvidence {
            cfg,
            mask,
            end,
            seen: vec![false; n],
            segments: 0,
        })
    }

    /// Completed segments so far.
    pub fn segments(&self) -> usize {
        self.segments
    }
    /// Whether the term acts at the current position.
    pub fn active(&self) -> bool {
        self.segments >= self.cfg.after_segments
    }
    pub fn seen(&self, tok: u32) -> bool {
        self.seen.get(tok as usize).copied().unwrap_or(false)
    }

    /// The term applied to log-probabilities over the mask's vocabulary.
    pub fn apply_to(&self, mut lp: Vec<f64>) -> Result<Vec<f64>, String> {
        if lp.len() != self.mask.len() {
            return Err(format!(
                "{} log-probabilities for a mask over {} tokens",
                lp.len(),
                self.mask.len()
            ));
        }
        if !self.active() {
            return Ok(lp);
        }
        for ((x, &m), &s) in lp.iter_mut().zip(self.mask.iter()).zip(&self.seen) {
            if m {
                *x += if s { self.cfg.g_old } else { self.cfg.g_new };
            }
        }
        let lz = logsumexp(&lp);
        if !lz.is_finite() {
            return Err("the mask evidence term left no mass".into());
        }
        for x in &mut lp {
            *x -= lz;
        }
        Ok(lp)
    }

    /// Record a token of the document.
    pub fn observe(&mut self, tok: u32) -> Result<(), String> {
        let Some(s) = self.seen.get_mut(tok as usize) else {
            return Err(format!("token {tok} outside the mask's vocabulary"));
        };
        *s = true;
        if tok == self.end {
            self.segments += 1;
        }
        Ok(())
    }
}

impl ComposeStage for MaskEvidence {
    fn kind(&self) -> &'static str {
        "mask_evidence"
    }
    fn apply(&self, lp: Vec<f64>) -> Result<Vec<f64>, String> {
        self.apply_to(lp)
    }
    fn push(&mut self, tok: &Pushed<'_>) -> Result<(), String> {
        self.observe(tok.token)
    }
}
