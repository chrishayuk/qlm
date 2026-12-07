//! **Mask evidence.** The stage of a [`MaskTerm`] (the one implementation of the term, shared
//! with the checkpoint's mixture section): a log-linear term over a supplied token mask, split
//! by whether the token has occurred in the document,
//!
//! log q(x) = log p(x) + g_new · [mask(x) ∧ x unseen] + g_old · [mask(x) ∧ x seen] - log Z,
//!
//! active once `after_segments` segments (end tokens) have completed (0 or 1: the term's
//! `after_end`); before that the distribution is unchanged. The mask is data (e.g. a research
//! heuristic's name-like tokens); "seen" is every token pushed to the document, the end token
//! included.
//!
//! Reference: `q-lm-arch/v6/entcons.py` (`EntBackend`, `_ES`: `after_segments` 1).

use super::config::MaskEvidenceConfig;
use super::stage::{ComposeStage, Pushed};
use crate::mix::MaskTerm;
use std::sync::Arc;

/// The term with its document state.
#[derive(Clone, Debug)]
pub struct MaskEvidence {
    term: Arc<MaskTerm>,
    seen: Vec<bool>,
}

/// The term of a configuration over `mask` (`after_segments` 0: always on; 1: on after the
/// first `end`).
pub fn mask_term(cfg: &MaskEvidenceConfig, mask: Vec<bool>, end: u32) -> Result<MaskTerm, String> {
    let after_end = match cfg.after_segments {
        0 => None,
        1 => Some(end),
        n => {
            return Err(format!(
                "mask evidence after {n} segments: 0 or 1 are supported"
            ))
        }
    };
    if mask.is_empty() || end as usize >= mask.len() {
        return Err(format!(
            "a mask over {} tokens does not cover the end token {end}",
            mask.len()
        ));
    }
    let t = MaskTerm {
        mask,
        g_unseen: cfg.g_new,
        g_seen: cfg.g_old,
        after_end,
    };
    t.check()?;
    Ok(t)
}

/// The configuration of a term (the inverse of [`mask_term`]; `after_end` must be `end` or
/// none).
pub fn evidence_config(t: &MaskTerm, end: u32) -> Result<MaskEvidenceConfig, String> {
    let after_segments = match t.after_end {
        None => 0,
        Some(e) if e == end => 1,
        Some(e) => {
            return Err(format!(
                "a mask term after token {e}: the composition supports the end token {end}"
            ))
        }
    };
    Ok(MaskEvidenceConfig {
        g_new: t.g_unseen,
        g_old: t.g_seen,
        after_segments,
    })
}

impl MaskEvidence {
    /// A fresh document. `mask` covers the vocabulary the term acts on.
    pub fn new(cfg: MaskEvidenceConfig, mask: Arc<Vec<bool>>, end: u32) -> Result<Self, String> {
        Ok(Self::of(Arc::new(mask_term(&cfg, mask.to_vec(), end)?)))
    }

    /// A fresh document of a (checked) term.
    pub fn of(term: Arc<MaskTerm>) -> Self {
        let n = term.mask.len();
        MaskEvidence {
            term,
            seen: vec![false; n],
        }
    }

    pub fn term(&self) -> &MaskTerm {
        &self.term
    }
    /// Whether the term acts at the current position.
    pub fn active(&self) -> bool {
        self.term.after_end.is_none_or(|e| self.seen[e as usize])
    }
    pub fn seen(&self, tok: u32) -> bool {
        self.seen.get(tok as usize).copied().unwrap_or(false)
    }

    /// The term applied to log-probabilities over the mask's vocabulary.
    pub fn apply_to(&self, lp: Vec<f64>) -> Result<Vec<f64>, String> {
        self.term.apply(&lp, &self.seen)
    }

    /// Record a token of the document.
    pub fn observe(&mut self, tok: u32) -> Result<(), String> {
        let Some(s) = self.seen.get_mut(tok as usize) else {
            return Err(format!("token {tok} outside the mask's vocabulary"));
        };
        *s = true;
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
