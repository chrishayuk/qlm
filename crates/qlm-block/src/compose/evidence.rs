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
use super::document::Document;
use super::stage::{ComposeStage, Pushed};
use crate::mix::MaskTerm;
use std::sync::Arc;

/// The term; "seen" is read from the document.
#[derive(Clone, Debug)]
pub struct MaskEvidence {
    term: Arc<MaskTerm>,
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

    /// The stage of a (checked) term.
    pub fn of(term: Arc<MaskTerm>) -> Self {
        MaskEvidence { term }
    }

    pub fn term(&self) -> &MaskTerm {
        &self.term
    }
    /// Whether the term acts at the current position of `doc`.
    pub fn active(&self, doc: &Document) -> bool {
        self.term.after_end.is_none_or(|e| doc.seen(e))
    }

    /// The term applied to log-probabilities over the mask's vocabulary.
    pub fn apply_to(&self, doc: &Document, lp: Vec<f64>) -> Result<Vec<f64>, String> {
        let seen: Vec<bool> = (0..self.term.mask.len() as u32)
            .map(|t| doc.seen(t))
            .collect();
        self.term.apply(&lp, &seen)
    }
}

impl ComposeStage for MaskEvidence {
    fn kind(&self) -> &'static str {
        "mask_evidence"
    }
    fn apply(&self, doc: &Document, lp: Vec<f64>) -> Result<Vec<f64>, String> {
        self.apply_to(doc, lp)
    }
    fn push(&mut self, _: &Document, tok: &Pushed<'_>) -> Result<(), String> {
        if tok.token as usize >= self.term.mask.len() {
            return Err(format!("token {} outside the mask's vocabulary", tok.token));
        }
        Ok(())
    }
}
