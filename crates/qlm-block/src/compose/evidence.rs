//! **Mask evidence.** A [`MaskTerm`] as the operator of a distribution step of the cycle (the one implementation of the term, shared
//! with the checkpoint's mixture section): a log-linear term over a supplied token mask, split
//! by whether the token has occurred in the document,
//!
//! log q(x) = log p(x) + g_new · [mask(x) ∧ x unseen] + g_old · [mask(x) ∧ x seen] - log Z,
//!
//! active once `after_segments` segments (end tokens) have completed (0 or 1: the term's
//! `after_end`); before that the distribution is unchanged. The mask is data (e.g. a research
//! heuristic's name-like tokens); "seen" is every word of the working graph's Token nodes, the end token
//! included: the operator reads it there at each position and keeps no state.
//!
//! Reference: `q-lm-arch/v6/entcons.py` (`EntBackend`, `_ES`: `after_segments` 1).

use super::config::MaskEvidenceConfig;
use crate::cycle::{Operator, Output, Physical};
use crate::mix::MaskTerm;
use qlm_program::capability::Id;
use qlm_program::template::ContentHasher;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;
use std::sync::Arc;

/// The version of what a mask evidence step's content means. Part of its id.
pub const MASK_EVIDENCE_SEMANTICS: &str = "qlm-block/mask-evidence/1";

/// The term and its content id (SHA-256 over [`MASK_EVIDENCE_SEMANTICS`], the mask, the two weights and the
/// activating token); "seen" is read from the graph's Token nodes.
#[derive(Clone, Debug)]
pub struct MaskEvidence {
    term: Arc<MaskTerm>,
    id: Id,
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
    /// `mask` covers the vocabulary the term acts on.
    pub fn new(cfg: MaskEvidenceConfig, mask: Arc<Vec<bool>>, end: u32) -> Result<Self, String> {
        Self::of(Arc::new(mask_term(&cfg, mask.to_vec(), end)?))
    }

    /// The operator of a term (checked here).
    pub fn of(term: Arc<MaskTerm>) -> Result<Self, String> {
        term.check()?;
        let mut h = ContentHasher::new(MASK_EVIDENCE_SEMANTICS);
        h.n(term.mask.len() as u64);
        term.mask.iter().for_each(|&m| h.n(u64::from(m)));
        h.f64(term.g_unseen);
        h.f64(term.g_seen);
        match term.after_end {
            None => h.n(0),
            Some(e) => {
                h.n(1);
                h.n(u64::from(e));
            }
        }
        Ok(MaskEvidence {
            id: h.finish(),
            term,
        })
    }

    pub fn term(&self) -> &MaskTerm {
        &self.term
    }

    /// Which words of the mask's vocabulary are on `g`'s Token nodes. A word outside it is refused.
    pub fn seen(&self, g: &Graph) -> Result<Vec<bool>, String> {
        let mut seen = vec![false; self.term.mask.len()];
        for &n in g.token_nodes() {
            let t = g.token(n).and_then(|t| usize::try_from(t).ok());
            match t.and_then(|t| seen.get_mut(t)) {
                Some(s) => *s = true,
                None => {
                    return Err(format!(
                        "mask evidence: a Token node holds {:?}, outside the mask's vocabulary",
                        g.token(n)
                    ))
                }
            }
        }
        Ok(seen)
    }

    /// Whether the term acts at the current position of `g`.
    pub fn active(&self, g: &Graph) -> Result<bool, String> {
        let seen = self.seen(g)?;
        Ok(self.term.after_end.is_none_or(|e| seen[e as usize]))
    }

    /// The term applied to log-probabilities over the mask's vocabulary.
    pub fn apply_to(&self, g: &Graph, lp: &[f64]) -> Result<Vec<f64>, String> {
        self.term.apply(lp, &self.seen(g)?)
    }
}

impl Operator for MaskEvidence {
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
        let seen = self.seen(g)?;
        Ok(Output {
            row: self.term.apply(row, &seen)?,
            // charged at its declared bound: the term does not count its own operations
            work: self.work(),
            counted: Physical {
                nodes_read: g.token_nodes().len() as u64,
                held: (seen.len() + row.len()) as u64,
            },
        })
    }

    /// Per word of the vocabulary: the term's addition and the normalisation.
    fn work(&self) -> u64 {
        2 * self.term.mask.len() as u64
    }

    /// Every Token node (each word is looked at once); the seen flags and the output row held.
    fn physical(&self, g: &Graph) -> Physical {
        Physical {
            nodes_read: g.token_nodes().len() as u64,
            held: 2 * self.term.mask.len() as u64,
        }
    }
}
