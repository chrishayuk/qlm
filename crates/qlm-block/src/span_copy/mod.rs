//! **Span copy.** A copy channel over the document's earlier spans (sentences), addressed by
//! the current span's tokens and read successively ([`read`]), applied to a model's
//! distribution.
//!
//! Per prediction:
//! 1. **query:** the current span's tokens that may query (a data mask), each weighted by its
//!    salience (data, e.g. the rarity given by a readout bias). With carry on, when the
//!    query matches no span before the last, the last span becomes the query (and is not read);
//! 2. **read:** successive reads ([`read::successive_read`]): accumulated weight per span, and
//!    the first read's gate;
//! 3. **scores:** s(w) = the largest accumulated weight of a span containing w; with
//!    `exclude_prefix`, tokens of the current span (and a carried query span) score 0 (the key
//!    is not the value);
//! 4. **apply**, with strength γ (or γ + (γ_hi - γ) · gate):
//!    - zero-sum: within the remembered tokens R (the union of the stored spans), the model's
//!      mass of R is kept and re-weighted by exp(γ s); tokens outside R are unchanged;
//!    - log-linear: lp + γ s, renormalised.
//!
//! Spans are stored at each end token, without the tokens of the `skip` mask (data), and only
//! when not empty.
//!
//! Reference: `q-lm-arch/v6/eptr_backend.py` (`_Session`; spec `ekv-zs-sharp-h2g2`: hops 2,
//! ρ 0.5, sharpness gate, exclude_prefix, zero-sum, γ 2).

pub mod read;

pub use read::{successive_read, FirstGate, LaterReads, ReadResult, SpanReadConfig};

use crate::readout::logsumexp;
use std::collections::{BTreeMap, BTreeSet};

/// How the scores change the distribution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Apply {
    /// Re-weight within the remembered tokens, their total mass kept.
    ZeroSum,
    /// Add γ s to the log-probabilities and renormalise.
    LogLinear,
}

/// The channel's data and parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct SpanCopyConfig {
    /// Salience of every token (the query and next-query weights).
    pub salience: Vec<f64>,
    /// Tokens that may appear in the query.
    pub query: Vec<bool>,
    /// Tokens left out of stored spans.
    pub skip: Vec<bool>,
    /// The end token (closes a span).
    pub end: u32,
    pub read: SpanReadConfig,
    /// Strength γ, and optionally γ_hi reached at gate 1.
    pub gamma: f64,
    pub gamma_hi: Option<f64>,
    pub exclude_prefix: bool,
    pub carry: bool,
    pub apply: Apply,
}

impl SpanCopyConfig {
    pub fn check(&self) -> Result<(), String> {
        let n = self.salience.len();
        if n == 0 || self.query.len() != n || self.skip.len() != n {
            return Err(format!(
                "salience, query and skip cover {n}, {} and {} tokens",
                self.query.len(),
                self.skip.len()
            ));
        }
        if self.end as usize >= n {
            return Err(format!("end token {} outside the vocabulary", self.end));
        }
        if self.salience.iter().any(|s| !s.is_finite()) {
            return Err("salience must be finite".into());
        }
        if !self.gamma.is_finite() || self.gamma_hi.is_some_and(|g| !g.is_finite()) {
            return Err("gamma must be finite".into());
        }
        self.read.check()
    }
}

/// The channel along a document.
#[derive(Clone, Debug)]
pub struct SpanCopySession {
    cfg: SpanCopyConfig,
    max_tokens: usize,
    pushed: usize,
    spans: Vec<Vec<u32>>,
    sets: Vec<BTreeSet<u32>>,
    remembered: BTreeSet<u32>,
    cur: Vec<u32>,
}

/// One prediction's read: token scores (sparse, sorted by token) and the first read's gate.
#[derive(Clone, Debug, PartialEq)]
pub struct CopyScores {
    pub scores: Vec<(u32, f64)>,
    pub gate: f64,
}

impl SpanCopySession {
    pub fn new(cfg: SpanCopyConfig, max_tokens: usize) -> Result<Self, String> {
        cfg.check()?;
        Ok(SpanCopySession {
            cfg,
            max_tokens,
            pushed: 0,
            spans: Vec::new(),
            sets: Vec::new(),
            remembered: BTreeSet::new(),
            cur: Vec::new(),
        })
    }

    pub fn config(&self) -> &SpanCopyConfig {
        &self.cfg
    }
    /// The stored spans, oldest first.
    pub fn spans(&self) -> &[Vec<u32>] {
        &self.spans
    }

    fn may_query(&self, w: u32) -> bool {
        self.cfg.query.get(w as usize).copied().unwrap_or(false)
    }

    /// The read for the next token (None when no span is addressed).
    pub fn scores(&self) -> Option<CopyScores> {
        if self.spans.is_empty() {
            return None;
        }
        let sal = |w: u32| self.cfg.salience[w as usize];
        let mut query: BTreeMap<u32, f64> = BTreeMap::new();
        for &w in self.cur.iter().filter(|&&w| self.may_query(w)) {
            query.insert(w, sal(w));
        }
        let mut seen: BTreeSet<u32> = query.keys().copied().collect();
        let mut read = vec![false; self.spans.len()];
        let mut prefix: Vec<u32> = self.cur.clone();
        let n = self.spans.len();
        if self.cfg.carry && n > 1 {
            let matches = self.sets[..n - 1].iter().any(|t| {
                t.iter()
                    .map(|w| query.get(w).copied().unwrap_or(0.0))
                    .sum::<f64>()
                    > 0.0
            });
            if !matches {
                query = self.spans[n - 1]
                    .iter()
                    .filter(|&&w| self.may_query(w))
                    .map(|&w| (w, sal(w)))
                    .collect();
                seen.extend(query.keys().copied());
                read[n - 1] = true;
                prefix.extend(&self.spans[n - 1]);
            }
        }
        let r = successive_read(
            &self.sets,
            query,
            seen,
            read,
            &self.cfg.salience,
            &self.cfg.read,
        );
        if !r.total.iter().any(|&t| t != 0.0) {
            return None;
        }
        let mut sc: BTreeMap<u32, f64> = BTreeMap::new();
        for (s, &t) in self.spans.iter().zip(&r.total) {
            if t > 0.0 {
                for &w in s {
                    let e = sc.entry(w).or_insert(0.0);
                    *e = e.max(t);
                }
            }
        }
        if self.cfg.exclude_prefix {
            for w in &prefix {
                if let Some(e) = sc.get_mut(w) {
                    *e = 0.0;
                }
            }
        }
        Some(CopyScores {
            scores: sc.into_iter().collect(),
            gate: r.gate,
        })
    }

    /// The channel applied to `lp` (unchanged when nothing is addressed).
    pub fn next_log_probs(&self, lp: &[f64]) -> Vec<f64> {
        let Some(c) = self.scores() else {
            return lp.to_vec();
        };
        let gamma = match self.cfg.gamma_hi {
            Some(hi) => self.cfg.gamma + (hi - self.cfg.gamma) * c.gate,
            None => self.cfg.gamma,
        };
        let s: BTreeMap<u32, f64> = c.scores.into_iter().collect();
        let score = |w: usize| s.get(&(w as u32)).copied().unwrap_or(0.0);
        match self.cfg.apply {
            Apply::LogLinear => {
                let z: Vec<f64> = lp
                    .iter()
                    .enumerate()
                    .map(|(w, &l)| l + gamma * score(w))
                    .collect();
                let lz = logsumexp(&z);
                z.iter().map(|x| x - lz).collect()
            }
            Apply::ZeroSum => {
                let r: Vec<usize> = self
                    .remembered
                    .iter()
                    .map(|&w| w as usize)
                    .filter(|&w| w < lp.len())
                    .collect();
                let mut out = lp.to_vec();
                if r.is_empty() {
                    return out;
                }
                let lr: Vec<f64> = r.iter().map(|&w| lp[w]).collect();
                let mass = logsumexp(&lr);
                let zr: Vec<f64> = r.iter().map(|&w| lp[w] + gamma * score(w)).collect();
                let lz = logsumexp(&zr);
                for (&w, &z) in r.iter().zip(&zr) {
                    out[w] = z - lz + mass;
                }
                out
            }
        }
    }

    /// Push a token: the end token stores the current span (without skipped tokens, if not
    /// empty) and starts a new one.
    pub fn push(&mut self, tok: u32) -> Result<(), String> {
        if tok as usize >= self.cfg.salience.len() {
            return Err(format!("token {tok} outside the vocabulary"));
        }
        if self.pushed >= self.max_tokens {
            return Err(format!(
                "the session is limited to {} tokens",
                self.max_tokens
            ));
        }
        self.pushed += 1;
        if tok == self.cfg.end {
            let s: Vec<u32> = std::mem::take(&mut self.cur)
                .into_iter()
                .filter(|&w| !self.cfg.skip[w as usize])
                .collect();
            if !s.is_empty() {
                self.remembered.extend(&s);
                self.sets.push(s.iter().copied().collect());
                self.spans.push(s);
            }
        } else {
            self.cur.push(tok);
        }
        Ok(())
    }
}
