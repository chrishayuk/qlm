//! The spelling session: word mode and spelling mode over the extended vocabulary.
//!
//! - **Word mode:** the base distribution over its V ids, with the unknown token's mass moved
//!   to SPELL (the unknown token itself gets -inf); other extended ids get -inf.
//! - **Spelling mode** (after SPELL): a distribution over the character ids and EOW only, the
//!   exact conditional P(s | prefix) = P(prefix s ...) / P(prefix ...) of a word-level mixture
//!   P(w) = λ Copy(w) + (1 - λ) Ngram(w):
//!   - Copy is a memory of the document's spelled words, each occurrence keyed by the square
//!     root of the base distribution where it was read (f32). The query is the same at the
//!     current SPELL. A spelling's weight is Σ over its occurrences of 2^(-age / half) ·
//!     exp(β · key·query) (a Bhattacharyya coefficient; age in base tokens). λ is 0 while the
//!     memory is empty.
//!   - Ngram is the character n-gram ([`CharNgram`]), EOW impossible at the empty prefix.
//!   - At `max_len` symbols only EOW is possible.
//! - The base model sees one unknown token per spelled word, pushed at its EOW; the session
//!   returns what to push to the base.
//!
//! Reference: `q-lm-arch/v6/openvocab.py` (`_OS`).

use super::{CharNgram, SpellVocab};
use crate::mix::log_add_exp;
use crate::readout::{logsumexp, pairwise_sum};
use crate::select::Decay;
use std::sync::Arc;

/// The spelling read's parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpellParams {
    /// Weight of the copy memory in the word-level mixture, in [0, 1].
    pub lam: f64,
    /// Half-life of a stored occurrence, in base tokens (> 0).
    pub half: f64,
    /// Strength of the context match (0: copy by recency only).
    pub beta: f64,
    /// Longest word generated (symbols); at this length only EOW.
    pub max_len: usize,
}

struct Occurrence {
    pos: u64,
    key: Vec<f32>,
}

/// One document's open-vocabulary state.
pub struct SpellSession {
    vocab: SpellVocab,
    ngram: Arc<CharNgram>,
    params: SpellParams,
    memory: Vec<(Vec<u16>, Vec<Occurrence>)>,
    last: Option<Vec<f64>>,
    query: Vec<f32>,
    pos: u64,
    cur: Option<Vec<u16>>,
    log_n: f64,
    /// The copy weights of the current spelled word (query and positions are fixed within it).
    weights: Vec<f64>,
}

impl SpellSession {
    pub fn new(vocab: SpellVocab, ngram: CharNgram, params: SpellParams) -> Result<Self, String> {
        Self::shared(vocab, Arc::new(ngram), params)
    }

    /// As [`SpellSession::new`], reading an n-gram shared with other sessions.
    pub fn shared(
        vocab: SpellVocab,
        ngram: Arc<CharNgram>,
        params: SpellParams,
    ) -> Result<Self, String> {
        if ngram.n_sym() != vocab.n_sym() {
            return Err(format!(
                "the n-gram has {} symbols, the alphabet {}",
                ngram.n_sym(),
                vocab.n_sym()
            ));
        }
        if !(0.0..=1.0).contains(&params.lam) {
            return Err(format!("lam {} outside [0, 1]", params.lam));
        }
        if params.half.is_nan() || params.half <= 0.0 || !params.beta.is_finite() {
            return Err("half must be > 0 and beta finite".into());
        }
        Ok(SpellSession {
            vocab,
            ngram,
            params,
            memory: Vec::new(),
            last: None,
            query: Vec::new(),
            pos: 0,
            cur: None,
            log_n: 0.0,
            weights: Vec::new(),
        })
    }

    pub fn vocab(&self) -> &SpellVocab {
        &self.vocab
    }
    pub fn ngram(&self) -> &CharNgram {
        &self.ngram
    }
    pub fn params(&self) -> SpellParams {
        self.params
    }
    /// True inside a spelled word (after SPELL, before EOW).
    pub fn spelling(&self) -> bool {
        self.cur.is_some()
    }
    /// Base tokens pushed so far.
    pub fn base_position(&self) -> u64 {
        self.pos
    }
    /// The spellings remembered, with their occurrence counts, in first-seen order.
    pub fn remembered(&self) -> Vec<(String, usize)> {
        self.memory
            .iter()
            .map(|(w, o)| {
                (
                    w.iter().map(|&k| self.vocab.symbols[k as usize]).collect(),
                    o.len(),
                )
            })
            .collect()
    }

    /// The n-gram conditional at a prefix, EOW impossible (and renormalised) when it is empty.
    fn ngram_at(&self, prefix: &[u16]) -> Vec<f64> {
        let mut ng = self.ngram.cond(prefix);
        if prefix.is_empty() {
            ng[self.vocab.eow_sym()] = 0.0;
            let z = pairwise_sum(&ng);
            for x in &mut ng {
                *x /= z;
            }
        }
        ng
    }

    /// The copy memory's weight per remembered spelling (in first-seen order).
    fn copy_weights(&self) -> Vec<f64> {
        let p = &self.params;
        let decay = Decay::HalfLife(p.half);
        self.memory
            .iter()
            .map(|(_, occ)| {
                occ.iter().fold(0.0, |x, o| {
                    let mut a = decay.weight(self.pos - o.pos);
                    if p.beta != 0.0 {
                        // the reference's f32 dot product, accumulated in f64 and rounded to f32
                        let bc: f64 = o
                            .key
                            .iter()
                            .zip(&self.query)
                            .map(|(&a, &b)| a as f64 * b as f64)
                            .sum();
                        a *= (p.beta * (bc as f32) as f64).exp();
                    }
                    x + a
                })
            })
            .collect()
    }

    /// The next-token log-probabilities over the extended vocabulary. Word mode needs the base
    /// model's log-probabilities (V of them); spelling mode ignores them.
    pub fn next_log_probs(&mut self, base_lp: Option<&[f64]>) -> Result<Vec<f64>, String> {
        let v = &self.vocab;
        let mut out = vec![f64::NEG_INFINITY; v.len()];
        let Some(cur) = &self.cur else {
            let lp = base_lp.ok_or("word mode needs the base log-probabilities")?;
            if lp.len() != v.base {
                return Err(format!(
                    "{} base log-probabilities for {} ids",
                    lp.len(),
                    v.base
                ));
            }
            out[..v.base].copy_from_slice(lp);
            out[v.spell_id() as usize] = lp[v.unk as usize];
            out[v.unk as usize] = f64::NEG_INFINITY;
            self.last = Some(lp.to_vec());
            return Ok(out);
        };
        let nsym = v.n_sym();
        let eow = v.eow_sym();
        let mut sl = vec![f64::NEG_INFINITY; nsym];
        if cur.len() >= self.params.max_len {
            sl[eow] = 0.0;
        } else {
            let ng = self.ngram_at(cur);
            let cw = &self.weights;
            let tot = cw.iter().fold(0.0, |a, &x| a + x);
            let mut num = vec![0.0; nsym];
            for ((w, _), &x) in self.memory.iter().zip(cw) {
                if w.starts_with(cur) {
                    let s = if w.len() == cur.len() {
                        eow
                    } else {
                        w[cur.len()] as usize
                    };
                    num[s] += x;
                }
            }
            let lam = if tot > 0.0 { self.params.lam } else { 0.0 };
            let mut joint: Vec<f64> = (0..nsym)
                .map(|s| {
                    let pc = if tot > 0.0 { num[s] / tot } else { num[s] };
                    let a = if lam > 0.0 {
                        (lam * pc).ln()
                    } else {
                        f64::NEG_INFINITY
                    };
                    let b = if lam < 1.0 {
                        (-lam).ln_1p() + self.log_n + ng[s].ln()
                    } else {
                        f64::NEG_INFINITY
                    };
                    log_add_exp(a, b)
                })
                .collect();
            if cur.is_empty() {
                joint[eow] = f64::NEG_INFINITY;
            }
            let lz = logsumexp(&joint);
            if !lz.is_finite() {
                // lam 1 and no remembered spelling continues the prefix (the reference gives NaN)
                return Err("the spelling mixture has no mass at this prefix".into());
            }
            sl = joint.iter().map(|x| x - lz).collect();
        }
        let c0 = v.first_char_id() as usize;
        out[c0..c0 + eow].copy_from_slice(&sl[..eow]);
        out[v.eow_id() as usize] = sl[eow];
        Ok(out)
    }

    /// Push an extended id. Returns the token the base model must be pushed next (a base id in
    /// word mode, the unknown token at EOW), or None (SPELL and characters). At SPELL the query
    /// is the base distribution at this position: the one last given to
    /// [`SpellSession::next_log_probs`] here, else `base_lp`.
    pub fn push(&mut self, tok: u32, base_lp: Option<&[f64]>) -> Result<Option<u32>, String> {
        let v = self.vocab.clone();
        if let Some(cur) = &mut self.cur {
            if tok == v.eow_id() && !cur.is_empty() {
                let w = std::mem::take(cur);
                let occ = Occurrence {
                    pos: self.pos,
                    key: std::mem::take(&mut self.query),
                };
                match self.memory.iter_mut().find(|(s, _)| *s == w) {
                    Some((_, o)) => o.push(occ),
                    None => self.memory.push((w, vec![occ])),
                }
                self.cur = None;
                self.pos += 1;
                self.last = None;
                return Ok(Some(v.unk));
            }
            let Some(k) = v.char_symbol(tok) else {
                return Err(format!(
                    "token {tok} is not a character or EOW inside a spelled word"
                ));
            };
            let prefix = cur.clone();
            let ng = self.ngram_at(&prefix);
            self.log_n += ng[k].ln();
            self.cur.as_mut().expect("spelling").push(k as u16);
            return Ok(None);
        }
        if tok == v.spell_id() {
            let lp = match (&self.last, base_lp) {
                (Some(l), _) => l.clone(),
                (None, Some(l)) if l.len() == v.base => l.to_vec(),
                _ => return Err("SPELL needs the base log-probabilities here".into()),
            };
            self.query = lp.iter().map(|&l| l.exp().sqrt() as f32).collect();
            self.cur = Some(Vec::new());
            self.log_n = 0.0;
            self.weights = self.copy_weights();
            return Ok(None);
        }
        if tok as usize >= v.base {
            return Err(format!("token {tok} outside a spelled word"));
        }
        self.pos += 1;
        self.last = None;
        Ok(Some(tok))
    }
}
