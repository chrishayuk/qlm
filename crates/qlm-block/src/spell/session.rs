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

use super::{kernel, CharNgram, SpellVocab};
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
        kernel::check(&vocab, &ngram, &params)?;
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

    /// The copy memory's weight per remembered spelling (in first-seen order).
    fn copy_weights(&self) -> Vec<f64> {
        self.memory
            .iter()
            .map(|(_, occ)| {
                occ.iter().fold(0.0, |x, o| {
                    let key = o.key.iter().map(|&a| a as f64);
                    let query = self.query.iter().map(|&a| a as f64);
                    x + kernel::occurrence_weight(&self.params, self.pos - o.pos, key, query)
                })
            })
            .collect()
    }

    /// The next-token log-probabilities over the extended vocabulary. Word mode needs the base
    /// model's log-probabilities (V of them); spelling mode ignores them.
    pub fn next_log_probs(&mut self, base_lp: Option<&[f64]>) -> Result<Vec<f64>, String> {
        let Some(cur) = &self.cur else {
            let lp = base_lp.ok_or("word mode needs the base log-probabilities")?;
            let out = kernel::word_mode(&self.vocab, lp)?;
            self.last = Some(lp.to_vec());
            return Ok(out);
        };
        let words: Vec<&[u16]> = self.memory.iter().map(|(w, _)| w.as_slice()).collect();
        kernel::spelling_mode(
            &self.vocab,
            &self.ngram,
            &self.params,
            cur,
            self.log_n,
            &words,
            &self.weights,
        )
    }

    /// Push an extended id. Returns the token the base model must be pushed next (a base id in
    /// word mode, the unknown token at EOW), or None (SPELL and characters). At SPELL the query
    /// is the base distribution at this position: the one last given to
    /// [`SpellSession::next_log_probs`] here, else `base_lp`.
    /// With open symbols a reserved id is read as its fallback symbol (this session keeps symbols only).
    pub fn push(&mut self, tok: u32, base_lp: Option<&[f64]>) -> Result<Option<u32>, String> {
        let v = self.vocab.clone();
        let tok = v.predicted(tok);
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
            let ng = kernel::ngram_at(&v, &self.ngram, &prefix);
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
            self.query = kernel::key_of(&lp);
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
