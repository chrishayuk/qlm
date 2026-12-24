//! The value read: computed values mixed into a backend's next-token distribution over an open
//! vocabulary, as an exact mixture of two sequence models.

use crate::cycle::selection::{Empty, Opens, ReadProposal, Scale, Selection, SelectionError};
use crate::mix::Floor;
use crate::spell::SpellVocab;
use std::collections::HashMap;
use std::sync::Arc;

/// What a read offers at a word start: its weight λ (from a gate) and the said values'
/// distribution (text, probability; see [`super::Expression::distribution`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ValueRead {
    pub lam: f64,
    pub values: Vec<(String, f64)>,
}

/// A categorical read of answer words at a word start (e.g. an answer table read on a
/// comparison's status): its weight and its distribution over words.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnswerRead {
    pub lam: f64,
    pub answers: Vec<(String, f64)>,
}

/// The session's fixed configuration (data and parameters).
#[derive(Clone, Debug)]
pub struct ValueReadConfig {
    /// The open vocabulary (SPELL, EOW and character ids after the base's).
    pub vocab: SpellVocab,
    /// Base vocabulary words and their ids (a value or answer word in it is said as that id);
    /// shared, as sessions over one vocabulary use the same index.
    pub base_words: Arc<HashMap<String, u32>>,
    /// The end token (the post-answer mixture moves mass to it).
    pub end: u32,
    /// The sign word of a negative value (said as two words: the sign, then the magnitude).
    pub sign: String,
    /// A read applies only if its weight is at least this.
    pub min_lam: f64,
    /// After a read's answer word, P = (1 − μ) P + μ·[END] (0: off).
    pub post_mu: f64,
}

/// Frozen parameters only. Projection borrows the graph observation.
/// Settlement consumes one observation and returns the changes to write.
#[derive(Clone, Debug)]
pub(crate) struct ValueKernel {
    cfg: ValueReadConfig,
    sign_id: Option<u32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ValueReadState {
    /// Inside a spelled word: its characters so far.
    pub spell: Option<String>,
    /// Inside a spelled word: the read's posterior weight and its spelled values.
    pub num: Option<(f64, Vec<(String, f64)>)>,
    /// The last word was a read's answer.
    pub answered: bool,
    /// After the read's sign word: the read of the magnitude.
    pub cont: Option<ValueRead>,
}

// A read inside a word always opens. After an answer the END weight must be positive.
const AFTER_ANSWER: Selection = Opens::Above(0.).selection(Empty::Scale);
const IN_WORD: Selection = Opens::Always.selection(Empty::Scale);

/// The mass per outcome, summed per outcome in the order given, the outcomes in increasing order.
fn merged(mass: impl IntoIterator<Item = (usize, f64)>) -> Vec<(usize, f64)> {
    let mut m = crate::cycle::selection::OutcomeMass::new();
    for (i, x) in mass {
        m.add(i, x);
    }
    let mut terms = m.into_terms();
    terms.sort_unstable_by_key(|&(id, _)| id);
    terms
}

fn proposal(
    gate: f64,
    mass: impl IntoIterator<Item = (usize, f64)>,
    scale: Scale,
) -> Result<ReadProposal, String> {
    ReadProposal::new(gate, merged(mass), scale).map_err(|e: SelectionError| e.to_string())
}

impl ValueKernel {
    pub fn new(cfg: ValueReadConfig) -> Result<Self, String> {
        if !(0.0..=1.0).contains(&cfg.post_mu) || cfg.min_lam.is_nan() || cfg.min_lam < 0.0 {
            return Err("post_mu in [0, 1] and min_lam >= 0".into());
        }
        if let Some((w, &i)) = cfg
            .base_words
            .iter()
            .find(|(_, &i)| i as usize >= cfg.vocab.base)
        {
            return Err(format!(
                "base word {w:?} has id {i} outside the base vocabulary"
            ));
        }
        if cfg.end as usize >= cfg.vocab.base {
            return Err("the end token is outside the base vocabulary".into());
        }
        let sign_id = cfg.base_words.get(&cfg.sign).copied();
        Ok(Self { cfg, sign_id })
    }

    /// The Boolean read's proposal where it applies: its gate and the mass of its answers in the base vocabulary
    /// (None: no answers, or the selection does not apply it).
    fn answer_proposal(&self, a: &AnswerRead) -> Result<Option<ReadProposal>, String> {
        if a.answers.is_empty() {
            return Ok(None);
        }
        let mass = (a.answers.iter())
            .filter_map(|(w, p)| self.cfg.base_words.get(w).map(|&i| (i as usize, *p)));
        let p = proposal(a.lam, mass, Scale::Gate)?;
        Ok(self.selection().applies(&p).then_some(p))
    }

    /// The value read `r`'s proposal where it applies: its gate and its values' mass at the ids they begin with
    /// (None: no values, or the selection does not apply it). The one decision of whether the value read applies.
    fn value_proposal(&self, r: &ValueRead) -> Result<Option<(ValueRead, ReadProposal)>, String> {
        if r.values.is_empty() {
            return Ok(None);
        }
        let mass = (r.values.iter()).map(|(s, p)| (self.said_first_id(s).0 as usize, *p));
        let p = proposal(r.lam, mass, Scale::Gate)?;
        if !self.selection().applies(&p) {
            return Ok(None);
        }
        // Validate the entire future spelling before offering SPELL or
        // the sign. No prefix may be accepted for an impossible value.
        for (value, _) in &r.values {
            let magnitude = value.strip_prefix('-').unwrap_or(value);
            if !self.cfg.base_words.contains_key(magnitude) {
                for c in magnitude.chars() {
                    self.char_id(c)?;
                }
            }
        }
        Ok(Some((r.clone(), p)))
    }

    /// The spelled values of the read in force for `given` (its values that are neither negative nor base
    /// words), normalised, with their mass: what a spelled word's posterior runs over.
    pub fn spelled_values(
        &self,
        given: &ValueRead,
    ) -> Result<(ValueRead, Vec<(String, f64)>, f64), String> {
        let r = self.read(given)?;
        let spelled: Vec<(String, f64)> = (r.values.iter())
            .filter(|(s, _)| !s.starts_with('-') && !self.cfg.base_words.contains_key(s))
            .cloned()
            .collect();
        let m: f64 = spelled.iter().map(|x| x.1).sum();
        let q = match m > 0.0 {
            true => spelled.into_iter().map(|(s, p)| (s, p / m)).collect(),
            false => Vec::new(),
        };
        Ok((r, q, m))
    }
    /// The magnitudes of the negative values of the read in force for `given`, normalised, with their mass:
    /// what the read offers after its sign word.
    pub fn magnitudes(
        &self,
        given: &ValueRead,
    ) -> Result<(ValueRead, Vec<(String, f64)>, f64), String> {
        let r = self.read(given)?;
        let neg: Vec<(String, f64)> = (r.values.iter())
            .filter_map(|(s, p)| s.strip_prefix('-').map(|m| (m.to_string(), *p)))
            .collect();
        let m: f64 = neg.iter().map(|x| x.1).sum();
        let q = match m > 0.0 {
            true => neg.into_iter().map(|(s, p)| (s, p / m)).collect(),
            false => Vec::new(),
        };
        Ok((r, q, m))
    }

    pub fn config(&self) -> &ValueReadConfig {
        &self.cfg
    }
    /// The read in force, its values kept only where the selection applies it ([`Self::value_proposal`]).
    fn read(&self, given: &ValueRead) -> Result<ValueRead, String> {
        let r = given.clone();
        Ok(match self.value_proposal(&r)? {
            Some((r, _)) => r,
            None => ValueRead {
                lam: r.lam,
                values: Vec::new(),
            },
        })
    }

    /// The value and Boolean reads' selection: open where the gate is at least `min_lam`, no floor; an open
    /// Boolean read none of whose answers is in the base vocabulary still scales the row.
    pub(crate) fn selection(&self) -> Selection {
        Selection {
            opens: Opens::AtLeast(self.cfg.min_lam),
            floor: Floor::None,
            empty: Empty::Scale,
        }
    }

    fn check(&self, lp: &[f64]) -> Result<(), String> {
        if lp.len() != self.cfg.vocab.len() {
            return Err(format!(
                "{} log-probabilities for an extended vocabulary of {}",
                lp.len(),
                self.cfg.vocab.len()
            ));
        }
        Ok(())
    }

    /// The id a said value `s` begins with at a word start, and whether it is a base word: the sign word for a
    /// negative value, the value's own word when the base vocabulary has it, else SPELL (it is spelled out).
    pub fn said_first_id(&self, s: &str) -> (u32, bool) {
        let w = if s.starts_with('-') {
            &self.cfg.sign
        } else {
            s
        };
        match self.cfg.base_words.get(w) {
            Some(&i) => (i, true),
            None => (self.cfg.vocab.spell_id(), false),
        }
    }

    fn char_id(&self, c: char) -> Result<usize, String> {
        let v = &self.cfg.vocab;
        Ok(v.first_char_id() as usize + v.symbol(c).map_err(|e| e.to_string())?)
    }

    pub(crate) fn next_recorded(
        &self,
        state: &ValueReadState,
        lp: &[f64],
        answer: Option<&AnswerRead>,
        read: &ValueRead,
        mut record: impl FnMut(crate::quantity::ReadStage, &Selection, &ReadProposal),
    ) -> Result<Vec<f64>, String> {
        self.check(lp)?;
        let e = |e: crate::cycle::SelectionError| e.to_string();
        let Some(pre) = &state.spell else {
            let offered = self.value_proposal(state.cont.as_ref().unwrap_or(read))?;
            let sel = self.selection();
            let mut lp = lp.to_vec();
            if state.answered {
                let end = [(self.cfg.end as usize, 1.0)];
                let p = proposal(self.cfg.post_mu, end, Scale::Gate)?;
                record(super::ReadStage::AfterAnswer, &AFTER_ANSWER, &p);
                lp = AFTER_ANSWER.apply(&lp, Some(&p)).map_err(e)?;
            }
            if let Some(p) = answer
                .map(|a| self.answer_proposal(a))
                .transpose()?
                .flatten()
            {
                record(super::ReadStage::Boolean, &sel, &p);
                lp = sel.apply(&lp, Some(&p)).map_err(e)?;
            }
            let Some((_, p)) = offered else {
                return Ok(lp);
            };
            record(super::ReadStage::Value, &sel, &p);
            return sel.apply(&lp, Some(&p)).map_err(e);
        };
        let Some((w, vals)) = &state.num else {
            return Ok(lp.to_vec());
        };
        let mut mass = Vec::new();
        let mut tot = 0.0;
        for (s, p) in vals {
            if let Some(rest) = s.strip_prefix(pre.as_str()) {
                tot += p;
                let i = match rest.chars().next() {
                    None => self.cfg.vocab.eow_id() as usize,
                    Some(c) => self.char_id(c)?,
                };
                mass.push((i, *p));
            }
        }
        if tot <= 0.0 {
            return Ok(lp.to_vec());
        }
        let p = proposal(*w, mass, Scale::ShareOfGated(tot))?;
        record(super::ReadStage::InWord, &IN_WORD, &p);
        IN_WORD.apply(lp, Some(&p)).map_err(e)
    }

    /// Compute one transition. Only the current graph offer can supply
    /// support. No prior read or remembered set of ids is required.
    pub(crate) fn advance(
        &self,
        mut state: ValueReadState,
        tok: u32,
        lp: &[f64],
        answer: Option<&AnswerRead>,
        given: &ValueRead,
    ) -> Result<ValueReadState, String> {
        let read = state.cont.as_ref().unwrap_or(given);
        self.check(lp)?;
        let v = &self.cfg.vocab;
        if tok as usize >= v.len() {
            return Err(format!("token {tok} outside the extended vocabulary"));
        }
        let p_tok = lp[tok as usize].exp();
        if state.spell.is_none() && tok == v.spell_id() {
            let (r, q, m) = self.spelled_values(read)?;
            if let Some(w) = self.selection().posterior(r.lam, m, p_tok) {
                state.num = Some((w, q));
            }
            state.spell = Some(String::new());
            return Ok(state);
        }
        if let Some(pre) = state.spell.clone() {
            let ch = v.char_symbol(tok).map(|k| v.symbols[k]);
            if tok != v.eow_id() && ch.is_none() {
                return Err(format!("token {tok} inside a spelled word"));
            }
            if let Some((w, vals)) = state.num.take() {
                let tot: f64 = (vals.iter())
                    .filter(|(s, _)| s.starts_with(pre.as_str()))
                    .map(|x| x.1)
                    .sum();
                let hit: f64 = match ch {
                    None => vals.iter().filter(|(s, _)| *s == pre).map(|x| x.1).sum(),
                    Some(c) => {
                        let next = format!("{pre}{c}");
                        (vals.iter())
                            .filter(|(s, _)| s.starts_with(next.as_str()))
                            .map(|x| x.1)
                            .sum()
                    }
                };
                let pn = if tot != 0.0 { hit / tot } else { 0.0 };
                if let Some(w) = IN_WORD.posterior(w, pn, p_tok) {
                    state.num = Some((w, vals));
                }
            }
            match ch {
                None => {
                    state.answered = self
                        .read(read)?
                        .values
                        .iter()
                        .any(|(s, _)| *s == pre && !self.said_first_id(s).1);
                    state.cont = None;
                    state.spell = None;
                    state.num = None;
                }
                Some(c) => state.spell.as_mut().expect("spelling").push(c),
            }
            return Ok(state);
        }
        let boolean = answer
            .map(|a| self.answer_proposal(a))
            .transpose()?
            .flatten();
        let values = self.read(read)?;
        let supported = boolean
            .is_some_and(|p| p.weights().iter().any(|&(i, _)| i == tok as usize))
            || values
                .values
                .iter()
                .any(|(s, _)| self.said_first_id(s) == (tok, true));
        let mut cont = None;
        if Some(tok) == self.sign_id && supported {
            let (r, q, m) = self.magnitudes(read)?;
            if let Some(lam) = self.selection().posterior(r.lam, m, p_tok) {
                cont = Some(ValueRead { lam, values: q });
            }
        }
        state.cont = cont;
        state.answered = supported && Some(tok) != self.sign_id;
        Ok(state)
    }
}
