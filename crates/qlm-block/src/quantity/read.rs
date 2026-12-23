//! The value read: computed values mixed into a backend's next-token distribution over an open
//! vocabulary, as an exact mixture of two sequence models.

use crate::cycle::selection::{Empty, Opens, ReadProposal, Scale, Selection, SelectionError};
use crate::mix::Floor;
use crate::spell::SpellVocab;
use std::collections::{HashMap, HashSet};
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

/// A document's value read. Per position: [`ValueReadSession::next_log_probs`] with the
/// backend's log-probabilities over the extended vocabulary, then
/// [`ValueReadSession::push`] with the same.
#[derive(Clone, Debug)]
pub struct ValueReadSession {
    cfg: ValueReadConfig,
    sign_id: Option<u32>,
    /// Inside a spelled word: its characters so far.
    spell: Option<String>,
    /// Inside a spelled word: the read's posterior weight and its spelled values.
    num: Option<(f64, Vec<(String, f64)>)>,
    /// Ids and spelled values the reads offered at the current word start.
    support_ids: HashSet<u32>,
    support_values: HashSet<String>,
    answered: bool,
    /// After the read's sign word: the read of the magnitude (posterior weight, magnitudes).
    cont: Option<ValueRead>,
}

/// A [`ValueReadSession`]'s state between two ids, as plain data: what a caller that keeps the state elsewhere
/// (the composed numeric step keeps it on the working graph) gives to and takes from the arithmetic.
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

/// After a read's answer: the END word's weight opens where it is above zero.
/// Parity policy (declared in code, not model data): kept bit for bit for parity with the delivered models.
/// Migration and deletion condition: [`crate::cycle::selection`]'s "Policies kept for parity".
const AFTER_ANSWER: Selection = Selection {
    opens: Opens::Above(0.0),
    floor: Floor::None,
    empty: Empty::Scale,
};

/// Inside a spelled value: always open (a prefix no value continues proposes nothing).
/// Parity policy (declared in code, not model data): kept bit for bit for parity with the delivered models.
/// Migration and deletion condition: [`crate::cycle::selection`]'s "Policies kept for parity".
const IN_WORD: Selection = Selection {
    opens: Opens::Always,
    floor: Floor::None,
    empty: Empty::Scale,
};

/// The mass per outcome, summed per outcome in the order given, the outcomes in increasing order.
fn merged(mass: impl IntoIterator<Item = (usize, f64)>) -> Vec<(usize, f64)> {
    let mut m = std::collections::BTreeMap::new();
    for (i, x) in mass {
        *m.entry(i).or_insert(0.0) += x;
    }
    m.into_iter().collect()
}

fn proposal(
    gate: f64,
    mass: impl IntoIterator<Item = (usize, f64)>,
    scale: Scale,
) -> Result<ReadProposal, String> {
    ReadProposal::new(gate, merged(mass), scale).map_err(|e: SelectionError| e.to_string())
}

impl ValueReadSession {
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
        Ok(ValueReadSession {
            cfg,
            sign_id,
            spell: None,
            num: None,
            support_ids: HashSet::new(),
            support_values: HashSet::new(),
            answered: false,
            cont: None,
        })
    }

    /// The state between two ids (the offered support is not part of it: [`ValueReadSession::set_support`]).
    pub fn state(&self) -> ValueReadState {
        ValueReadState {
            spell: self.spell.clone(),
            num: self.num.clone(),
            answered: self.answered,
            cont: self.cont.clone(),
        }
    }
    /// Resumes from `state` (the offered support is emptied).
    pub fn set_state(&mut self, state: ValueReadState) {
        self.spell = state.spell;
        self.num = state.num;
        self.answered = state.answered;
        self.cont = state.cont;
        self.support_ids.clear();
        self.support_values.clear();
    }
    /// What the reads offer at a word start: the ids and the spelled values a pushed word is compared with.
    /// [`ValueReadSession::next_log_probs`] sets the same.
    pub fn set_support(
        &mut self,
        answer: Option<&AnswerRead>,
        read: &ValueRead,
    ) -> Result<(), String> {
        self.support_ids.clear();
        self.support_values.clear();
        if let Some(p) = answer
            .map(|a| self.answer_proposal(a))
            .transpose()?
            .flatten()
        {
            self.support_ids
                .extend(p.weights().iter().map(|w| w.0 as u32));
        }
        if let Some((r, _)) = self.value_proposal(self.in_force(read))? {
            self.offer_support(&r);
        }
        Ok(())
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
    fn value_proposal(&self, r: ValueRead) -> Result<Option<(ValueRead, ReadProposal)>, String> {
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
        Ok(Some((r, p)))
    }

    /// What the value read `r` offers: the ids its values begin with (a base word, or the sign word) and the values
    /// that are spelled out.
    fn offer_support(&mut self, r: &ValueRead) {
        for (s, _) in &r.values {
            match self.said_first_id(s) {
                (i, true) => {
                    self.support_ids.insert(i);
                }
                (_, false) => {
                    self.support_values.insert(s.clone());
                }
            }
        }
    }

    /// Restore the spelled prefix from the graph after selecting the word-start
    /// read once. Its offered words still determine a hit at EOW even when
    /// the posterior no longer contributes to the next character.
    pub(crate) fn resume_spelling(
        &mut self,
        given: &ValueRead,
        posterior: Option<f64>,
        prefix: impl FnOnce() -> String,
    ) -> Result<(), String> {
        let (read, values, _) = self.spelled_values(given)?;
        self.set_state(ValueReadState {
            spell: Some(prefix()),
            num: posterior.map(|w| (w, values)),
            ..Default::default()
        });
        self.offer_support(&read);
        Ok(())
    }

    /// Takes the offered support of `other` (a session resumed at the word's start).
    pub fn take_support(&mut self, other: &ValueReadSession) {
        self.support_ids = other.support_ids.clone();
        self.support_values = other.support_values.clone();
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
    /// Inside a spelled word.
    pub fn spelling(&self) -> bool {
        self.spell.is_some()
    }
    /// The read the session will use at the next word start is its own continuation (after
    /// the read's sign word), so the caller's read is not needed.
    pub fn continuing(&self) -> bool {
        self.cont.is_some()
    }
    /// Inside a spelled word, the read's component is still in the mixture (its posterior
    /// weight is updated by the next push, which reads the backend's distribution).
    pub fn spelled_read(&self) -> bool {
        self.num.is_some()
    }
    /// The last word was a read's answer.
    pub fn answered(&self) -> bool {
        self.answered
    }

    /// The read in force: the sign continuation if there is one, else the caller's read.
    fn in_force(&self, given: &ValueRead) -> ValueRead {
        self.cont.clone().unwrap_or_else(|| given.clone())
    }

    /// The read in force, its values kept only where the selection applies it ([`Self::value_proposal`]).
    fn read(&self, given: &ValueRead) -> Result<ValueRead, String> {
        let r = self.in_force(given);
        let lam = r.lam;
        Ok(match self.value_proposal(r)? {
            Some((r, _)) => r,
            None => ValueRead {
                lam,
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

    /// The next-token log-probabilities: `lp` (the backend's) mixed with the reads.
    pub fn next_log_probs(
        &mut self,
        lp: &[f64],
        answer: Option<&AnswerRead>,
        read: &ValueRead,
    ) -> Result<Vec<f64>, String> {
        self.next_recorded(lp, answer, read, |_, _, _| {})
    }

    pub(crate) fn next_recorded(
        &mut self,
        lp: &[f64],
        answer: Option<&AnswerRead>,
        read: &ValueRead,
        mut record: impl FnMut(crate::quantity::ReadStage, &Selection, &ReadProposal),
    ) -> Result<Vec<f64>, String> {
        self.check(lp)?;
        let e = |e: crate::cycle::SelectionError| e.to_string();
        let Some(pre) = &self.spell else {
            let offered = self.value_proposal(self.in_force(read))?;
            self.support_ids.clear();
            self.support_values.clear();
            let sel = self.selection();
            let mut lp = lp.to_vec();
            if self.answered {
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
                self.support_ids
                    .extend(p.weights().iter().map(|w| w.0 as u32));
                record(super::ReadStage::Boolean, &sel, &p);
                lp = sel.apply(&lp, Some(&p)).map_err(e)?;
            }
            let Some((r, p)) = offered else {
                return Ok(lp);
            };
            self.offer_support(&r);
            record(super::ReadStage::Value, &sel, &p);
            return sel.apply(&lp, Some(&p)).map_err(e);
        };
        let Some((w, vals)) = &self.num else {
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

    /// Advance by `tok`; `lp` is the backend's log-probabilities at this position (as given to
    /// [`ValueReadSession::next_log_probs`]) and `read` the read offered here.
    pub fn push(&mut self, tok: u32, lp: &[f64], read: &ValueRead) -> Result<(), String> {
        self.check(lp)?;
        let v = &self.cfg.vocab;
        if tok as usize >= v.len() {
            return Err(format!("token {tok} outside the extended vocabulary"));
        }
        let p_tok = lp[tok as usize].exp();
        if self.spell.is_none() && tok == v.spell_id() {
            let (r, q, m) = self.spelled_values(read)?;
            self.cont = None;
            if let Some(w) = self.selection().posterior(r.lam, m, p_tok) {
                self.num = Some((w, q));
            }
            self.spell = Some(String::new());
            return Ok(());
        }
        if let Some(pre) = self.spell.clone() {
            let ch = v.char_symbol(tok).map(|k| v.symbols[k]);
            if tok != v.eow_id() && ch.is_none() {
                return Err(format!("token {tok} inside a spelled word"));
            }
            if let Some((w, vals)) = self.num.take() {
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
                    self.num = Some((w, vals));
                }
            }
            match ch {
                None => {
                    self.answered = self.support_values.contains(&pre);
                    self.spell = None;
                    self.num = None;
                }
                Some(c) => self.spell.as_mut().expect("spelling").push(c),
            }
            return Ok(());
        }
        let mut cont = None;
        if Some(tok) == self.sign_id && self.support_ids.contains(&tok) {
            let (r, q, m) = self.magnitudes(read)?;
            if let Some(lam) = self.selection().posterior(r.lam, m, p_tok) {
                cont = Some(ValueRead { lam, values: q });
            }
        }
        self.cont = cont;
        self.answered = self.support_ids.contains(&tok) && Some(tok) != self.sign_id;
        Ok(())
    }
}

#[cfg(test)]
#[path = "read_resume_tests.rs"]
mod resume_tests;
