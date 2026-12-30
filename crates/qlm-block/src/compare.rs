//! **Comparison.** Boolean primitives over values and over contextual state.
//!
//! - [`equal`] and [`member`]: equality and membership of items (numbers through the supplied `EQ` program,
//!   exact and across integer/rational; tokens by identity).
//! - [`Comparison::status`]: a question's words compared with the slot values of the entity it
//!   mentions. Among the entity's values held in a slot of a question word's class (the class
//!   on the slot edge, read from the graph), the most recent decides: `Match` if it is that
//!   word, else `Mismatch`; `Unknown` if no question word has a value of its class; `None` if
//!   the question mentions no entity with state. The class itself is the slots stage's class
//!   of a word: a supplied table, not a learned relation.
//! - [`AnswerTable`]: P(answer word | status), counts as data with additive smoothing.
//!
//! The comparison is SUPPLIED (which words are content, and the slot classes); which words answer
//! and when to read are learned (the answer table, a [`crate::counted_gate::CountedGate`]).
//!
//! Reference: `q-lm-arch/v6/boolread.py` (`status`, which compared kinds by embedding cosine; this engine compares
//! the stored class instead) and `v6/numread.py` (the answer read).

use crate::quantity::supplied::apply_op;
use crate::slots::SlotView;
use qlm_alu::{Alu, AluOp, Value};
use std::collections::HashMap;

/// An item compared: a number or a token.
#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    Number(Value),
    Token(u32),
}

/// Are `a` and `b` equal? Numbers compare exactly through the ALU (`EQ`); tokens by identity.
/// A number and a token are a type mismatch, an error (never `false`), as in the ALU.
pub fn equal(alu: &Alu, a: &Item, b: &Item) -> Result<bool, String> {
    match (a, b) {
        (Item::Number(x), Item::Number(y)) => match apply_op(AluOp::Eq, x, y, alu)? {
            Value::Bool(t) => Ok(t),
            v => Err(format!("EQ gave {v}")),
        },
        (Item::Token(x), Item::Token(y)) => Ok(x == y),
        _ => Err("a number and a token are not comparable".into()),
    }
}

/// Is `x` equal to some item of `set` of its own kind? Items of the other kind are not members.
pub fn member(alu: &Alu, x: &Item, set: &[Item]) -> Result<bool, String> {
    for y in set {
        if std::mem::discriminant(x) == std::mem::discriminant(y) && equal(alu, x, y)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A question's comparison against state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuestionStatus {
    Match,
    Mismatch,
    Unknown,
}

impl QuestionStatus {
    pub fn name(self) -> &'static str {
        match self {
            QuestionStatus::Match => "match",
            QuestionStatus::Mismatch => "mismatch",
            QuestionStatus::Unknown => "unknown",
        }
    }
    pub fn parse(s: &str) -> Option<QuestionStatus> {
        [
            QuestionStatus::Match,
            QuestionStatus::Mismatch,
            QuestionStatus::Unknown,
        ]
        .into_iter()
        .find(|x| x.name() == s)
    }
}

/// The kind comparison: which words are content words. A value's kind is the class of the slot that holds it, read
/// from the graph. A question word's kind is its class in the slots stage. Nothing is compared by similarity.
#[derive(Clone, Debug, PartialEq)]
pub struct Comparison {
    content: Vec<bool>,
}

/// A value an entity holds now: the value's word, the class of the slot edge it is held through, and when it was
/// written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldValue {
    pub value: u32,
    pub class: u32,
    pub time: u64,
}

impl Comparison {
    /// One flag per word of the vocabulary: true for a content word.
    pub fn new(content: Vec<bool>) -> Result<Self, String> {
        if content.is_empty() {
            return Err("the content mask covers no word".into());
        }
        Ok(Comparison { content })
    }

    /// The content mask: the persisted form.
    pub fn content(&self) -> &[bool] {
        &self.content
    }

    /// The status of `question` (token ids) against state: `has_state(t)` says whether a token is an entity with
    /// state, `values(e)` gives the values it holds, and `class_of(w)` the slot class of a word (None outside the
    /// slots stage's vocabulary).
    pub fn status(
        &self,
        question: &[u32],
        has_state: impl Fn(u32) -> bool,
        values: impl Fn(u32) -> Vec<HeldValue>,
        class_of: impl Fn(u32) -> Option<u32>,
    ) -> Option<QuestionStatus> {
        let e = *question.iter().find(|&&t| has_state(t))?;
        Some(self.compare_words(question.iter().copied(), e, &values(e), class_of))
    }

    fn compare_words(
        &self,
        question: impl Iterator<Item = u32>,
        e: u32,
        held: &[HeldValue],
        class_of: impl Fn(u32) -> Option<u32>,
    ) -> QuestionStatus {
        let mut res = QuestionStatus::Unknown;
        for w in question {
            if w == e || !self.content.get(w as usize).copied().unwrap_or(false) {
                continue;
            }
            let Some(kind) = class_of(w) else { continue };
            // the most recent value held in a slot of w's class (latest time, then the larger id)
            let best = (held.iter())
                .filter(|h| h.class == kind)
                .max_by_key(|h| (h.time, h.value));
            let Some(h) = best else { continue };
            if h.value == w {
                return QuestionStatus::Match;
            }
            res = QuestionStatus::Mismatch;
        }
        res
    }

    /// [`Comparison::status`] against a slot memory on a graph (an entity is a key with slots); refused for a
    /// malformed memory. Replay the borrowed word iterator for comparison. Even after finding
    /// the first entity, validate the entire question before returning an
    /// answer. Only the selected entity needs a materialised value list.
    pub fn status_words(
        &self,
        question: impl Iterator<Item = u32> + Clone,
        mem: &SlotView<'_>,
        class_of: impl Fn(u32) -> Option<u32>,
    ) -> Result<Option<QuestionStatus>, crate::slots::SlotWriteError> {
        let mut first = None;
        for t in question.clone() {
            if mem.contains(t)? && first.is_none() {
                first = Some(t);
            }
        }
        let Some(e) = first else { return Ok(None) };
        let held = mem.timed_values(e)?;
        Ok(Some(self.compare_words(question, e, &held, class_of)))
    }
}

/// P(answer | status): counts per status over a fixed answer list, smoothed by `smoothing`
/// per answer. Answers are kept sorted (the order of the distribution).
#[derive(Clone, Debug, PartialEq)]
pub struct AnswerTable {
    answers: Vec<String>,
    rows: HashMap<QuestionStatus, AnswerRow>,
    smoothing: f64,
}

/// Counts are model evidence. Only the resolved row is consumed.
#[derive(Clone, Debug, PartialEq)]
struct AnswerRow {
    counts: Vec<f64>,
    weights: Option<Vec<f64>>,
}

impl AnswerTable {
    /// From {status: {answer: count}}; the answer list is every answer seen, sorted.
    pub fn new(
        table: HashMap<QuestionStatus, HashMap<String, f64>>,
        smoothing: f64,
    ) -> Result<Self, String> {
        crate::select::finite_nonneg(smoothing, "smoothing")?;
        let mut answers: Vec<String> = table.values().flat_map(|c| c.keys().cloned()).collect();
        answers.sort();
        answers.dedup();
        let mut rows = HashMap::new();
        for (s, c) in &table {
            if c.is_empty() {
                continue; // no answers seen with this status: no read
            }
            let counts: Vec<_> = answers
                .iter()
                .map(|a| c.get(a).copied().unwrap_or(0.))
                .collect();
            let weights = crate::select::smoothed_outcomes(
                answers.len(),
                smoothing,
                counts.iter().copied().enumerate(),
                crate::maths::Total::Pairwise,
            )
            .map_err(|e| format!("{}: {e}", s.name()))?;
            rows.insert(*s, AnswerRow { counts, weights });
        }
        Ok(AnswerTable {
            answers,
            rows,
            smoothing,
        })
    }

    pub fn answers(&self) -> &[String] {
        &self.answers
    }

    /// The smoothing per answer.
    pub fn smoothing(&self) -> f64 {
        self.smoothing
    }

    /// The counts of a status over [`AnswerTable::answers`], if the table has it.
    pub fn counts(&self, status: QuestionStatus) -> Option<&[f64]> {
        self.rows.get(&status).map(|r| r.counts.as_slice())
    }

    /// P(answer | status) over the sorted answers, or None if the table has no entry for it.
    pub fn distribution(&self, status: QuestionStatus) -> Option<Vec<(String, f64)>> {
        let weights = self.rows.get(&status)?.weights.as_deref()?;
        Some(
            self.answers
                .iter()
                .cloned()
                .zip(weights.iter().copied())
                .collect(),
        )
    }
}
