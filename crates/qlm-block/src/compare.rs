//! **Comparison.** Boolean primitives over values and over contextual state.
//!
//! - [`equal`] and [`member`]: equality and membership of items (numbers through the supplied `EQ` program,
//!   exact and across integer/rational; tokens by identity).
//! - [`Comparison::status`]: a question's words compared with the slot values of the entity it
//!   mentions. Among the entity's values of the same kind as a question word (cosine over a
//!   caller-supplied embedding matrix ≥ τ), the most recent decides: `Match` if it is that
//!   word, else `Mismatch`; `Unknown` if no question word has a value of its kind; `None` if
//!   the question mentions no entity with state.
//! - [`AnswerTable`]: P(answer word | status), counts as data with additive smoothing.
//!
//! The comparison is SUPPLIED (the embedding, τ, which words are content); which words answer
//! and when to read are learned (the answer table, a [`crate::counted_gate::CountedGate`]).
//!
//! Reference: `q-lm-arch/v6/boolread.py` (`status`) and `v6/numread.py` (the answer read).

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

/// The kind comparison: unit-normalised embedding rows (`dim` columns), the content mask, τ.
#[derive(Clone, Debug, PartialEq)]
pub struct Comparison {
    rows: Vec<f64>,
    dim: usize,
    content: Vec<bool>,
    tau: f64,
}

impl Comparison {
    /// `emb` row-major (`emb.len() / dim` rows). With `normalize`, each row is divided by
    /// max(‖row‖, 1e-9); otherwise the rows are used as given (already unit-normalised).
    pub fn new(
        emb: Vec<f64>,
        dim: usize,
        normalize: bool,
        content: Vec<bool>,
        tau: f64,
    ) -> Result<Self, String> {
        if dim == 0 || !emb.len().is_multiple_of(dim) {
            return Err(format!("{} values are not rows of {dim}", emb.len()));
        }
        if !tau.is_finite() {
            return Err("tau must be finite".into());
        }
        let mut rows = emb;
        if normalize {
            for r in rows.chunks_mut(dim) {
                let n =
                    qlm_wgraph::linalg::pairwise_sum(&r.iter().map(|x| x * x).collect::<Vec<_>>())
                        .sqrt()
                        .max(1e-9);
                r.iter_mut().for_each(|x| *x /= n);
            }
        }
        Ok(Comparison {
            rows,
            dim,
            content,
            tau,
        })
    }

    /// The rows as used (row-major), their width, the content mask and τ: the persisted form
    /// (reopened with `normalize` false).
    pub fn rows(&self) -> &[f64] {
        &self.rows
    }
    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn content(&self) -> &[bool] {
        &self.content
    }
    pub fn tau(&self) -> f64 {
        self.tau
    }

    fn n_rows(&self) -> usize {
        self.rows.len() / self.dim
    }
    fn row(&self, i: u32) -> &[f64] {
        &self.rows[i as usize * self.dim..(i as usize + 1) * self.dim]
    }
    /// Cosine of two tokens' rows (both must be rows).
    pub fn cosine(&self, a: u32, b: u32) -> f64 {
        self.row(a)
            .iter()
            .zip(self.row(b))
            .map(|(x, y)| x * y)
            .sum()
    }

    /// The status of `question` (token ids) against state: `has_state(t)` says whether a token
    /// is an entity with state, `values(e)` gives its slot values as (value, write time).
    pub fn status(
        &self,
        question: &[u32],
        has_state: impl Fn(u32) -> bool,
        values: impl Fn(u32) -> Vec<(u32, u64)>,
    ) -> Option<QuestionStatus> {
        let e = *question.iter().find(|&&t| has_state(t))?;
        Some(self.compare_words(question.iter().copied(), e, &values(e)))
    }

    fn compare_words(
        &self,
        question: impl Iterator<Item = u32>,
        e: u32,
        vals: &[(u32, u64)],
    ) -> QuestionStatus {
        let rows = self.n_rows();
        let mut res = QuestionStatus::Unknown;
        for w in question {
            if w == e
                || !self.content.get(w as usize).copied().unwrap_or(false)
                || w as usize >= rows
            {
                continue;
            }
            // the most recent value of w's kind (latest time, then the larger id, as the reference's max)
            let best = (vals.iter())
                .filter(|&&(v, _)| (v as usize) < rows && self.cosine(v, w) >= self.tau)
                .max_by_key(|&&(v, t)| (t, v));
            let Some(&(v, _)) = best else { continue };
            if v == w {
                return QuestionStatus::Match;
            }
            res = QuestionStatus::Mismatch;
        }
        res
    }

    /// [`Comparison::status`] against a slot memory on a graph (an entity is a key with slots); refused for a
    /// malformed memory.
    pub fn status_in(
        &self,
        question: &[u32],
        mem: &SlotView<'_>,
    ) -> Result<Option<QuestionStatus>, crate::slots::SlotWriteError> {
        self.status_words(question.iter().copied(), mem)
    }

    /// Replay the borrowed word iterator for comparison. Even after finding
    /// the first entity, validate the entire question before returning an
    /// answer. Only the selected entity needs a materialised value list.
    pub(crate) fn status_words(
        &self,
        question: impl Iterator<Item = u32> + Clone,
        mem: &SlotView<'_>,
    ) -> Result<Option<QuestionStatus>, crate::slots::SlotWriteError> {
        let mut first = None;
        for t in question.clone() {
            if mem.contains(t)? && first.is_none() {
                first = Some(t);
            }
        }
        let Some(e) = first else { return Ok(None) };
        Ok(Some(self.compare_words(question, e, &mem.timed_values(e)?)))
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

/// Counts are checkpoint evidence. Only the resolved row is consumed.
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
                qlm_wgraph::linalg::Total::Pairwise,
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
