//! What the read's two steps give the observed text, and the weights that give it most.
//!
//! The steps are fitted apart, each on its own loss: the gate on whether the next word was a used one, the words on
//! which used word it was. Both losses are convex, the base is a frozen offset, and no gradient reaches it.
use super::super::native::{self, minimize, Estimate, Limits, Progress};
use crate::cycle::selection::{log_shares, Branches};
use rayon::prelude::*;
use serde::Serialize;

/// What the next word was, from the document's own history.
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Used only in earlier sentences.
    Earlier,
    SameSentence,
    First,
    End,
    /// The row that pools the words outside the vocabulary.
    Unknown,
}

/// One candidate at one position: the parent's probability of it and its path values.
pub struct Choice {
    pub base: f64,
    pub values: Vec<f64>,
}

pub struct Position {
    pub document: usize,
    pub kind: Kind,
    /// The parent's log-probability of the word that came.
    pub target: f64,
    pub hit: Option<usize>,
    pub candidates: Vec<Choice>,
    pub distinct_words: usize,
    /// The gate's inputs, when both branches have mass.
    pub gate: Option<Vec<f64>>,
    pub(super) branches: Branches,
}

/// The fitted weights of both steps.
#[derive(Clone, Debug, PartialEq)]
pub struct Weights {
    pub gate: Vec<f64>,
    pub words: Vec<f64>,
}

/// One step of the read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Step {
    Gate,
    Words,
}

impl Step {
    pub fn name(self) -> &'static str {
        match self {
            Step::Gate => "gate",
            Step::Words => "words",
        }
    }
}

/// The control: the same positions, with each one's path values moved to other candidates (a fixed rotation).
pub fn shuffle(rows: &mut [Position]) {
    for p in rows {
        let n = p.candidates.len();
        let mut values: Vec<_> = (p.candidates.iter_mut())
            .map(|c| std::mem::take(&mut c.values))
            .collect();
        values.rotate_left(if n > 1 { n / 2 } else { 0 });
        for (c, v) in p.candidates.iter_mut().zip(values) {
            c.values = v;
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn add(g: &mut [f64], values: &[f64], by: f64) {
    g.iter_mut().zip(values).for_each(|(g, v)| *g += by * v);
}

impl Position {
    /// The gate's inputs where the read decides: not at END or the unknown row, which are in neither branch.
    fn decided(&self) -> Option<&[f64]> {
        let kept = matches!(self.kind, Kind::End | Kind::Unknown);
        self.gate.as_deref().filter(|_| !kept)
    }

    /// Whether `step` had to choose here.
    fn counts(&self, step: Step) -> bool {
        self.decided().is_some() && (step == Step::Gate || self.hit.is_some())
    }

    /// The mass each candidate has under the word weights, before normalisation, and their total.
    fn masses(&self, words: &[f64]) -> (Vec<f64>, f64) {
        let raised = |c: &Choice| c.base * dot(words, &c.values).exp();
        let raised: Vec<f64> = self.candidates.iter().map(raised).collect();
        let total = raised.iter().sum();
        (raised, total)
    }

    /// The read's probability that the next word is one the document has used.
    pub fn reuse(&self, w: &Weights) -> f64 {
        let Branches { members, others } = self.branches;
        self.gate.as_ref().map_or(members, |x| {
            (members + others) * log_shares(dot(&w.gate, x)).0.exp()
        })
    }

    /// The read's log-probability of the word that came.
    pub fn log_prob(&self, w: &Weights) -> f64 {
        let Some(x) = self.decided() else {
            return self.target;
        };
        let Branches { members, others } = self.branches;
        let (used, new) = log_shares(dot(&w.gate, x));
        let mass = (members + others).ln();
        match self.hit {
            Some(h) => {
                let score = dot(&w.words, &self.candidates[h].values);
                mass + used + self.target + score - self.masses(&w.words).1.ln()
            }
            None => mass + new + self.target - others.ln(),
        }
    }

    /// Adds the gradient of this position's loss in `step` to `g`, and returns the loss.
    fn credit(&self, step: Step, x: &[f64], g: &mut [f64]) -> f64 {
        let (Some(inputs), hit) = (self.decided(), self.hit) else {
            return 0.0;
        };
        match (step, hit) {
            (Step::Gate, _) => {
                let (used, new) = log_shares(dot(x, inputs));
                add(g, inputs, used.exp() - f64::from(u8::from(hit.is_some())));
                -if hit.is_some() { used } else { new }
            }
            (Step::Words, None) => 0.0,
            (Step::Words, Some(h)) => {
                let (raised, total) = self.masses(x);
                for (c, e) in self.candidates.iter().zip(&raised) {
                    add(g, &c.values, e / total);
                }
                add(g, &self.candidates[h].values, -1.0);
                -(raised[h] / total).ln()
            }
        }
    }
}

const CHUNK: usize = 2048;

/// The weights that minimise the mean of `credit` over `rows` plus `ridge` times their squared length. `credit`
/// returns a row's loss and adds its gradient. A type of evidence that is not `used` keeps weight zero: that is how
/// a control leaves evidence out.
#[allow(clippy::too_many_arguments)] // as the two callers' public functions, plus the loss
pub(in crate::fit) fn solve<T: Sync>(
    rows: &[T],
    chunk: usize,
    used: &[bool],
    ridge: f64,
    limits: Limits,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Progress),
    credit: impl Fn(&T, &[f64], &mut [f64]) -> f64 + Sync,
) -> Result<Estimate, native::Refusal> {
    if rows.is_empty() {
        return Err(native::Refusal::Empty);
    }
    let n = rows.len() as f64;
    let zeros = || vec![0.0; used.len()];
    let objective = |x: &[f64]| {
        // fixed chunks reduced in order: the result does not depend on the threads
        let parts: Vec<(f64, Vec<f64>)> = rows
            .par_chunks(chunk)
            .map(|chunk| {
                let mut g = zeros();
                let loss = chunk.iter().map(|p| credit(p, x, &mut g)).sum();
                (loss, g)
            })
            .collect();
        let (mut loss, mut g) = (0.0, zeros());
        for (l, part) in parts {
            loss += l;
            add(&mut g, &part, 1.0);
        }
        for ((g, x), used) in g.iter_mut().zip(x).zip(used) {
            *g = if *used { *g / n + 2.0 * ridge * x } else { 0.0 };
        }
        Ok((loss / n + ridge * dot(x, x), g))
    };
    minimize(zeros(), limits, rows.len(), cancel, report, objective)
}

/// The weights of one step ([`solve`]), over the positions where it had to choose.
pub fn weights(
    rows: &[Position],
    step: Step,
    used: &[bool],
    ridge: f64,
    limits: Limits,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Progress),
) -> Result<Estimate, native::Refusal> {
    let rows: Vec<&Position> = rows.iter().filter(|p| p.counts(step)).collect();
    let credit = |p: &&Position, x: &[f64], g: &mut [f64]| p.credit(step, x, g);
    solve(&rows, CHUNK, used, ridge, limits, cancel, report, credit)
}
