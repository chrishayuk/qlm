//! What the read's two steps give the observed text, and the weights that give it most.
//!
//! The steps are fitted apart, each on its own loss: the gate on whether the next word was a used one, the words on
//! which used word it was. Both losses are convex, the base is a frozen offset, and no gradient reaches it.
use crate::cycle::selection::{log_shares, Branches};
use crate::fit::native::{
    self,
    credit::{estimate, Weighting},
    Estimate, Limits, Progress,
};
use crate::fit::optim::{add, dot};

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
        self.branches
            .probability(self.gate.as_ref().map(|x| dot(&w.gate, x)))
    }

    /// The read's log-probability of the word that came.
    pub fn log_prob(&self, w: &Weights) -> f64 {
        let Some(x) = self.decided() else {
            return self.target;
        };
        let member = self.hit.map(|h| {
            (
                dot(&w.words, &self.candidates[h].values),
                self.masses(&w.words).1,
            )
        });
        self.branches.observed(dot(&w.gate, x), self.target, member)
    }

    /// This position's loss in `step` under that step's weights `x`, where the step had to choose.
    pub(super) fn loss(&self, step: Step, x: &[f64]) -> Option<f64> {
        let inputs = self.decided().filter(|_| self.counts(step))?;
        Some(match (step, self.hit) {
            (Step::Gate, hit) => {
                let (used, new) = log_shares(dot(x, inputs));
                -if hit.is_some() { used } else { new }
            }
            (Step::Words, Some(h)) => {
                let (raised, total) = self.masses(x);
                -(raised[h] / total).ln()
            }
            (Step::Words, None) => return None,
        })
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

/// The weights of one step that minimise its mean loss plus `ridge` times their squared length. A type of evidence
/// that is not `used` keeps weight zero: that is how a control leaves evidence out.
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
    estimate(
        rows.len(),
        CHUNK,
        Weighting::Mean(used),
        ridge,
        limits,
        (cancel, report),
        |i, x, g| rows[i].credit(step, x, g),
    )
}
