//! **One scorer contract** (S2.2e-1, design S2.2e-DESIGN.md §2): every family's scores reach the driver through
//! [`Scorer`]. It replaces three hooks: the proposal-time scorer fn alias, the after-execution `AppliedScorer`, and the
//! numeric read's policy hook as a separate kind of hook (now [`super::PolicyHook`], a [`Scorer`]).
//!
//! A scorer says when it scores ([`Scorer::when`], checked against the search's [`StepScore`] before the cycle
//! runs), scores what it is given ([`Scored`]) and says which model data it scores with ([`Scorer::identity`]).
//! What it returns is checked once, here ([`check`]), whatever the family. A closure over (graph, derivation) is a
//! proposal-time scorer of a caller's (untracked).
//!
//! S2.2e-2 adds evidence (terms that sum to each score) to what a scorer returns.

use super::policy::PolicyError;
use super::search::StepScore;
use super::types::{CycleTypes, Partial};
use super::PolicyIdentity;
use qlm_wgraph::Graph;

/// What a scorer is asked to score.
#[derive(Clone, Copy)]
pub enum Scored<'a> {
    /// At proposal: the `ops` operations a transform offers for the next step of `at` (one score each; −∞ masks).
    Proposal { at: &'a Partial, ops: usize },
    /// After execution: the children one depth applied, in application order (one finite score each).
    Executed { children: &'a [&'a Partial] },
}

impl Scored<'_> {
    /// When this is asked.
    pub fn when(&self) -> StepScore {
        match self {
            Scored::Proposal { .. } => StepScore::Proposal,
            Scored::Executed { .. } => StepScore::Executed,
        }
    }

    /// How many scores it asks for.
    pub fn want(&self) -> usize {
        match self {
            Scored::Proposal { ops, .. } => *ops,
            Scored::Executed { children } => children.len(),
        }
    }
}

/// One scorer contract for every family: what it scores, its scores, and which model data it scores with. A
/// stateful scorer (the numeric read's policy hook) keeps its state behind its own cell: the driver holds scorers
/// shared.
pub trait Scorer {
    /// When the driver calls it: at proposal or after execution.
    fn when(&self) -> StepScore;
    /// One log-score per item asked for (log-linear: P ∝ exp(score)). The driver checks the result ([`check`]).
    fn score(&self, g: &Graph, t: &CycleTypes, what: Scored<'_>) -> Result<Vec<f64>, ScorerError>;
    /// Which model data it scores with; a caller's scorer says Caller (untracked).
    fn identity(&self) -> PolicyIdentity;
}

/// A caller's proposal-time scorer: a closure over the graph and the derivation, one log-score per op offered. Its
/// errors are its own (a Python exception's message), carried as [`ScorerError::Caller`].
impl<F> Scorer for F
where
    F: Fn(&Graph, &Partial) -> Result<Vec<f64>, String>,
{
    fn when(&self) -> StepScore {
        StepScore::Proposal
    }

    fn score(&self, g: &Graph, _t: &CycleTypes, what: Scored<'_>) -> Result<Vec<f64>, ScorerError> {
        match what {
            Scored::Proposal { at, .. } => {
                self(g, at).map_err(|message| ScorerError::Caller { message })
            }
            Scored::Executed { .. } => Err(ScorerError::WrongCall {
                scores: StepScore::Proposal,
                called: StepScore::Executed,
            }),
        }
    }

    fn identity(&self) -> PolicyIdentity {
        PolicyIdentity::Caller
    }
}

/// Calls `scorer` for `what` and checks its scores: the one place a family's scores are checked.
pub fn score_checked(
    scorer: &dyn Scorer,
    g: &Graph,
    t: &CycleTypes,
    what: Scored<'_>,
) -> Result<Vec<f64>, ScorerError> {
    if scorer.when() != what.when() {
        return Err(ScorerError::WrongCall {
            scores: scorer.when(),
            called: what.when(),
        });
    }
    let scores = scorer.score(g, t, what)?;
    check(&scores, what)?;
    Ok(scores)
}

/// A scorer's output for `what`: as many scores as asked; at proposal none NaN or +∞ (−∞ masks an op), after
/// execution every score finite.
pub fn check(scores: &[f64], what: Scored<'_>) -> Result<(), ScorerError> {
    check_scores(scores, what.want(), what.when())
}

/// The one check every score passes, whoever asked for it: `want` scores, at proposal none NaN or +∞, after
/// execution every one finite. [`check`] is it for a driver call; the numeric read's policy hook calls it for the
/// records' first scores, which no driver call asks for.
pub fn check_scores(scores: &[f64], want: usize, when: StepScore) -> Result<(), ScorerError> {
    let got = scores.len();
    if got != want {
        return Err(ScorerError::Count { got, want, when });
    }
    let bad = |x: f64| match when {
        StepScore::Proposal => x.is_nan() || x == f64::INFINITY,
        StepScore::Executed => !x.is_finite(),
    };
    match scores.iter().position(|&x| bad(x)) {
        Some(at) => Err(ScorerError::NotFinite {
            at,
            score: scores[at],
            when,
        }),
        None => Ok(()),
    }
}

/// Why scoring failed: typed, one variant per cause.
#[derive(Clone, Debug, PartialEq)]
pub enum ScorerError {
    /// A fixed derivation cannot silently drop or renumber a historical Result.
    IneligibleResult {
        node: qlm_wgraph::basics::NodeId,
    },
    /// A derivation's quantity that is no longer current ([`crate::slots::not_current`]): history, never an operand.
    NotCurrent {
        node: qlm_wgraph::basics::NodeId,
        cause: crate::slots::NotCurrentCause,
    },
    Eligibility(super::selection::EligibilityError),
    /// The supplied library could not resolve the capability candidates.
    Candidates(String),
    /// It gave `got` scores where `want` were asked.
    Count {
        got: usize,
        want: usize,
        when: StepScore,
    },
    /// Score `at` is not allowed: NaN or +∞ at proposal, any non-finite score after execution.
    NotFinite {
        at: usize,
        score: f64,
        when: StepScore,
    },
    /// It was called at a time it does not score at.
    WrongCall {
        scores: StepScore,
        called: StepScore,
    },
    /// A caller's scorer (a closure, a Python callable) refused; its own message.
    Caller {
        message: String,
    },
    /// The numeric read's derivation policy refused.
    Policy(PolicyError),
}

impl std::fmt::Display for ScorerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScorerError::IneligibleResult { node } => {
                write!(f, "Result {node} is no longer eligible")
            }
            ScorerError::NotCurrent { node, cause } => {
                write!(f, "quantity {node} is no longer current: {cause}")
            }
            ScorerError::Eligibility(e) => write!(f, "{e}"),
            ScorerError::Count { got, want, when } => {
                write!(
                    f,
                    "the scorer gave {got} scores for {want} {}",
                    when.items()
                )
            }
            ScorerError::NotFinite { at, score, when } => {
                let why = match when {
                    StepScore::Proposal => "NaN or +inf",
                    StepScore::Executed => "not finite",
                };
                write!(
                    f,
                    "the scorer gave {} {at} the score {score}, which is {why}",
                    when.item()
                )
            }
            ScorerError::WrongCall { scores, called } => write!(
                f,
                "a scorer that scores {} was called {}",
                scores.name(),
                called.name()
            ),
            ScorerError::Candidates(message) | ScorerError::Caller { message } => {
                write!(f, "{message}")
            }
            ScorerError::Policy(e) => write!(f, "{e}"),
        }
    }
}

impl From<ScorerError> for String {
    fn from(e: ScorerError) -> String {
        e.to_string()
    }
}

impl From<PolicyError> for ScorerError {
    fn from(e: PolicyError) -> ScorerError {
        ScorerError::Policy(e)
    }
}
