//! The EM estimate of a program read's weights over observed positions. Nothing here reads a graph.
use super::{Refusal, Result};
use crate::occurrence::program::{mixture, Weights};
use serde::{Deserialize, Serialize};

/// The caller's budgets. None has a default.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    /// The most positions observed, fit and check documents together.
    pub positions: usize,
    /// The most iterations.
    pub iterations: usize,
    /// The least rise of the mean log likelihood per position, in nats, for another iteration.
    pub tolerance: f64,
}

impl Limits {
    pub(super) fn validate(&self) -> Result<()> {
        let valid = self.positions > 0
            && self.iterations > 0
            && self.tolerance.is_finite()
            && self.tolerance >= 0.0;
        valid.then_some(()).ok_or(Refusal::InvalidSettings)
    }
}

/// One position: the probability the row below gives its target, and each member's decision against the target
/// (`None` when it abstained, otherwise whether it decided the target).
#[derive(Clone, Debug, PartialEq)]
pub struct Position {
    pub base: f64,
    pub members: Vec<Option<bool>>,
}

/// What a running fit reports. An observer reads values only.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(tag = "event", rename_all = "lowercase")]
pub enum Progress {
    Observed {
        positions: usize,
    },
    Iteration {
        iteration: usize,
        log_likelihood: f64,
    },
}

/// Why the iterations stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Criterion {
    Tolerance,
    Iterations,
}

/// The EM estimate over a population.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Estimate {
    pub weights: Weights,
    pub criterion: Criterion,
    pub iterations: usize,
    /// The mean log likelihood per position, in nats: at the start, then after each iteration.
    pub trace: Vec<f64>,
}

/// The log likelihood of a population, in nats, with the read on and off.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Score {
    pub positions: usize,
    /// Positions at which at least one member decided.
    pub decided: usize,
    pub log_likelihood: f64,
    /// The row below alone: the read off.
    pub control: f64,
}

impl Score {
    pub fn bits(&self) -> f64 {
        -self.log_likelihood / std::f64::consts::LN_2 / self.positions as f64
    }
    pub fn control_bits(&self) -> f64 {
        -self.control / std::f64::consts::LN_2 / self.positions as f64
    }
}

/// The log likelihood of `positions` under `weights`, in nats.
pub fn log_likelihood(positions: &[Position], weights: &Weights) -> f64 {
    let each = positions
        .iter()
        .map(|p| mixture::probability(weights, &p.members, p.base).ln());
    each.sum()
}

/// Fit `lambda` and the shares to `positions` of `members` members.
pub fn em(
    positions: &[Position],
    members: usize,
    limits: &Limits,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Progress),
) -> Result<Estimate> {
    limits.validate()?;
    if positions.is_empty() || members == 0 {
        return Err(Refusal::Empty);
    }
    if positions.iter().any(|p| p.members.len() != members) {
        return Err(Refusal::InvalidSettings);
    }
    let n = positions.len() as f64;
    let mut w = Weights {
        lambda: 0.5,
        shares: vec![1.0 / members as f64; members],
    };
    let mean = |w: &Weights| log_likelihood(positions, w) / n;
    let mut trace = vec![mean(&w)];
    let mut criterion = Criterion::Iterations;
    for iteration in 1..=limits.iterations {
        if cancel() {
            return Err(Refusal::Cancelled);
        }
        let mut taken = vec![0.0; members];
        for p in positions {
            let total = mixture::probability(&w, &p.members, p.base);
            for ((r, d), share) in taken.iter_mut().zip(&p.members).zip(&w.shares) {
                let emitted = d.map_or(p.base, |hit| f64::from(u8::from(hit)));
                *r += w.lambda * share * emitted / total;
            }
        }
        let members_total: f64 = taken.iter().sum();
        if members_total <= 0.0 {
            // no position is the members': lambda is 0, outside what a policy admits
            let shares = w.shares.clone();
            return Err(Refusal::Boundary(Weights {
                lambda: 0.0,
                shares,
            }));
        }
        w = Weights {
            lambda: members_total / n,
            shares: taken.iter().map(|r| r / members_total).collect(),
        };
        if !w.lambda.is_finite() || w.shares.iter().any(|s| !s.is_finite()) {
            return Err(Refusal::NonFinite);
        }
        let ll = mean(&w);
        if !ll.is_finite() {
            return Err(Refusal::NonFinite);
        }
        report(Progress::Iteration {
            iteration,
            log_likelihood: ll,
        });
        let rise = ll - trace[trace.len() - 1];
        trace.push(ll);
        if rise <= limits.tolerance {
            criterion = Criterion::Tolerance;
            break;
        }
    }
    if !w.valid(members) {
        return Err(Refusal::Boundary(w));
    }
    Ok(Estimate {
        iterations: trace.len() - 1,
        weights: w,
        criterion,
        trace,
    })
}
