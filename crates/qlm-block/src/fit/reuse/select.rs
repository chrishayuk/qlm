//! Acquiring which evidence each step of the read uses: forward selection over a pool of candidate types, each set
//! judged by the step's loss on stories it was not fitted on.
//!
//! The pool is supplied: every named path type and declared feature of the request. What is acquired is which of them
//! the read keeps. Each round fits the words step once per candidate not yet admitted, with the admitted ones, and
//! admits the one whose held-out loss is lowest, if it lowers the loss by more than the penalty. A tie goes to the
//! earlier candidate in the pool, so the search is deterministic. The positions are observed once for each split.
use super::loss::{weights, Position, Step};
use crate::fit::native::{self, Limits, Progress};
use serde::{Deserialize, Serialize};

/// How the read's evidence is acquired. Every bound is the caller's.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Select {
    /// Stories after the fitted ones, on which each candidate set is judged.
    pub validate: usize,
    /// The least fall in mean held-out words loss, in nats a position, that admits a type.
    pub penalty: f64,
    /// The most types admitted, for each step selected.
    pub admit: usize,
    /// Whether the gate's inputs are selected too. The words step's paths always are.
    pub gate: bool,
    /// The control: each position's values are moved to other candidates (a fixed rotation) in both splits before
    /// the selection, so a type can only lower the held-out loss through how its values are spread, not through
    /// which candidate has them.
    pub rotate: bool,
}

/// One round: the type admitted (by its place in the pool), the held-out loss after it, and the fits it took.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Round {
    pub admitted: Option<usize>,
    pub loss: f64,
    pub fits: usize,
}

/// What each selected step admitted, round by round.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Selection {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gate: Option<Vec<Round>>,
    pub words: Vec<Round>,
}

/// The mean loss of `step` on `rows` under weights `x`, over the positions where the step had to choose.
pub(super) fn held_out(rows: &[Position], step: Step, x: &[f64]) -> f64 {
    let losses: Vec<f64> = rows.iter().filter_map(|p| p.loss(step, x)).collect();
    losses.iter().sum::<f64>() / losses.len().max(1) as f64
}

/// The types of the pool `step` keeps, and the rounds that chose them. The first round fits none.
#[allow(clippy::too_many_arguments)]
pub(super) fn admit(
    fit: &[Position],
    judge: &[Position],
    step: Step,
    pool: usize,
    select: Select,
    ridge: f64,
    limits: Limits,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Progress),
) -> Result<(Vec<bool>, Vec<Round>), native::Refusal> {
    let mut used = vec![false; pool];
    let loss = |used: &[bool]| -> Result<f64, native::Refusal> {
        let fitted = weights(fit, step, used, ridge, limits, cancel, report)?;
        Ok(held_out(judge, step, &fitted.parameters))
    };
    let mut best = loss(&used)?;
    let mut rounds = vec![Round {
        admitted: None,
        loss: best,
        fits: 1,
    }];
    for _ in 0..select.admit {
        let mut top: Option<(usize, f64)> = None;
        let mut fits = 0;
        for i in 0..pool {
            if used[i] {
                continue;
            }
            used[i] = true;
            let l = loss(&used)?;
            used[i] = false;
            fits += 1;
            if top.is_none_or(|(_, b)| l < b) {
                top = Some((i, l));
            }
        }
        match top {
            Some((i, l)) if best - l > select.penalty => {
                used[i] = true;
                best = l;
                rounds.push(Round {
                    admitted: Some(i),
                    loss: l,
                    fits,
                });
            }
            _ => break,
        }
    }
    Ok((used, rounds))
}
