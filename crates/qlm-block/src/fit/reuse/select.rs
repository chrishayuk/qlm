//! Acquiring which evidence the words step reads: forward selection over a pool of candidate types, each set judged
//! by its loss on stories it was not fitted on.
//!
//! The pool is supplied: every named path type and declared feature of the request. What is acquired is which of them
//! the read keeps. Each round fits the words step once per candidate not yet admitted, with the admitted ones, and
//! admits the one whose held-out loss is lowest, if it lowers the loss by more than the penalty. A tie goes to the
//! earlier candidate in the pool, so the search is deterministic. The positions are observed once for each split.
use super::loss::{weights, Position, Step};
use crate::fit::native::{self, Limits, Progress};
use serde::{Deserialize, Serialize};

/// How the words step's evidence is acquired. Every bound is the caller's.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Select {
    /// Stories after the fitted ones, on which each candidate set is judged.
    pub validate: usize,
    /// The least fall in mean held-out words loss, in nats a position, that admits a type.
    pub penalty: f64,
    /// The most types admitted.
    pub admit: usize,
    /// The control: each position's values are moved to other candidates (a fixed rotation) in both splits before
    /// the selection, so a type can only lower the held-out loss through how its values are spread, not through
    /// which candidate has them.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rotate: bool,
}

/// One round: the type admitted (by its place in the pool), the held-out loss after it, and the fits it took.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Round {
    pub admitted: Option<usize>,
    pub loss: f64,
    pub fits: usize,
}

/// The mean words loss of `rows` under `words`, over the positions where the step had to choose.
pub(super) fn held_out(rows: &[Position], words: &[f64]) -> f64 {
    let losses: Vec<f64> = rows.iter().filter_map(|p| p.words_loss(words)).collect();
    losses.iter().sum::<f64>() / losses.len().max(1) as f64
}

/// The types of the pool the words step keeps, and the rounds that chose them. The first round fits none.
#[allow(clippy::too_many_arguments)]
pub(super) fn admit(
    fit: &[Position],
    judge: &[Position],
    pool: usize,
    select: Select,
    ridge: f64,
    limits: Limits,
    cancel: &dyn Fn() -> bool,
    report: &dyn Fn(Progress),
) -> Result<(Vec<bool>, Vec<Round>), native::Refusal> {
    let mut used = vec![false; pool];
    let loss = |used: &[bool]| -> Result<f64, native::Refusal> {
        let words = weights(fit, Step::Words, used, ridge, limits, cancel, report)?;
        Ok(held_out(judge, &words.parameters))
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
