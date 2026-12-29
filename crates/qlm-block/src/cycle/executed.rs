//! The driver's after-execution scoring ([`StepScore::Executed`](super::StepScore::Executed)) and the stopping term
//! every derivation's score carries.

use super::error::CycleError;
use super::scorer::{score_checked, Scored};
use super::search::SearchError;
use super::types::{CycleTypes, Partial, Transform, Verdict};
use crate::state::Graph;

/// What a goal test's stopping probability adds to a derivation's score: log P(stop) for an accept, log(1 − P(stop))
/// for a continue, nothing otherwise.
pub(super) fn stop_term(verdict: Verdict, stop_log_prob: Option<f64>) -> f64 {
    match (verdict, stop_log_prob) {
        (Verdict::Accept, Some(lp)) => lp,
        (Verdict::Continue, Some(lp)) => (-lp.exp_m1()).ln(),
        _ => 0.0,
    }
}

/// The transform scores the children one depth applied (`depth`, in application order); each child's score becomes
/// its log-score (its stopping term kept) and its last step's raw and combined score. Returns the continued children,
/// in application order: the next frontier before the cut. The scores are checked by the one scorer contract
/// ([`score_checked`]); a refusal is typed ([`SearchError::Scorer`]) and comes before any child is changed.
pub(super) fn score_executed(
    g: &Graph,
    t: &CycleTypes,
    transform: &dyn Transform,
    depth: &mut [(Partial, Verdict)],
) -> Result<Vec<Partial>, CycleError> {
    if depth.is_empty() {
        return Ok(Vec::new());
    }
    let children: Vec<&Partial> = depth.iter().map(|(p, _)| p).collect();
    let what = Scored::Executed {
        children: &children,
    };
    let scores = score_checked(transform.scorer(), g, t, what).map_err(SearchError::Scorer)?;
    let mut next = Vec::new();
    for ((child, verdict), s) in depth.iter_mut().zip(scores) {
        let last = child.steps.last_mut().expect("an applied child has a step");
        (last.raw, last.combined) = (s, s);
        child.log_score = s + stop_term(*verdict, last.stop_log_prob);
        if *verdict == Verdict::Continue {
            next.push(child.clone());
        }
    }
    Ok(next)
}
