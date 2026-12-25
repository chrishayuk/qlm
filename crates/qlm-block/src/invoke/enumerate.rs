//! The candidates of one invocation step: filter by arity, domain and definedness, bind, execute, score. The one
//! implementation behind [`super::invoke_step`] and the cycle's invoke transform (`crate::cycle::InvokeTransform`).

use super::bind::BindTable;
use super::step::{Bindings, CheckedOffer, Operand, StepCandidate};
use crate::cycle::selection::{normalise_log, normalise_with_prior};
use crate::cycle::LimitError;
use qlm_alu::{Alu, Value};
use qlm_wgraph::basics::NodeId;

/// The enumeration's bounds and switches (see [`super::InvokeConfig`]).
pub(crate) struct Enumerate<'a> {
    pub top_caps: usize,
    pub max_bindings: usize,
    pub bindings: Bindings,
    /// Every binding must use at least one of these nodes (`None`: no requirement).
    pub require: Option<&'a [NodeId]>,
    /// Steps all the definedness executions may use together (`u64::MAX`: only each capability's own bound).
    pub allowance: u64,
}

/// The bindings of `k` slots over `n` operands in lexicographic order (see [`Bindings`]), at most `limit`.
fn bindings(
    n: usize,
    k: usize,
    mode: Bindings,
    limit: usize,
    out: &mut Vec<Vec<usize>>,
) -> Result<(), LimitError> {
    fn rec(
        n: usize,
        k: usize,
        reuse: bool,
        cur: &mut Vec<usize>,
        used: &mut [bool],
        out: &mut Vec<Vec<usize>>,
        limit: usize,
    ) -> bool {
        if cur.len() == k {
            if out.len() >= limit {
                return false;
            }
            out.push(cur.clone());
            return true;
        }
        for i in 0..n {
            if used[i] && !reuse {
                continue;
            }
            let was = used[i];
            used[i] = true;
            cur.push(i);
            let ok = rec(n, k, reuse, cur, used, out, limit);
            cur.pop();
            used[i] = was;
            if !ok {
                return false;
            }
        }
        true
    }
    let reuse = mode == Bindings::WithRepetition;
    if rec(
        n,
        k,
        reuse,
        &mut Vec::new(),
        &mut vec![false; n],
        out,
        limit,
    ) {
        Ok(())
    } else {
        Err(LimitError::Bindings {
            limit,
            slots: k,
            operands: n,
        })
    }
}

/// What [`candidates`] found, and the work it did.
pub(crate) struct Found {
    pub found: Vec<(StepCandidate, f64)>,
    /// Steps the definedness executions used.
    pub work: u64,
    /// `allowance` ran out: enumeration stopped early, `found` is incomplete.
    pub spent: bool,
    /// Eligible capabilities (arity met, score above −∞) past `top_caps`, never examined.
    pub unexamined: usize,
}

/// The executed candidates with their log-probabilities, most probable first (ties: capability index, then binding order), with `prob`
/// normalised over them and `node` unset. `values[i]` is `ops[i]`'s value; `address[i]` scores `caps[i]`
/// (−∞ masks it). The caller has checked the address, the operands and the capabilities. Every execution is
/// charged against `e.allowance`; when it runs out, enumeration stops and the result says so.
pub(crate) fn candidates(
    caps: &[CheckedOffer<'_>],
    address: &[f64],
    bind: &BindTable,
    ops: &[Operand],
    values: &[Value],
    e: &Enumerate<'_>,
    alu: &Alu,
) -> Result<Found, LimitError> {
    let (mut work, mut spent) = (0u64, false);
    let lp = address;
    let mut order: Vec<usize> = (0..caps.len()).collect();
    order.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]).then(a.cmp(&b)));
    // (cap, binding, value, log P(cap) + log P(binding | cap))
    let mut cands: Vec<(usize, Vec<usize>, Value, f64)> = Vec::new();
    let mut taken = 0;
    // a capability is eligible when its arity is met and the caller did not mask it (-inf, a declared exclusion)
    let eligible = |c: usize| {
        let k = caps[c].capability().arity();
        let enough = match e.bindings {
            Bindings::Distinct => k <= ops.len(),
            Bindings::WithRepetition => !ops.is_empty(),
        };
        enough && lp[c] != f64::NEG_INFINITY
    };
    let mut unexamined = 0;
    for (pos, &c) in order.iter().enumerate() {
        if taken >= e.top_caps {
            unexamined = order[pos..].iter().filter(|&&c| eligible(c)).count();
            break;
        }
        let k = caps[c].capability().arity();
        if !eligible(c) {
            continue;
        }
        let mut perms = Vec::new();
        bindings(ops.len(), k, e.bindings, e.max_bindings, &mut perms)?;
        let mut mine: Vec<(Vec<usize>, Value, f64)> = Vec::new();
        for p in perms {
            if let Some(r) = e.require {
                if !p.iter().any(|&i| r.contains(&ops[i].node)) {
                    continue;
                }
            }
            let args: Vec<Value> = p.iter().map(|&i| values[i].clone()).collect();
            let left = e.allowance - work;
            let cap = caps[c].capability();
            let (v, bound, used) = cap.as_value(cap.apply_outcome(&args, alu, left), left);
            work += used.min(left);
            if bound && left < cap.work {
                spent = true;
                break;
            }
            let Some(v) = v else {
                continue;
            };
            let per: Vec<&[String]> = p.iter().map(|&i| ops[i].feats.as_slice()).collect();
            let s = bind.score(c, &per);
            if s == f64::NEG_INFINITY {
                continue; // the binding table excludes it
            }
            mine.push((p, v, s));
        }
        if spent {
            break;
        }
        if mine.is_empty() {
            continue; // the state admits no binding: not proposed
        }
        taken += 1;
        let mut scores: Vec<_> = mine.iter().map(|m| m.2).collect();
        normalise_with_prior(&mut scores, Some(lp[c]), false);
        cands.extend(
            mine.into_iter()
                .zip(scores)
                .map(|((p, v, _), s)| (c, p, v, s)),
        );
    }
    let mut scores: Vec<_> = cands.iter().map(|c| c.3).collect();
    normalise_log(&mut scores);
    let mut out: Vec<(StepCandidate, f64)> = cands
        .into_iter()
        .zip(scores)
        .map(|((cap, p, value, _), s)| {
            let c = StepCandidate {
                cap,
                operands: p.iter().map(|&i| ops[i].node).collect(),
                value,
                prob: s.exp(),
                node: None,
            };
            (c, s)
        })
        .collect();
    out.sort_by(|(a, _), (b, _)| b.prob.total_cmp(&a.prob).then(a.cap.cmp(&b.cap)));
    Ok(Found {
        found: out,
        work,
        spent,
        unexamined,
    })
}
