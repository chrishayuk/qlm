//! The candidates of one invocation step: filter by arity, domain and definedness, bind, execute, score. The one
//! implementation, used by the cycle's invoke transform (`crate::cycle::InvokeTransform`).

use super::bind::BindTable;
use super::step::{Bindings, CheckedOffer, Operand};
use crate::cycle::selection::{normalise_log, normalise_with_prior};
use crate::cycle::LimitError;
use crate::state::NodeId;
use qlm_alu::{Alu, Value};

/// The enumeration's bounds (see [`crate::cycle::InvokeBounds`]).
pub(crate) struct Enumerate {
    pub top_caps: usize,
    pub max_bindings: usize,
    pub bindings: Bindings,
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

/// One capability bound to operands on which it is defined.
pub(crate) struct Candidate {
    /// Index into the offered capabilities.
    pub cap: usize,
    /// The operand nodes bound to its slots, in slot order.
    pub operands: Vec<NodeId>,
    /// Its log-probability among the step's candidates.
    pub log_prob: f64,
}

/// What [`candidates`] found, and the work it did.
pub(crate) struct Found {
    pub found: Vec<Candidate>,
    /// Steps the definedness executions used.
    pub work: u64,
    /// `allowance` ran out: enumeration stopped early, `found` is incomplete.
    pub spent: bool,
    /// Eligible capabilities (arity met, score above −∞) past `top_caps`, never examined.
    pub unexamined: usize,
}

/// The defined candidates, most probable first (ties: capability index, then binding order), their probabilities
/// normalised over them. `values[i]` is `ops[i]`'s value; `address[i]` scores `caps[i]`
/// (−∞ masks it). The caller has checked the address, the operands and the capabilities. Every execution is
/// charged against `e.allowance`; when it runs out, enumeration stops and the result says so.
pub(crate) fn candidates(
    caps: &[CheckedOffer<'_>],
    address: &[f64],
    bind: &BindTable,
    ops: &[Operand],
    values: &[Value],
    e: &Enumerate,
    alu: &Alu,
) -> Result<Found, LimitError> {
    let (mut work, mut spent) = (0u64, false);
    let lp = address;
    let mut order: Vec<usize> = (0..caps.len()).collect();
    order.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]).then(a.cmp(&b)));
    // (cap, binding, log P(cap) + log P(binding | cap))
    let mut cands: Vec<(usize, Vec<usize>, f64)> = Vec::new();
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
        let mut mine: Vec<(Vec<usize>, f64)> = Vec::new();
        for p in perms {
            let args: Vec<Value> = p.iter().map(|&i| values[i].clone()).collect();
            let left = e.allowance - work;
            let cap = caps[c].capability();
            let (v, bound, used) = cap.as_value(cap.apply_outcome(&args, alu, left), left);
            work += used.min(left);
            if bound && left < cap.work {
                spent = true;
                break;
            }
            if v.is_none() {
                continue;
            }
            let per: Vec<&[String]> = p.iter().map(|&i| ops[i].feats.as_slice()).collect();
            let s = bind.score(c, &per);
            if s == f64::NEG_INFINITY {
                continue; // the binding table excludes it
            }
            mine.push((p, s));
        }
        if spent {
            break;
        }
        if mine.is_empty() {
            continue; // the state admits no binding: not proposed
        }
        taken += 1;
        let mut scores: Vec<_> = mine.iter().map(|m| m.1).collect();
        normalise_with_prior(&mut scores, Some(lp[c]), false);
        cands.extend(mine.into_iter().zip(scores).map(|((p, _), s)| (c, p, s)));
    }
    let mut scores: Vec<_> = cands.iter().map(|c| c.2).collect();
    normalise_log(&mut scores);
    let mut out: Vec<Candidate> = (cands.into_iter().zip(scores))
        .map(|((cap, p, _), log_prob)| Candidate {
            cap,
            operands: p.iter().map(|&i| ops[i].node).collect(),
            log_prob,
        })
        .collect();
    out.sort_by(|a, b| (b.log_prob.exp().total_cmp(&a.log_prob.exp())).then(a.cap.cmp(&b.cap)));
    Ok(Found {
        found: out,
        work,
        spent,
        unexamined,
    })
}
