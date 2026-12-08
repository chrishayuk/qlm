//! The hypotheses of effect acquisition, and the enumeration POLICY that orders them.
//!
//! Effect acquisition picks the FIRST consistent hypothesis in a fixed order, so the order is part of
//! the result: two orders can pick different (equally consistent) effects. The policy here is the one
//! MID-SEM-001's `acquire_effect` uses (its `all_terms()`), reproduced exactly; the parity test
//! (`tests/effect_acquire_parity.rs`) holds it to the reference.
//!
//! **Why not the term stage's enumerator** ([`crate::enumerate`]): that search keeps one term per tuple
//! of values (observational equivalence) and orders terms by its arena, so it never offers both
//! `n + x` and `x + n`, and its order among terms of one size is not the reference's. Here every term
//! is a separate hypothesis (no deduplication), because which of two equivalent terms is chosen
//! decides the effect's identity. The terms themselves are the term stage's ([`Term`] compiles to its
//! lowering), so only the order is specific.
//!
//! **The policy: linear terms.** A linear term is one in which every application has at least one leaf
//! argument. The leaves are the event's number, then the roles in role order. Terms are listed by size
//! (the number of applications), and within a size:
//! - size 0: the leaves;
//! - size 1: for each operator, for each left leaf, for each right leaf;
//! - size `k > 1`: first the terms with the smaller term on the LEFT (for each operator, for each term
//!   of size `k - 1` in this order, for each leaf), then those with it on the RIGHT (the same loops).
//!
//! Up to size 2 this is exactly SEM-001's list over `n, x, y` (`x`, `y`: roles 0 and 1). For arity 1 the
//! reference also lists terms over `y`, which never fit (it has no value); leaving them out keeps the
//! relative order of the others, and so the first consistent hypothesis.

use qlm_alu::AluOp;
use qlm_program::effect::Term;

/// One role's hypothesis.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Hypothesis {
    Keep,
    Unknown,
    Set(Term),
}

impl Hypothesis {
    /// Its size: the term's applications; 0 for `Keep` and `Unknown`.
    pub fn size(&self) -> usize {
        match self {
            Hypothesis::Set(t) => size(t),
            _ => 0,
        }
    }
}

/// The applications in a term.
pub fn size(t: &Term) -> usize {
    match t {
        Term::Apply(_, a, b) => 1 + size(a) + size(b),
        _ => 0,
    }
}

/// The linear terms over the number and `arity` roles with at most `max_size` applications, in the
/// policy's order; `None` if there would be more than `max_terms`.
pub fn linear_terms(
    ops: &[AluOp],
    arity: usize,
    max_size: usize,
    max_terms: usize,
) -> Option<Vec<Term>> {
    let leaves: Vec<Term> = std::iter::once(Term::Number)
        .chain((0..arity).map(Term::Role))
        .collect();
    // the count first, so nothing beyond the bound is built
    let (l, o) = (leaves.len(), ops.len());
    let mut total = l;
    let mut last = l;
    for k in 1..=max_size {
        last = if k == 1 {
            o.checked_mul(l)?.checked_mul(l)?
        } else {
            last.checked_mul(o)?.checked_mul(l)?.checked_mul(2)?
        };
        total = total.checked_add(last)?;
    }
    if total > max_terms {
        return None;
    }
    let app =
        |op: AluOp, a: &Term, b: &Term| Term::Apply(op, Box::new(a.clone()), Box::new(b.clone()));
    let mut out = leaves.clone();
    let mut previous: Vec<Term> = Vec::new();
    for k in 1..=max_size {
        let mut this = Vec::new();
        if k == 1 {
            for &op in ops {
                for a in &leaves {
                    for b in &leaves {
                        this.push(app(op, a, b));
                    }
                }
            }
        } else {
            for &op in ops {
                for t in &previous {
                    for leaf in &leaves {
                        this.push(app(op, t, leaf));
                    }
                }
            }
            for &op in ops {
                for t in &previous {
                    for leaf in &leaves {
                        this.push(app(op, leaf, t));
                    }
                }
            }
        }
        out.extend(this.iter().cloned());
        previous = this;
    }
    debug_assert_eq!(out.len(), total);
    Some(out)
}

/// One role's hypotheses for an update: `Keep`, `Unknown`, then the terms.
pub fn update_hypotheses(terms: &[Term]) -> Vec<Hypothesis> {
    [Hypothesis::Keep, Hypothesis::Unknown]
        .into_iter()
        .chain(terms.iter().cloned().map(Hypothesis::Set))
        .collect()
}

/// Every assignment of `arity` participants to the roles (a permutation), in lexicographic order
/// (role 0's participant first); `None` if there would be more than `max`.
pub fn orientations(arity: usize, max: usize) -> Option<Vec<Vec<usize>>> {
    let count = (1..=arity).try_fold(1usize, |a, k| a.checked_mul(k))?;
    if count > max {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    let mut p: Vec<usize> = (0..arity).collect();
    loop {
        out.push(p.clone());
        // the next permutation in lexicographic order
        let Some(i) = (1..p.len()).rev().find(|&i| p[i - 1] < p[i]) else {
            break;
        };
        let j = (i..p.len())
            .rev()
            .find(|&j| p[j] > p[i - 1])
            .expect("a larger element");
        p.swap(i - 1, j);
        p[i..].reverse();
    }
    Some(out)
}

/// The combinations of one hypothesis per role whose sizes sum to `total`, in lexicographic order of
/// their indices, given each hypothesis's size (`sizes`, in non-decreasing order). `visit` returns
/// `false` to stop; the result is whether every combination was visited.
pub fn combinations_of_size(
    sizes: &[usize],
    roles: usize,
    total: usize,
    visit: &mut impl FnMut(&[usize]) -> bool,
) -> bool {
    fn go(
        sizes: &[usize],
        roles: usize,
        left: usize,
        at: &mut Vec<usize>,
        visit: &mut impl FnMut(&[usize]) -> bool,
    ) -> bool {
        if at.len() == roles {
            return left != 0 || visit(at);
        }
        let last = at.len() + 1 == roles;
        for (h, &s) in sizes.iter().enumerate() {
            if s > left {
                break; // sizes do not decrease
            }
            if last && s != left {
                continue;
            }
            at.push(h);
            let more = go(sizes, roles, left - s, at, visit);
            at.pop();
            if !more {
                return false;
            }
        }
        true
    }
    debug_assert!(sizes.windows(2).all(|w| w[0] <= w[1]));
    go(sizes, roles, total, &mut Vec::with_capacity(roles), visit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reference_counts_and_first_terms() {
        let t = linear_terms(&[AluOp::Add, AluOp::Sub], 2, 2, 1000).unwrap();
        // 3 leaves, 2 * 9 of size 1, 2 * (2 * 18 * 3) of size 2
        assert_eq!(t.len(), 3 + 18 + 216);
        assert_eq!(t[0], Term::Number);
        assert_eq!(t[2], Term::Role(1));
        let app = |op, a, b| Term::Apply(op, Box::new(a), Box::new(b));
        assert_eq!(t[3], app(AluOp::Add, Term::Number, Term::Number));
        assert_eq!(t[4], app(AluOp::Add, Term::Number, Term::Role(0)));
        assert_eq!(t[12], app(AluOp::Sub, Term::Number, Term::Number));
        // first of size 2: (n + n) + n; the first with the term on the right comes after all 108 left ones
        let nn = app(AluOp::Add, Term::Number, Term::Number);
        assert_eq!(t[21], app(AluOp::Add, nn.clone(), Term::Number));
        assert_eq!(t[21 + 108], app(AluOp::Add, Term::Number, nn));
        assert!(linear_terms(&[AluOp::Add, AluOp::Sub], 2, 2, 236).is_none());
    }

    #[test]
    fn orientations_are_lexicographic_and_bounded() {
        assert_eq!(orientations(1, 1).unwrap(), vec![vec![0]]);
        assert_eq!(orientations(2, 2).unwrap(), vec![vec![0, 1], vec![1, 0]]);
        let o = orientations(3, 6).unwrap();
        assert_eq!(o[1], vec![0, 2, 1]);
        assert_eq!(o[5], vec![2, 1, 0]);
        assert!(orientations(3, 5).is_none());
    }

    #[test]
    fn combinations_come_by_size_then_index() {
        let sizes = [0, 0, 0, 1, 1];
        let mut seen = Vec::new();
        for total in 0..=2 {
            combinations_of_size(&sizes, 2, total, &mut |c| {
                seen.push(c.to_vec());
                true
            });
        }
        assert_eq!(seen.len(), 25);
        assert_eq!(seen[0], vec![0, 0]);
        assert_eq!(seen[8], vec![2, 2]);
        assert_eq!(seen[9], vec![0, 3]);
        assert_eq!(seen[24], vec![4, 4]);
    }
}
