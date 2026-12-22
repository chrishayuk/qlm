//! A decision in two steps: first which of two branches the outcome comes from, then which outcome of that branch.
//!
//! The members are one branch, every other outcome is the other. Outcomes that take no part (`kept`) keep the row's
//! own values bit for bit. The mass the two branches hold in the row is what they share afterwards. Members are
//! weighed by the row and their scores; the others keep their proportions. Which read supplies the members, their
//! scores and the odds is not known here.
//!
//! The row's own odds with no scores give the row back, so a read that knows nothing can say so.
//!
//! A fixed branch retains its original mass. A learned choice redistributes
//! mass between branches. Both normalise members with the same weighted read.
use super::log_linear;
use super::SelectionError;

/// A fixed group has no correction for outsiders. A gate specifies
/// both the group's log mass and the shift for unprotected outsiders.
/// Gather in proposal order, normalise once, then write each outcome once.
fn distribute(
    mut row: Vec<f64>,
    members: &[(usize, f64)],
    gate: Option<(f64, f64, &[usize])>,
) -> Option<Vec<f64>> {
    let held: Vec<_> = members
        .iter()
        .map(|m| row.get(m.0).copied())
        .collect::<Option<_>>()?;
    let mass = match gate {
        None => qlm_wgraph::linalg::logsumexp(&held),
        Some((assigned, shift, kept)) => {
            // A gate moves the complement too. Its partition must be disjoint.
            let mut next = members.iter().peekable();
            for (i, x) in row.iter_mut().enumerate() {
                if next.next_if(|m| m.0 == i).is_some() {
                    if kept.contains(&i) {
                        return None;
                    }
                } else if !kept.contains(&i) {
                    *x += shift;
                }
            }
            if next.next().is_some() {
                return None;
            }
            assigned
        }
    };
    let terms = members.iter().map(|m| m.1).enumerate();
    let shares = log_linear(held, 1., 1., terms, |_, _| {})?;
    for (m, share) in members.iter().zip(shares) {
        row[m.0] = mass + share;
    }
    Some(row)
}

/// `base` with the total of `members` (outcome, log score) shared out among them in proportion to
/// `base(w) · exp(score)`. A member `base` rules out has no mass to share and is left out. With fewer than two
/// members the row is `base`. Every other outcome keeps its value bit for bit; the members' total is kept to the
/// rounding of one sum.
pub fn share_out(base: &[f64], members: &[(usize, f64)]) -> Result<Vec<f64>, SelectionError> {
    let mut seen = std::collections::BTreeSet::new();
    for &(outcome, _) in members {
        if !seen.insert(outcome) {
            return Err(SelectionError::Duplicate { outcome });
        }
    }
    let members: Vec<_> = members
        .iter()
        .copied()
        .filter(|m| base.get(m.0).is_some_and(|b| b.is_finite()))
        .collect();
    if members.len() < 2 {
        return Ok(base.to_vec());
    }
    distribute(base.to_vec(), &members, None).ok_or(SelectionError::NoMass)
}

/// The probability mass each branch holds in a row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Branches {
    pub members: f64,
    pub others: f64,
}

/// ln σ(x) and ln σ(-x), each exact where the other vanishes.
pub(crate) fn log_shares(odds: f64) -> (f64, f64) {
    let part = |x: f64| -((-x).exp().ln_1p());
    let share = |x: f64| if x < 0.0 { x + part(-x) } else { part(x) };
    (share(odds), share(-odds))
}

impl Branches {
    /// `members` and `kept` are ascending row ids with none in common.
    pub(crate) fn of(row: &[f64], members: &[usize], kept: &[usize]) -> Self {
        let mut out = Self {
            members: 0.0,
            others: 0.0,
        };
        for (i, x) in row.iter().enumerate() {
            if members.binary_search(&i).is_ok() {
                out.members += x.exp();
            } else if !kept.contains(&i) {
                out.others += x.exp();
            }
        }
        out
    }

    /// Whether there is a choice to make: with one branch empty, nothing moves between them.
    pub(crate) fn open(&self) -> bool {
        self.members > 0.0 && self.others > 0.0
    }

    /// The row's own log-odds of the member branch.
    pub(crate) fn odds(&self) -> f64 {
        self.members.ln() - self.others.ln()
    }

    /// The row after both steps. `members` pairs each member with its score; `odds` are the log-odds of their
    /// branch. A closed decision returns the row untouched.
    pub(crate) fn decide(
        &self,
        row: Vec<f64>,
        members: &[(usize, f64)],
        kept: &[usize],
        odds: f64,
    ) -> Option<Vec<f64>> {
        if !self.open() {
            return Some(row);
        }
        if !odds.is_finite() {
            return None;
        }
        let mass = (self.members + self.others).ln();
        let (member, other) = log_shares(odds);
        distribute(
            row,
            members,
            Some((mass + member, mass + other - self.others.ln(), kept)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row() -> Vec<f64> {
        [0.1, 0.2, 0.05, 0.25, 0.3, 0.1_f64].map(f64::ln).to_vec()
    }
    const KEPT: [usize; 2] = [4, 5];

    #[test]
    fn fixed_and_learned_mass_keep_member_odds_and_protected_outcomes() {
        let base = row();
        let scores = [(1, -0.25), (2, 0.125)];
        let fixed = share_out(&base, &scores).unwrap();
        let gated = Branches::of(&base, &[1, 2], &KEPT)
            .decide(base.clone(), &scores, &KEPT, 0.)
            .unwrap();
        let odds = base[1] - base[2] + scores[0].1 - scores[1].1;
        for (r, mass) in [(&fixed, 0.25), (&gated, 0.3)] {
            assert!((r[1] - r[2] - odds).abs() < 1e-14);
            assert!((r[1].exp() + r[2].exp() - mass).abs() < 1e-14);
            for i in KEPT {
                assert_eq!(r[i].to_bits(), base[i].to_bits())
            }
        }
        assert_eq!(fixed[0].to_bits(), base[0].to_bits());
        assert_eq!(share_out(&base, &[(1, 9.)]).unwrap(), base);
        assert!(matches!(
            share_out(&base, &[(1, 0.), (2, 0.), (1, 1.)]),
            Err(SelectionError::Duplicate { outcome: 1 })
        ));
        assert!(share_out(&base, &[(1, f64::NAN), (2, 1.)]).is_err());
    }

    #[test]
    fn malformed_branch_members_are_refused() {
        let b = Branches::of(&row(), &[0, 1], &[]);
        for ids in [[1, 0], [0, 0], [0, usize::MAX], [0, 2]] {
            assert!(b.decide(row(), &ids.map(|i| (i, 0.)), &[2], 0.).is_none());
        }
    }
    #[test]
    fn each_outcome_is_in_one_branch_or_in_none() {
        let b = Branches::of(&row(), &[1, 2], &KEPT);
        assert!((b.members - 0.25).abs() < 1e-15);
        assert!((b.others - 0.35).abs() < 1e-15);
        let scores = [(1, 0.0), (2, 1.0)];
        let out = b.decide(row(), &scores, &KEPT, 0.0).unwrap();
        for k in KEPT {
            assert_eq!(out[k].to_bits(), row()[k].to_bits());
        }
        // even odds: half of the shared 0.6 each
        let p: Vec<f64> = out.iter().map(|x| x.exp()).collect();
        assert!((p[1] + p[2] - 0.3).abs() < 1e-15);
        assert!((p[0] + p[3] - 0.3).abs() < 1e-15);
        assert!((p[3] / p[0] - 2.5).abs() < 1e-12);
        assert!((p[1] / p[2] - 4.0 / 1.0_f64.exp()).abs() < 1e-12);
    }

    #[test]
    fn the_rows_own_odds_and_no_scores_give_the_row_back() {
        let b = Branches::of(&row(), &[0, 3], &KEPT);
        let out = b.decide(row(), &[(0, 0.0), (3, 0.0)], &KEPT, b.odds());
        for (a, b) in out.unwrap().iter().zip(row()) {
            assert!((a - b).abs() < 1e-14);
        }
    }

    #[test]
    fn an_empty_branch_leaves_the_row_and_odds_without_a_value_are_refused() {
        let none = Branches::of(&row(), &[], &KEPT);
        assert_eq!(none.decide(row(), &[], &KEPT, 3.0).unwrap(), row());
        let all = Branches::of(&row(), &[0, 1, 2, 3], &KEPT);
        let scores = [(0, 1.0), (1, 0.0), (2, 0.0), (3, 0.0)];
        assert_eq!(all.decide(row(), &scores, &KEPT, 3.0).unwrap(), row());
        let b = Branches::of(&row(), &[1], &KEPT);
        assert!(b.decide(row(), &[(1, 0.0)], &KEPT, f64::NAN).is_none());
    }

    #[test]
    fn the_shares_add_up_far_from_even() {
        for odds in [-800.0, -40.0, -1.0, 0.0, 2.0, 40.0, 800.0] {
            let (a, b) = log_shares(odds);
            assert!(a <= 0.0 && b <= 0.0 && a.is_finite() && b.is_finite());
            assert!((a.exp() + b.exp() - 1.0).abs() < 1e-15);
            assert!((a - b - odds).abs() <= 1e-12 * odds.abs().max(1.0));
        }
    }
}
