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

use super::Selection;

impl Selection {
    /// Score one set of outcomes with log evidence. By default the
    /// set retains its mass. Supplying (log odds, protected outcomes)
    /// allocates the unprotected mass between the set and its complement.
    /// The complement keeps its relative odds. The partition and its
    /// mass always come from the same row as the evidence is applied to.
    pub fn redistribute(
        base: &[f64],
        scores: &[(usize, f64)],
        gate: Option<(f64, &[usize])>,
    ) -> Result<Vec<f64>, SelectionError> {
        let mut seen = std::collections::BTreeSet::new();
        let mut members = Vec::with_capacity(scores.len());
        let mut held = Vec::with_capacity(scores.len());
        let mut terms = Vec::with_capacity(scores.len());
        for &(i, score) in scores {
            if !seen.insert(i) {
                return Err(SelectionError::Duplicate { outcome: i });
            }
            if let Some((_, kept)) = gate {
                if i >= base.len() {
                    return Err(SelectionError::OutOfRow {
                        outcome: i,
                        width: base.len(),
                    });
                }
                if kept.contains(&i) || members.last().is_some_and(|&last| last > i) {
                    return Err(SelectionError::NoMass);
                }
            }
            if let Some(&x) = base.get(i).filter(|x| x.is_finite()) {
                members.push(i);
                held.push(x);
                terms.push(score);
            }
        }
        let mut row = base.to_vec();
        let mass = if let Some((odds, kept)) = gate {
            let partition = Branches::of(base, &members, kept);
            if !partition.open() {
                return Ok(row);
            }
            if !odds.is_finite() {
                return Err(SelectionError::Gate { gate: odds });
            }
            let total = (partition.members + partition.others).ln();
            let (inside, outside) = log_shares(odds);
            let shift = total + outside - partition.others.ln();
            let mut ids = members.iter().copied().peekable();
            for (i, x) in row.iter_mut().enumerate() {
                if ids.next_if_eq(&i).is_none() && !kept.contains(&i) {
                    *x += shift;
                }
            }
            total + inside
        } else {
            if members.len() < 2 {
                return Ok(row);
            }
            qlm_wgraph::linalg::logsumexp(&held)
        };
        let shares = log_linear(held, 1., 1., terms.into_iter().enumerate(), |_, _| {})
            .ok_or(SelectionError::NoMass)?;
        for (i, share) in members.into_iter().zip(shares) {
            row[i] = mass + share;
        }
        Ok(row)
    }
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
        let fixed = Selection::redistribute(&base, &scores, None).unwrap();
        let gated = Selection::redistribute(&base, &scores, Some((0., &KEPT))).unwrap();
        let odds = base[1] - base[2] + scores[0].1 - scores[1].1;
        for (r, mass) in [(&fixed, 0.25), (&gated, 0.3)] {
            assert!((r[1] - r[2] - odds).abs() < 1e-14);
            assert!((r[1].exp() + r[2].exp() - mass).abs() < 1e-14);
            for i in KEPT {
                assert_eq!(r[i].to_bits(), base[i].to_bits())
            }
        }
        assert_eq!(fixed[0].to_bits(), base[0].to_bits());
        assert_eq!(
            Selection::redistribute(&base, &[(1, 9.)], None).unwrap(),
            base
        );
        assert!(matches!(
            Selection::redistribute(&base, &[(1, 0.), (2, 0.), (1, 1.)], None),
            Err(SelectionError::Duplicate { outcome: 1 })
        ));
        assert!(Selection::redistribute(&base, &[(1, f64::NAN), (2, 1.)], None).is_err());
    }

    #[test]
    fn malformed_branch_members_are_refused() {
        for ids in [[1, 0], [0, 0], [0, usize::MAX], [0, 2]] {
            assert!(
                Selection::redistribute(&row(), &ids.map(|i| (i, 0.)), Some((0., &[2]))).is_err()
            );
        }
    }
    #[test]
    fn each_outcome_is_in_one_branch_or_in_none() {
        let b = Branches::of(&row(), &[1, 2], &KEPT);
        assert!((b.members - 0.25).abs() < 1e-15);
        assert!((b.others - 0.35).abs() < 1e-15);
        let scores = [(1, 0.0), (2, 1.0)];
        let out = Selection::redistribute(&row(), &scores, Some((0., &KEPT))).unwrap();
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
        let out = Selection::redistribute(&row(), &[(0, 0.), (3, 0.)], Some((b.odds(), &KEPT)));
        for (a, b) in out.unwrap().iter().zip(row()) {
            assert!((a - b).abs() < 1e-14);
        }
    }

    #[test]
    fn an_empty_branch_leaves_the_row_and_odds_without_a_value_are_refused() {
        assert_eq!(
            Selection::redistribute(&row(), &[], Some((3., &KEPT))).unwrap(),
            row()
        );
        let scores = [(0, 1.0), (1, 0.0), (2, 0.0), (3, 0.0)];
        assert_eq!(
            Selection::redistribute(&row(), &scores, Some((3., &KEPT))).unwrap(),
            row()
        );
        assert!(Selection::redistribute(&row(), &[(1, 0.)], Some((f64::NAN, &KEPT))).is_err());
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
