//! A decision in two steps: first which of two branches the outcome comes from, then which outcome of that branch.
//!
//! The members are one branch, every other outcome is the other. Outcomes that take no part (`kept`) keep the row's
//! own values bit for bit. The mass the two branches hold in the row is what they share afterwards. Members are
//! weighed by the row and their scores; the others keep their proportions. Which read supplies the members, their
//! scores and the odds is not known here.
//!
//! The row's own odds with no scores give the row back, so a read that knows nothing can say so.
//!
//! **Why this is not [`super::Selection`].** That contract asks whether a proposal applies at all, and then adds the
//! proposal's mass to a scaled row, so one outcome can hold mass from both. Here every outcome is in one branch
//! only, and the odds always decide.
//!
//! **A second use to come.** The unknown row followed by its spellings has this same shape, a class and then a
//! member, with the row's own odds. It keeps its own arithmetic (`Reduction::LogMass`) for now.
//! **Deletion condition:** that arithmetic goes when spelling through [`Branches`] passes the zero-difference gate.
use super::Reduction;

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
        mut row: Vec<f64>,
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
        let shift = mass + other - self.others.ln();
        let mut next = members.iter().peekable();
        for (i, x) in row.iter_mut().enumerate() {
            if next.next_if(|m| m.0 == i).is_none() && !kept.contains(&i) {
                *x += shift;
            }
        }
        share_out(&mut row, members, mass + member)?;
        Some(row)
    }
}

/// The second step alone: `members`, each with its score, share a mass of `e^mass`, weighed by the row and their
/// scores. Every other outcome keeps its value bit for bit.
pub(crate) fn share_out(row: &mut [f64], members: &[(usize, f64)], mass: f64) -> Option<()> {
    let within = Reduction::LogScore.apply(
        members.iter().map(|m| row[m.0]).collect(),
        members.iter().map(|m| m.1).enumerate(),
        None,
    )?;
    for (m, share) in members.iter().zip(within) {
        row[m.0] = mass + share;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row() -> Vec<f64> {
        [0.1, 0.2, 0.05, 0.25, 0.3, 0.1_f64].map(f64::ln).to_vec()
    }
    const KEPT: [usize; 2] = [4, 5];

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
