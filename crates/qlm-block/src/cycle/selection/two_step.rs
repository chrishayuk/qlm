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
use super::SelectionError;

use super::Selection;
use qlm_wgraph::linalg::LogTotal;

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
        let (odds, kept) = gate.unzip();
        Self::partition(Self::support(base, scores.iter().copied(), kept)?, odds)
    }

    /// Capture one ordered support on this exact row. Without a complement
    /// all outcomes outside the support are protected. Otherwise only the
    /// specified ids are protected, including when that list is empty.
    pub(crate) fn support<'a>(
        base: &'a [f64],
        scores: impl Iterator<Item = (usize, f64)>,
        kept: Option<&[usize]>,
    ) -> Result<Partition<'a>, SelectionError> {
        let mut seen = std::collections::BTreeSet::new();
        let mut offers = Vec::with_capacity(scores.size_hint().0.min(base.len()));
        for (i, score) in scores {
            if !seen.insert(i) {
                return Err(SelectionError::Duplicate { outcome: i });
            }
            if let Some(ids) = &kept {
                if i >= base.len() {
                    return Err(SelectionError::OutOfRow {
                        outcome: i,
                        width: base.len(),
                    });
                }
                if ids.contains(&i) || offers.last().is_some_and(|&(last, _)| last > i) {
                    return Err(SelectionError::NoMass);
                }
            }
            if base.get(i).is_some_and(|x| x.is_finite()) {
                offers.push((i, score));
            }
        }
        let mut branches = Branches::default();
        if let Some(ids) = &kept {
            let mut members = offers.iter().map(|p| p.0).peekable();
            for (i, x) in base.iter().enumerate() {
                if members.next_if_eq(&i).is_some() {
                    branches.members += x.exp();
                } else if !ids.contains(&i) {
                    branches.others += x.exp();
                }
            }
        }
        Ok(Partition {
            base,
            offers,
            branches,
            kept: kept.map(<[_]>::to_vec),
        })
    }

    /// Consume the support once and apply it only to its original row.
    pub(crate) fn partition(
        support: Partition<'_>,
        odds: Option<f64>,
    ) -> Result<Vec<f64>, SelectionError> {
        // Without an addressed complement there is nowhere to apply
        // supplied odds, even for zero or one offer.
        if support.kept.is_none() && odds.is_some() {
            return Err(SelectionError::NoMass);
        }
        let mut row = support.base.to_vec();
        // A singleton cannot move without a competing recipient. This
        // admission check precedes both gate validation and normalisation.
        if support.choices() < 2 {
            return Ok(row);
        }
        if support.kept.is_some() && odds.is_none() {
            return Err(SelectionError::NoMass);
        }
        let Partition {
            offers,
            branches,
            kept,
            ..
        } = support;
        let allocation = odds
            .map(|gate| {
                if !gate.is_finite() {
                    return Err(SelectionError::Gate { gate });
                }
                Ok(branches.allocate(gate))
            })
            .transpose()?;
        if let Some((ids, split)) = kept.zip(allocation.as_ref()) {
            let shift = split.outside - branches.others.ln();
            let mut members = offers.iter().map(|p| p.0).peekable();
            for (i, x) in row.iter_mut().enumerate() {
                if members.next_if_eq(&i).is_none() && !ids.contains(&i) {
                    *x += shift;
                }
            }
        }
        let offers = offers.iter().map(|&(i, x)| (i, 0, x));
        settle(
            &mut row,
            &mut [LogTotal::default(); 2],
            offers,
            Order::Share(allocation.map(|a| a.inside)),
        )?;
        Ok(row)
    }

    /// All classes retain their mass. Each outcome occurs exactly once.
    pub(crate) fn within_classes(
        row: &mut [f64],
        classes: &crate::correct::Classes,
        g: &[f64],
        b: f64,
    ) {
        let offers = g
            .iter()
            .enumerate()
            .map(|(i, &x)| (i, classes.of(i), b * x));
        let mut groups = vec![LogTotal::default(); 2 * classes.count()];
        settle(row, &mut groups, offers, Order::Shift)
            .expect("a shift leaves classes without mass untouched");
    }
}

// The two equivalent expressions round differently. Checkpoints fix
// their operation order, including for singletons and masked outcomes.
#[derive(Clone, Copy)]
enum Order {
    Share(Option<f64>), // total + ((base + evidence) - log Z)
    Shift,              // base + (evidence + (total - log Z))
}

/// Both mass policies use the same partition of the same addressed
/// outcomes. Even and odd indices hold its original and raised totals.
/// No per-word table or sorting is needed for a dense partition.
fn settle(
    row: &mut [f64],
    groups: &mut [LogTotal],
    offers: impl Iterator<Item = (usize, usize, f64)> + Clone,
    order: Order,
) -> Result<(), SelectionError> {
    let pairs = offers
        .clone()
        .flat_map(|(i, c, x)| [(2 * c, row[i]), (2 * c + 1, row[i] + x)]);
    LogTotal::reduce(groups, pairs).ok_or(SelectionError::NoMass)?;
    if matches!(order, Order::Share(_)) && !groups[1].value().is_finite() {
        return Err(SelectionError::NoMass);
    }
    for (i, c, x) in offers {
        let original = groups[2 * c].value();
        if original > f64::NEG_INFINITY {
            let z = groups[2 * c + 1].value();
            row[i] = match order {
                Order::Share(mass) => mass.unwrap_or(original) + ((row[i] + x) - z),
                Order::Shift => row[i] + (x + (original - z)),
            };
        }
    }
    Ok(())
}

/// Immutable ordered evidence and the row it addresses.
pub(crate) struct Partition<'a> {
    base: &'a [f64],
    offers: Vec<(usize, f64)>,
    branches: Branches,
    kept: Option<Vec<usize>>,
}

impl Partition<'_> {
    /// Count addressed outcomes plus the complement when it participates.
    /// A two-sided transfer requires positive linear mass on both sides.
    /// Within one set even log weights below linear underflow remain valid.
    fn choices(&self) -> usize {
        if self.kept.is_some() && !self.branches.transferable() {
            return 0;
        }
        self.offers.len() + usize::from(self.kept.is_some())
    }

    pub(crate) fn scores(&self) -> &[(usize, f64)] {
        &self.offers
    }
    pub(crate) fn branches(&self) -> Branches {
        self.branches
    }
}

/// Sufficient statistics retained for reweighting during fitting.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Branches {
    members: f64,
    others: f64,
}

struct Allocation {
    inside: f64,
    outside: f64,
    probability: f64,
}

/// ln σ(x) and ln σ(-x), each exact where the other vanishes.
pub(crate) fn log_shares(odds: f64) -> (f64, f64) {
    let part = |x: f64| -((-x).exp().ln_1p());
    let share = |x: f64| if x < 0.0 { x + part(-x) } else { part(x) };
    (share(odds), share(-odds))
}

impl Branches {
    fn transferable(self) -> bool {
        self.members > 0. && self.others > 0.
    }
    pub(crate) fn native_odds(self) -> Option<f64> {
        self.transferable()
            .then(|| self.members.ln() - self.others.ln())
    }

    fn allocate(self, odds: f64) -> Allocation {
        let (inside, outside) = log_shares(odds);
        let total = self.members + self.others;
        Allocation {
            inside: total.ln() + inside,
            outside: total.ln() + outside,
            // Calibration historically multiplies probabilities in linear space.
            probability: total * inside.exp(),
        }
    }

    pub(crate) fn probability(self, odds: Option<f64>) -> f64 {
        odds.map_or(self.members, |x| self.allocate(x).probability)
    }

    /// Score a single observation with exactly the allocation used for
    /// prediction. Preserve the fit's left-to-right arithmetic and lazy
    /// evaluation of the conditional score and normaliser on a hit.
    pub(crate) fn observed(self, odds: f64, target: f64, member: Option<(f64, f64)>) -> f64 {
        let split = self.allocate(odds);
        match member {
            Some((score, total)) => split.inside + target + score - total.ln(),
            None => split.outside + target - self.others.ln(),
        }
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
    fn ordered_partitions_reproduce_both_old_formulas_exactly() {
        fn old_z(row: &[f64]) -> f64 {
            let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            m + row.iter().map(|s| (s - m).exp()).sum::<f64>().ln()
        }
        let mut different = false;
        for n in [2, 3, 7, 47, 127] {
            let base: Vec<_> = (0..n).map(|i| -0.13 - (i * i) as f64 * 0.7).collect();
            let scores: Vec<_> = (0..n).map(|i| (i, (i as f64).cos())).collect();
            let new: Vec<_> = scores.iter().map(|&(i, x)| base[i] + x).collect();
            let share = Selection::redistribute(&base, &scores, None).unwrap();
            let (p, q) = (old_z(&base), old_z(&new));
            for i in 0..n {
                assert_eq!(share[i].to_bits(), (p + (new[i] - q)).to_bits());
                different |= share[i].to_bits() != (base[i] + (scores[i].1 + (p - q))).to_bits();
            }
            let mut row = base.clone();
            let ids: Vec<_> = (0..n).map(|i| (i % 5) as u32).collect();
            let classes = crate::correct::Classes::new(ids, 6).unwrap();
            let terms: Vec<_> = scores.iter().map(|s| s.1).collect();
            Selection::within_classes(&mut row, &classes, &terms, 1.);
            for i in 0..n {
                let z = |v: &[f64]| old_z(&(i % 5..n).step_by(5).map(|j| v[j]).collect::<Vec<_>>());
                assert_eq!(
                    row[i].to_bits(),
                    (base[i] + (terms[i] + (z(&base) - z(&new)))).to_bits()
                );
            }
        }
        assert!(different);
    }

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
        let b = Selection::support(&row(), [(1, 0.), (2, 1.)].into_iter(), Some(&KEPT))
            .unwrap()
            .branches;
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
        let b = Selection::support(&row(), [(0, 0.), (3, 0.)].into_iter(), Some(&KEPT))
            .unwrap()
            .branches;
        let out = Selection::redistribute(
            &row(),
            &[(0, 0.), (3, 0.)],
            Some((b.native_odds().unwrap(), &KEPT)),
        );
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
    fn fit_and_prediction_assign_the_same_mass_with_their_original_rounding() {
        let base = row();
        let scores = [(1, -0.125), (2, 0.7)];
        for odds in [-800., -1.2, 0., 2., 800.] {
            let p = Selection::support(&base, scores.into_iter(), Some(&KEPT)).unwrap();
            let b = p.branches;
            let out = Selection::partition(p, Some(odds)).unwrap();
            let (inside, outside) = log_shares(odds);
            let members = base[1].exp() + base[2].exp();
            let others = base[0].exp() + base[3].exp();
            let mass = members + others;
            let z: f64 = scores.iter().map(|&(i, x)| base[i].exp() * x.exp()).sum();
            assert_eq!(
                b.probability(Some(odds)).to_bits(),
                (mass * inside.exp()).to_bits()
            );
            assert_eq!(b.probability(None).to_bits(), members.to_bits());
            for i in 0..4 {
                let member = scores.iter().find(|p| p.0 == i).map(|p| (p.1, z));
                let expected = match member {
                    Some((x, _)) => mass.ln() + inside + base[i] + x - z.ln(),
                    None => mass.ln() + outside + base[i] - others.ln(),
                };
                assert_eq!(
                    b.observed(odds, base[i], member).to_bits(),
                    expected.to_bits()
                );
                assert!((out[i] - expected).abs() < 2e-13);
            }
        }
    }

    #[test]
    fn protection_and_empty_mass_precede_gate_validation() {
        let base = [-800.0, -801.0, 0.0];
        let scores = [(0, 0.5), (1, -0.5)];
        let p = Selection::support(&base, scores.into_iter(), Some(&[])).unwrap();
        assert_eq!(p.branches.native_odds(), None);
        assert_eq!(Selection::partition(p, Some(f64::NAN)).unwrap(), base);
        let fixed = Selection::redistribute(&base, &scores, None).unwrap();
        assert_ne!(fixed[0], base[0]); // log space still distinguishes these members
        assert_eq!(fixed[2].to_bits(), base[2].to_bits());
    }

    #[test]
    fn admission_counts_the_complement_only_when_it_can_receive_mass() {
        let base = row();
        let support = |kept| Selection::support(&base, [(1, 1.)].into_iter(), kept).unwrap();
        assert_eq!(support(None).choices(), 1);
        for n in 0..=1 {
            let fixed = Selection::support(&base, [(1, 1.)].into_iter().take(n), None).unwrap();
            assert_eq!(
                Selection::partition(fixed, Some(0.)),
                Err(SelectionError::NoMass)
            );
        }
        assert_eq!(support(Some(&KEPT)).choices(), 2);
        assert_eq!(support(Some(&[0, 2, 3, 4, 5])).choices(), 0);
        assert_eq!(Selection::partition(support(None), None).unwrap(), base);
        assert_ne!(
            Selection::partition(support(Some(&KEPT)), Some(0.)).unwrap(),
            base
        );
        assert_eq!(
            Selection::partition(support(Some(&KEPT)), None),
            Err(SelectionError::NoMass)
        );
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
