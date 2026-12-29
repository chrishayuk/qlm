//! Reduce a read's ordered terms to one weight per outcome. Each read
//! supplies its addressed contributions. The policy states their units and
//! the original arithmetic order. No branch depends on the producing read.
use crate::maths::{logsumexp, Total};
use crate::mix::{log_add_exp, Floor};

use super::{ReadProposal, Selection};

/// Pool before applying a gate only when the model assigns mass to
/// outcomes. Witnesses stay with the caller. The vector fixes first-seen
/// order independent of hash iteration. Numeric rows subsequently sort by id.
#[derive(Debug)]
pub(crate) struct OutcomeMass<K> {
    positions: std::collections::HashMap<K, usize>,
    terms: Vec<(K, f64)>,
}

impl<K: Copy + std::hash::Hash + Eq> OutcomeMass<K> {
    pub(crate) fn new() -> Self {
        Self {
            positions: Default::default(),
            terms: Vec::new(),
        }
    }

    pub(crate) fn add(&mut self, key: K, mass: f64) {
        let index = *self.positions.entry(key).or_insert_with(|| {
            self.terms.push((key, 0.));
            self.terms.len() - 1
        });
        self.terms[index].1 += mass;
    }

    pub(crate) fn into_terms(self) -> Vec<(K, f64)> {
        self.terms
    }
}

#[test]
fn pool_in_visit_order_and_emit_in_first_seen_order() {
    let mut mass = OutcomeMass::new();
    for (id, w) in [(8, 1.), (2, 0.), (8, 1e-16), (8, 1e-16), (2, 0.75)] {
        mass.add(id, w);
    }
    assert_eq!(mass.into_terms(), vec![(8, 1.), (2, 0.75)]);
}

impl Selection {
    pub(crate) fn apply_ordered<W: IntoIterator<Item = (usize, f64)>>(
        &self,
        mut row: Vec<f64>,
        base_weight: f64,
        proposal: ReadProposal<W>,
        order: Reduction,
        record: impl FnMut(usize, f64, f64),
    ) -> Option<Vec<f64>> {
        if !base_weight.is_finite()
            || !matches!(
                order,
                Reduction::LogScore | Reduction::RunningLogScore | Reduction::Mass
            )
            || (matches!(order, Reduction::Mass) && base_weight != 1.)
            || (!matches!(order, Reduction::Mass) && matches!(self.floor, Floor::Add(_)))
        {
            return None;
        }
        let ReadProposal {
            gate,
            weights,
            scale,
        } = proposal;
        let mut terms = weights.into_iter().peekable();
        if !self.admits(gate, || terms.peek().is_none()) {
            return Some(row);
        }
        if matches!(order, Reduction::Mass) {
            for x in &mut row {
                *x = (1. - gate) * x.exp();
            }
        } else if self.floor != Floor::None || base_weight != 1. {
            for x in &mut row {
                *x = match self.floor {
                    Floor::None => *x,
                    Floor::Max(f) => x.max(f),
                    Floor::Add(_) => unreachable!("checked probability floor"),
                } * base_weight;
            }
        }
        order.add_terms(&mut row, terms.map(|(i, x)| (i, scale.of(gate, x))), record)?;
        order.finish(row, self.floor)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Reduction {
    /// Add probability masses, floor once after all contributions, then log.
    Mass,
    /// Add log-score contributions and subtract log Z.
    LogScore,
    /// As LogScore, with a left-to-right log-add normaliser.
    RunningLogScore,
    /// Combine alternative log masses by log-add and subtract log Z.
    LogMass,
    /// Exponentiate relative to the best score and divide by the pairwise sum.
    PairwiseProbability,
    /// exp(score - log Z), preserving the reporting arithmetic.
    Probability,
}

/// Normalise in the original summation order. Use the caller's existing
/// non-finite contract: checked reductions refuse a missing normaliser,
/// while full-logit callers subtract it even on malformed input.
pub(crate) fn normalise_log(row: &mut [f64]) {
    normalise_with_prior(row, None, false);
}

/// A conditional row has its own partition function. Add the parent log
/// probability *before* subtracting that partition to preserve rounding.
/// Masked rows with no finite partition may be left untouched by the caller.
pub(crate) fn normalise_with_prior(row: &mut [f64], prior: Option<f64>, keep_masked: bool) {
    let z = logsumexp(row);
    if z.is_finite() || !keep_masked {
        subtract(row, z, prior);
    }
}

pub(crate) fn normalise_masked(row: &mut [f64]) {
    normalise_with_prior(row, None, true);
}

fn subtract(row: &mut [f64], z: f64, prior: Option<f64>) {
    for x in row {
        *x = prior.map_or(*x, |p| p + *x) - z;
    }
}

/// An ordered dense contribution to an unfinished row.
pub(crate) fn add_dense(row: &mut [f64], values: &[f64], strength: f64) {
    let terms = values
        .iter()
        .take(row.len())
        .enumerate()
        .map(|(i, &x)| (i, strength * x));
    Reduction::LogScore
        .accumulate(row, terms, |_, _| {})
        .expect("bounded enumeration");
}

impl Reduction {
    /// Accumulate in proposal order, leaving the normalisation boundary
    /// to the caller. A repeated id sees the subtotal of its predecessors.
    /// On a bad id the caller must discard the partially updated buffer.
    pub(crate) fn accumulate(
        self,
        row: &mut [f64],
        terms: impl IntoIterator<Item = (usize, f64)>,
        mut record: impl FnMut(f64, f64),
    ) -> Option<()> {
        self.add_terms(row, terms, |_, x, y| record(x, y))
    }

    fn add_terms(
        self,
        row: &mut [f64],
        terms: impl IntoIterator<Item = (usize, f64)>,
        mut record: impl FnMut(usize, f64, f64),
    ) -> Option<()> {
        for (i, x) in terms {
            let slot = row.get_mut(i)?;
            record(i, *slot, x);
            match self {
                Self::LogMass => *slot = log_add_exp(*slot, x),
                _ => *slot += x,
            }
        }
        Some(())
    }

    /// The caller has checked the row dimensions and outcome ids. A
    /// mask can rule out an outcome after contributions, before normalisation.
    pub(crate) fn apply(
        self,
        row: Vec<f64>,
        terms: impl IntoIterator<Item = (usize, f64)>,
        exclude: Option<usize>,
    ) -> Option<Vec<f64>> {
        self.recorded(row, terms, exclude, |_, _| {})
    }
    pub(crate) fn recorded(
        self,
        mut row: Vec<f64>,
        terms: impl IntoIterator<Item = (usize, f64)>,
        exclude: Option<usize>,
        record: impl FnMut(f64, f64),
    ) -> Option<Vec<f64>> {
        self.accumulate(&mut row, terms, record)?;
        if let Some(i) = exclude {
            *row.get_mut(i)? = f64::NEG_INFINITY;
        }
        self.finish(row, Floor::None)
    }

    fn finish(self, mut row: Vec<f64>, floor: Floor) -> Option<Vec<f64>> {
        match self {
            Self::Mass => {
                for x in &mut row {
                    *x = match floor {
                        Floor::None => x.ln(),
                        Floor::Max(v) => x.max(v).ln(),
                        Floor::Add(v) => (*x + v).ln(),
                    };
                }
            }
            Self::PairwiseProbability => {
                // no mass to share is no distribution (never a row of NaN)
                let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if row.iter().any(|x| x.is_nan()) || !(m.is_finite() || row.is_empty()) {
                    return None;
                }
                row.iter_mut().for_each(|x| *x = (*x - m).exp());
                let total = Total::Pairwise.sum(&row);
                row.iter_mut().for_each(|x| *x /= total);
            }
            _ => {
                let z = match self {
                    Self::RunningLogScore => row.iter().copied().reduce(log_add_exp)?,
                    _ => logsumexp(&row),
                };
                // alternatives with no mass (or an infinite one) are no distribution, for every reduction; no
                // alternatives is the empty one
                if !z.is_finite() && !row.is_empty() {
                    return None;
                }
                subtract(&mut row, z, None);
                if matches!(self, Self::Probability) {
                    row.iter_mut().for_each(|x| *x = x.exp());
                }
            }
        }
        Some(row)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Empty, Opens};
    use super::*;
    #[test]
    fn a_pairwise_distribution_is_its_formula_and_refuses_rather_than_inventing_mass() {
        const NEG: f64 = f64::NEG_INFINITY;
        let of = |row: &[f64]| Reduction::PairwiseProbability.apply(row.to_vec(), [], None);
        assert_eq!(of(&[]), Some(vec![]));
        for none in [[NEG, NEG], [0.0, f64::INFINITY], [0.0, f64::NAN]] {
            assert_eq!(of(&none), None);
        }
        assert_eq!(of(&[NEG, 0.0]), Some(vec![0.0, 1.0]));
        // more terms than one block of the pairwise sum, whose order is part of the result
        let z: Vec<f64> = (0..300).map(|i| (f64::from(i) * 0.7).sin() * 9.0).collect();
        let m = z.iter().copied().fold(NEG, f64::max);
        let e: Vec<f64> = z.iter().map(|x| (x - m).exp()).collect();
        let total = crate::maths::pairwise_sum(&e);
        let want: Vec<f64> = e.iter().map(|w| w / total).collect();
        assert_eq!(of(&z), Some(want));
    }
    #[test]
    fn conditional_scores_preserve_rounding_masks_and_subtotals() {
        let mut raw = [-0.3, -2.7, -1.5];
        let z = logsumexp(&raw);
        let expected = raw.map(|s| (-0.7 + s - z).to_bits());
        normalise_with_prior(&mut raw, Some(-0.7), false);
        assert_eq!(raw.map(f64::to_bits), expected);
        let mut masked = [f64::NEG_INFINITY; 3];
        normalise_masked(&mut masked);
        assert_eq!(masked, [f64::NEG_INFINITY; 3]);
        let mut trace = vec![];
        Reduction::LogScore
            .accumulate(&mut [0., 4.], [(1, 2.), (0, 3.), (1, 1.)], |x, y| {
                trace.push((x, y))
            })
            .unwrap();
        assert_eq!(trace, [(4., 2.), (0., 3.), (6., 1.)]);
    }
    #[test]
    fn log_linear_handles_sparse_terms_and_refuses_invalid_rows() {
        let mut trace = vec![];
        let propose =
            |gate, weights| ReadProposal::ordered(gate, weights, super::super::Scale::Gate);
        let p = propose(0.5, [(0, 3.), (0, 1.)]).unwrap();
        let row = Opens::Always
            .selection(Empty::Scale)
            .apply_ordered(vec![1., 2.], 2., p, Reduction::LogScore, |_, x, y| {
                trace.push((x, y))
            })
            .unwrap();
        assert_eq!(trace, [(2., 1.5), (3.5, 0.5)]);
        assert_eq!(row[0].to_bits(), row[1].to_bits());
        assert!(Opens::Always
            .selection(Empty::Scale)
            .apply_ordered(
                vec![1.],
                1.,
                propose(1., [(1, 2.), (0, 1.)]).unwrap(),
                Reduction::LogScore,
                |_, _, _| {}
            )
            .is_none());
        assert!(propose(f64::INFINITY, [(0, 1.); 2]).is_err());
    }
    #[test]
    fn a_closed_offer_consumes_no_terms_and_the_floor_cannot_change_the_parent() {
        let base = vec![-10., -0.];
        let policy = Selection {
            floor: Floor::Max(-2.),
            ..Opens::Above(0.).selection(Empty::Skip)
        };
        let never = std::iter::from_fn(|| panic!("closed offer was read"));
        let proposal = ReadProposal::ordered(0., never, super::super::Scale::Gate).unwrap();
        let out = policy
            .apply_ordered(
                base.clone(),
                1.5,
                proposal,
                Reduction::LogScore,
                |_, _, _| panic!("closed offer was recorded"),
            )
            .unwrap();
        assert_eq!(
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            base.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let empty = ReadProposal::ordered(1., [], super::super::Scale::Gate).unwrap();
        assert_eq!(
            policy
                .apply_ordered(base.clone(), 1.5, empty, Reduction::LogScore, |_, _, _| {})
                .unwrap(),
            base
        );
        let offer = ReadProposal::ordered(1., [(0, 1.)], super::super::Scale::Gate).unwrap();
        assert!(policy
            .apply_ordered(base.clone(), 2., offer, Reduction::Mass, |_, _, _| {})
            .is_none());
        for wrong in [Reduction::LogMass, Reduction::Probability] {
            let offer = ReadProposal::ordered(1., [(0, 1.)], super::super::Scale::Gate).unwrap();
            assert!(policy
                .apply_ordered(base.clone(), 1., offer, wrong, |_, _, _| {})
                .is_none());
        }
    }

    #[test]
    fn repeated_contributions_and_masking() {
        let lp = Reduction::Mass
            .apply(vec![0.25, 0.25], [(0, 0.25), (0, 0.25)], None)
            .unwrap();
        assert_eq!(lp, vec![0.75_f64.ln(), 0.25_f64.ln()]);
        let single = Reduction::LogMass
            .apply(vec![0., 0.], [(0, 0.)], Some(0))
            .unwrap();
        assert_eq!(single, vec![f64::NEG_INFINITY, 0.]);
        assert!(Reduction::LogMass.apply(vec![0.], [], Some(0)).is_none());
        assert!(Reduction::LogScore
            .apply(vec![f64::NEG_INFINITY], [], None)
            .is_none());
    }
    #[test]
    fn coincident_emissions_retain_ordered_terms_for_attribution() {
        // Positions in the input identify distinct witnesses, even for the same id.
        let terms = [(0, 0.05_f64), (0, 0.21), (1, 0.66), (0, 0.08)];
        let mut contributions = Vec::new();
        let lp = Reduction::LogMass
            .recorded(
                vec![f64::NEG_INFINITY; 2],
                terms.map(|(id, mass)| (id, mass.ln())),
                None,
                |_, term| contributions.push(term),
            )
            .unwrap();
        assert_eq!(contributions, terms.map(|(_, mass)| mass.ln()));
        assert!((lp[0].exp() - 0.34).abs() < 1e-15);
        assert!((lp[1].exp() - 0.66).abs() < 1e-15);
        for (i, share) in [(0, 5.), (1, 21.), (3, 8.)] {
            assert!(((contributions[i] - lp[0]).exp() - share / 34.).abs() < 1e-15);
        }
    }

    #[test]
    fn summation_order_is_explicit() {
        use crate::maths::pairwise_sum;
        let s: Vec<f64> = vec![-200., 0.23, 9., -2., 0.01, 0.5, 4., -199., 1.];
        let e: Vec<f64> = s.iter().map(|&v| (v - 9.).exp()).collect();
        let z = pairwise_sum(&e);
        let p = Reduction::PairwiseProbability
            .apply(s.clone(), [], None)
            .unwrap();
        assert_eq!(p, e.iter().map(|v| v / z).collect::<Vec<_>>());
        let z = s[1..].iter().fold(s[0], |a, &b| log_add_exp(a, b));
        let lp = Reduction::RunningLogScore
            .apply(s.clone(), [], None)
            .unwrap();
        assert_eq!(lp, s.iter().map(|v| v - z).collect::<Vec<_>>());
        assert!(Reduction::PairwiseProbability
            .apply(vec![], [], None)
            .unwrap()
            .is_empty());
    }
}
