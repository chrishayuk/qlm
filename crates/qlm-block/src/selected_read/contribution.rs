//! Optional log evidence over an existing vocabulary. The caller supplies sorted,
//! unique outcome IDs with finite positive weights, after resolving witnesses.
use super::condition::predicates_valid;
use super::{Conditions, Predicate, ReadError, Real, Weighted};
use crate::clause_read::Origin;
use crate::cycle::selection::{Empty, Opens, ReadProposal, Reduction, Scale};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Evidence {
    Additive,
    /// A fitted strength code for each cell of supplied conditions ([`Conditions`]): `cells[k]` names the strength
    /// applied in cell `k`.
    Conditional {
        conditions: Conditions,
        cells: Vec<u8>,
    },
    /// A fitted strength for each cell of supplied predicates, in `[0, limit]` ([`Fitted`]).
    Fitted(Fitted),
}

/// Strengths fitted over the cells of supplied predicates. The predicates and their thresholds are supplied (their
/// `origin`); the strengths are estimated from data by the selected fit, bounded by the declared `limit`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fitted {
    /// Where the predicates and their thresholds came from.
    pub origin: Origin,
    /// In bit order, as for [`Conditions`].
    pub predicates: Vec<Predicate>,
    /// The largest strength any cell may have.
    pub limit: Real,
    pub form: Form,
}

/// How a cell's strength is given.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Form {
    /// One strength per cell, each in `[0, limit]`.
    Table { strengths: Vec<Real> },
    /// `constant + Σ coefficients[i]` over the predicates that hold, clipped to `[0, limit]`: one coefficient per
    /// predicate.
    Linear {
        constant: Real,
        coefficients: Vec<Real>,
    },
}

impl Fitted {
    /// How many cells the predicates index.
    pub fn cells(&self) -> usize {
        1 << self.predicates.len()
    }

    /// The strength of cell `key`. A key outside the table has none.
    pub fn strength(&self, key: usize) -> f64 {
        match &self.form {
            Form::Table { strengths } => strengths.get(key).map_or(0., |s| s.0),
            Form::Linear {
                constant,
                coefficients,
            } => {
                let raw = (coefficients.iter().enumerate())
                    .filter(|(i, _)| key >> i & 1 == 1)
                    .fold(constant.0, |s, (_, c)| s + c.0);
                raw.clamp(0., self.limit.0)
            }
        }
    }

    pub fn valid(&self) -> bool {
        let limit = self.limit.0;
        predicates_valid(&self.predicates)
            && limit.is_finite()
            && limit > 0.
            && match &self.form {
                Form::Table { strengths } => {
                    strengths.len() == self.cells()
                        && strengths.iter().all(|s| (0. ..=limit).contains(&s.0))
                }
                Form::Linear {
                    constant,
                    coefficients,
                } => {
                    coefficients.len() == self.predicates.len()
                        && constant.0.is_finite()
                        && coefficients.iter().all(|c| c.0.is_finite())
                }
            }
    }
}
pub type Contribution = Weighted<Evidence>;
impl Contribution {
    pub fn additive(weight: f64) -> Self {
        Self {
            evidence: Evidence::Additive,
            weight,
            scale: 1.,
        }
    }
    pub(super) fn valid(&self) -> bool {
        self.weight.is_finite()
            && self.weight >= 0.
            && self.scale == 1.
            && match &self.evidence {
                Evidence::Additive => true,
                Evidence::Conditional { conditions, cells } => {
                    self.weight == 1.
                        && conditions.valid()
                        && cells.len() == conditions.cells()
                        && cells
                            .iter()
                            .all(|&x| usize::from(x) < conditions.strengths.len())
                }
                Evidence::Fitted(f) => self.weight == 1. && f.valid(),
            }
    }
    /// Global normalization applies to all outcomes, including unaddressed ones.
    /// Resolve conditional policies on the live graph before calling this function.
    pub fn settle(&self, base: &[f64], found: &[(u32, f64)]) -> Result<Vec<f64>, ReadError> {
        if !self.valid()
            || self.evidence != Evidence::Additive
            || base.is_empty()
            || found
                .iter()
                .any(|&(id, w)| id as usize >= base.len() || !w.is_finite() || w <= 0.)
            || found.windows(2).any(|pair| pair[0].0 >= pair[1].0)
        {
            return Err("invalid evidence or contribution".into());
        }
        let terms = found.iter().map(|&(id, w)| (id as usize, w));
        let proposal =
            ReadProposal::ordered(self.weight, terms, Scale::Gate).map_err(ReadError::Selection)?;
        Opens::Above(0.)
            .selection(Empty::Skip)
            .apply_ordered(
                base.to_vec(),
                1.,
                proposal,
                Reduction::LogScore,
                |_, _, _| {},
            )
            .ok_or(ReadError::Invalid("global normalization"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normalization_preserves_competitors_and_same_weight_odds() {
        let base = [0.1f64.ln(), 0.2f64.ln(), 0.7f64.ln()];
        let terms = [(0, 1.), (1, 1.)];
        let c = Contribution::additive(2.);
        let row = c.settle(&base, &terms).unwrap();
        assert!(row[1] > row[2] && row[2].is_finite());
        assert!((row[0] - row[1] - (base[0] - base[1])).abs() < 1e-14);
        assert!((row.iter().map(|v| v.exp()).sum::<f64>() - 1.).abs() < 1e-14);
        assert_eq!(
            Contribution::additive(0.).settle(&base, &terms).unwrap(),
            base
        );
        assert_eq!(c.settle(&base, &[]).unwrap(), base);
        for bad in [
            &[(0, 1.), (0, 1.)][..],
            &[(3, 1.)],
            &[(1, 0.)],
            &[(1, f64::NAN)],
        ] {
            assert!(c.settle(&base, bad).is_err());
        }
        assert!(Contribution::additive(f64::INFINITY)
            .settle(&base, &terms)
            .is_err());
    }

    fn fitted(form: Form) -> Fitted {
        Fitted {
            origin: Origin::Supplied,
            predicates: vec![
                Predicate::WeightsVary,
                Predicate::SlotFit { below: Real(0.5) },
            ],
            limit: Real(6.),
            form,
        }
    }

    #[test]
    fn a_fitted_table_and_its_comparator_give_bounded_strengths() {
        let table = fitted(Form::Table {
            strengths: [0., 1., 2., 6.].map(Real).to_vec(),
        });
        assert!(table.valid());
        assert_eq!(
            (table.cells(), table.strength(3), table.strength(9)),
            (4, 6., 0.)
        );
        let linear = fitted(Form::Linear {
            constant: Real(-1.),
            coefficients: vec![Real(2.), Real(9.)],
        });
        assert!(linear.valid());
        // clipped at both ends
        assert_eq!([0, 1, 2, 3].map(|k| linear.strength(k)), [0., 1., 6., 6.]);
        for bad in [
            fitted(Form::Table {
                strengths: vec![Real(0.); 3],
            }),
            fitted(Form::Table {
                strengths: vec![Real(7.); 4],
            }),
            fitted(Form::Linear {
                constant: Real(0.),
                coefficients: vec![Real(1.)],
            }),
            Fitted {
                limit: Real(0.),
                ..table.clone()
            },
            Fitted {
                predicates: vec![],
                ..table.clone()
            },
            Fitted {
                predicates: vec![
                    Predicate::SlotFit {
                        below: Real(f64::NAN)
                    };
                    2
                ],
                ..table.clone()
            },
        ] {
            assert!(!bad.valid());
        }
        let c = Contribution {
            evidence: Evidence::Fitted(table.clone()),
            weight: 1.,
            scale: 1.,
        };
        assert!(c.valid());
        assert!(!Contribution {
            weight: 2.,
            ..c.clone()
        }
        .valid());
        // stored as data, and refused with a field it does not know
        let v = serde_json::to_value(&c).unwrap();
        assert_eq!(
            serde_json::from_value::<Contribution>(v.clone()).unwrap(),
            c
        );
        let mut extra = v;
        extra["evidence"]["fitted"]["guess"] = serde_json::json!(1);
        assert!(serde_json::from_value::<Contribution>(extra).is_err());
    }
}
