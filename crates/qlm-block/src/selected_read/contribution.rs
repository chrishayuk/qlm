//! Optional log evidence over an existing vocabulary. The caller supplies sorted,
//! unique outcome IDs with finite positive weights, after resolving witnesses.
use super::{Conditions, ReadError, Weighted};
use crate::cycle::selection::Reduction;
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
        if self.weight == 0. || found.is_empty() {
            return Ok(base.to_vec());
        }
        let terms = found.iter().map(|&(id, w)| (id as usize, self.weight * w));
        Reduction::LogScore
            .apply(base.to_vec(), terms, None)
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
}
