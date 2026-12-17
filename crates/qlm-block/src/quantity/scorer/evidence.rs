//! Why a derivation's score is what it is (S2.2e-2, the numeric read's evidence): the template scorer's own terms, as
//! it computes them. The score is ONE arithmetic ([`combine`]): the earlier Result's score, plus the sum of the bucket
//! weights, plus each dense term in order. [`TemplateScorer::score`] and [`Evidence::total`] both call it, so a score
//! and its evidence cannot disagree; [`Evidence::check`] verifies a stated score bit for bit.
//!
//! [`TemplateScorer::score`]: super::TemplateScorer

/// One named contribution to a derivation's score.
#[derive(Clone, Debug, PartialEq)]
pub enum Term {
    /// The score of the earlier item this derivation extends (its index among the read's items).
    Earlier { item: usize, score: f64 },
    /// A template feature: its bucket and the bucket's weight (theta). Repeats are kept, one term each.
    Bucket { bucket: u32, weight: f64 },
    /// A dense term: its block (an operation symbol and role) and whose words the vector is taken from (an operand's
    /// sentence, or the question's: None), and its value (the block row · the words' vector).
    Dense {
        block: usize,
        sentence: Option<usize>,
        value: f64,
    },
}

/// A derivation's score as its terms, in the scorer's order: at most one `Earlier`, first; then the buckets; then the
/// dense terms.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Evidence {
    pub terms: Vec<Term>,
}

/// Why evidence is refused.
#[derive(Clone, Debug, PartialEq)]
pub enum EvidenceError {
    /// The terms are not in the scorer's order (term `at`).
    Order { at: usize },
    /// The terms sum to `sum`, not to the stated `score` (compared bit for bit).
    Sum { score: f64, sum: f64 },
}

impl std::fmt::Display for EvidenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EvidenceError::Order { at } => {
                write!(
                    f,
                    "evidence term {at} is out of the scorer's order (earlier, buckets, dense)"
                )
            }
            EvidenceError::Sum { score, sum } => {
                write!(f, "the evidence sums to {sum}, not to the score {score}")
            }
        }
    }
}

impl std::error::Error for EvidenceError {}

impl From<EvidenceError> for String {
    fn from(e: EvidenceError) -> String {
        e.to_string()
    }
}

/// The scorer's one arithmetic: `from` (or 0), plus the sum of `buckets`, plus each of `dense` in order.
pub(crate) fn combine(
    from: Option<f64>,
    buckets: impl Iterator<Item = f64>,
    dense: impl IntoIterator<Item = f64>,
) -> f64 {
    let mut s = from.unwrap_or(0.0);
    s += buckets.sum::<f64>();
    for d in dense {
        s += d;
    }
    s
}

impl Evidence {
    /// The score these terms make, by the scorer's own arithmetic; refused if they are out of its order.
    pub fn total(&self) -> Result<f64, EvidenceError> {
        let phase = |t: &Term| match t {
            Term::Earlier { .. } => 0,
            Term::Bucket { .. } => 1,
            Term::Dense { .. } => 2,
        };
        for (at, w) in self.terms.windows(2).enumerate() {
            // one Earlier at most, and no term after a later phase
            if phase(&w[1]) < phase(&w[0]) || (phase(&w[0]) == 0 && phase(&w[1]) == 0) {
                return Err(EvidenceError::Order { at: at + 1 });
            }
        }
        let from = self.terms.iter().find_map(|t| match t {
            Term::Earlier { score, .. } => Some(*score),
            _ => None,
        });
        let buckets = self.terms.iter().filter_map(|t| match t {
            Term::Bucket { weight, .. } => Some(*weight),
            _ => None,
        });
        let dense: Vec<f64> = (self.terms.iter())
            .filter_map(|t| match t {
                Term::Dense { value, .. } => Some(*value),
                _ => None,
            })
            .collect();
        Ok(combine(from, buckets, dense))
    }

    /// Whether these terms make `score`, bit for bit.
    pub fn check(&self, score: f64) -> Result<(), EvidenceError> {
        let sum = self.total()?;
        if sum.to_bits() == score.to_bits() {
            Ok(())
        } else {
            Err(EvidenceError::Sum { score, sum })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(terms: Vec<Term>) -> Evidence {
        Evidence { terms }
    }

    #[test]
    fn the_terms_sum_in_the_scorers_order() {
        let e = ev(vec![
            Term::Earlier {
                item: 0,
                score: 0.5,
            },
            Term::Bucket {
                bucket: 3,
                weight: 0.25,
            },
            Term::Bucket {
                bucket: 3,
                weight: 0.25,
            },
            Term::Dense {
                block: 1,
                sentence: None,
                value: -1.0,
            },
        ]);
        assert_eq!(e.total(), Ok(0.0));
        assert_eq!(e.check(0.0), Ok(()));
        assert_eq!(
            e.check(0.1),
            Err(EvidenceError::Sum {
                score: 0.1,
                sum: 0.0
            })
        );
        assert_eq!(ev(Vec::new()).total(), Ok(0.0), "no terms: 0");
    }

    #[test]
    fn terms_out_of_order_are_refused() {
        let b = Term::Bucket {
            bucket: 0,
            weight: 1.0,
        };
        let d = Term::Dense {
            block: 0,
            sentence: Some(1),
            value: 1.0,
        };
        let r = Term::Earlier {
            item: 0,
            score: 1.0,
        };
        assert_eq!(
            ev(vec![d.clone(), b.clone()]).total(),
            Err(EvidenceError::Order { at: 1 })
        );
        assert_eq!(
            ev(vec![b, r.clone()]).total(),
            Err(EvidenceError::Order { at: 1 })
        );
        assert_eq!(
            ev(vec![r.clone(), r]).total(),
            Err(EvidenceError::Order { at: 1 })
        );
        assert!(ev(vec![d]).total().is_ok());
    }

    #[test]
    fn a_sum_differing_in_the_last_bit_is_refused() {
        let e = ev(vec![
            Term::Bucket {
                bucket: 0,
                weight: 0.1,
            },
            Term::Bucket {
                bucket: 1,
                weight: 0.2,
            },
        ]);
        let s = e.total().unwrap();
        let next = f64::from_bits(s.to_bits() + 1);
        assert!(matches!(e.check(next), Err(EvidenceError::Sum { .. })));
        assert!(e.to_owned().check(s).is_ok());
    }
}
