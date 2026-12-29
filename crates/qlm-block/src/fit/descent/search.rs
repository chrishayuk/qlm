//! Trial generation and acceptance: Armijo backtracking.
use super::{dot, Evaluation};

/// The share of the predicted decrease that a step must achieve.
const SUFFICIENT_DECREASE: f64 = 1e-4;
/// What a refused step is multiplied by for the next trial.
const SHRINK: f64 = 0.5;

#[derive(Debug)]
pub(super) enum SearchError<E> {
    Dimension,
    Stalled,
    Evaluation(E),
}
pub(super) struct Trial {
    pub x: Vec<f64>,
    pub evaluation: Evaluation,
}

pub(super) fn backtrack<E>(
    x: &[f64],
    loss: f64,
    gradient: &[f64],
    direction: &[f64],
    trials: usize,
    mut objective: impl FnMut(&[f64]) -> Result<Evaluation, E>,
) -> Result<Trial, SearchError<E>> {
    if gradient.len() != x.len() || direction.len() != x.len() {
        return Err(SearchError::Dimension);
    }
    let slope = dot(gradient, direction);
    if !slope.is_finite() || slope >= 0. {
        return Err(SearchError::Stalled);
    }
    let mut alpha = 1.;
    for _ in 0..trials {
        let trial: Vec<_> = x
            .iter()
            .zip(direction)
            .map(|(x, d)| x + alpha * d)
            .collect();
        let evaluation = objective(&trial).map_err(SearchError::Evaluation)?;
        let (value, g) = &evaluation;
        if g.len() != x.len() {
            return Err(SearchError::Dimension);
        }
        if value.is_finite()
            && *value < loss
            && *value <= loss + SUFFICIENT_DECREASE * alpha * slope
            && g.iter().all(|x| x.is_finite())
            && trial.iter().all(|x| x.is_finite())
        {
            return Ok(Trial {
                x: trial,
                evaluation,
            });
        }
        alpha *= SHRINK;
    }
    Err(SearchError::Stalled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_nonfinite_trials_and_propagates_errors() {
        let x = [1.];
        let search = |d: f64, trials| {
            backtrack(&x, 1., &[2.], &[d], trials, |t| {
                Ok::<_, ()>(if t[0] == -1. {
                    (f64::NAN, vec![0.])
                } else {
                    (t[0] * t[0], vec![2. * t[0]])
                })
            })
        };
        let t = search(-2., 2).unwrap();
        assert_eq!((t.x, t.evaluation), (vec![0.], (0., vec![0.])));
        assert!(matches!(search(-2., 1), Err(SearchError::Stalled)));
        assert!(matches!(search(2., 1), Err(SearchError::Stalled)));
        assert!(matches!(
            backtrack(&x, 1., &[2.], &[-1.], 3, |_| Err("cancel")),
            Err(SearchError::Evaluation("cancel"))
        ));
        for (grad, dir) in [(&[][..], &[-1.][..]), (&[2.][..], &[][..])] {
            assert!(matches!(
                backtrack::<()>(&x, 1., grad, dir, 3, |_| panic!("invalid input evaluated")),
                Err(SearchError::Dimension)
            ));
        }
        assert_eq!(x, [1.]);
    }
}
