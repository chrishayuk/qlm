//! Trial generation and acceptance. Projection restricts the Newton
//! system to free coordinates and clips the resulting trial to the cone.
use super::{dot, pivot, Evaluation, Search};

pub(super) fn damped(
    x: &[f64],
    g: &[f64],
    h: &[f64],
    ridge: f64,
    project: bool,
) -> Option<Vec<f64>> {
    let free: Vec<_> = (0..x.len())
        .filter(|&i| !project || x[i] > 0. || g[i] < 0.)
        .collect();
    let n = free.len();
    let mut a = Vec::with_capacity(n * n);
    let mut rhs = Vec::with_capacity(n);
    for (r, &i) in free.iter().enumerate() {
        // Preserve the signed likelihood system and pivot order.
        a.extend(free.iter().map(|&j| -h[i * x.len() + j]));
        a[r * n + r] -= ridge;
        rhs.push(g[i]);
    }
    let mut step = vec![0.; x.len()];
    for (k, v) in free.into_iter().zip(pivot::solve(&a, &rhs, n)?) {
        step[k] = v;
    }
    Some(step)
}

#[derive(Debug)]
pub(super) enum SearchError<E> {
    Dimension(usize),
    Stalled(usize),
    Evaluation(E),
}
pub(super) struct Trial {
    pub x: Vec<f64>,
    pub evaluation: Evaluation,
    pub step: f64,
    pub count: usize,
}

pub(super) fn backtrack<E>(
    x: &[f64],
    loss: f64,
    gradient: &[f64],
    direction: &[f64],
    rule: Search,
    mut objective: impl FnMut(&[f64], bool) -> Result<Evaluation, E>,
) -> Result<Trial, SearchError<E>> {
    if gradient.len() != x.len() || direction.len() != x.len() {
        return Err(SearchError::Dimension(0));
    }
    let (limit, projected, slope) = match rule {
        Search::Armijo { trials } => {
            let slope = dot(gradient, direction);
            if !slope.is_finite() || slope >= 0. {
                return Err(SearchError::Stalled(0));
            }
            (trials, None, slope)
        }
        Search::Damped {
            trials,
            projected_trials,
            ..
        } => (trials, projected_trials, 0.),
    };
    let mut alpha = 1.;
    let mut fallback = false;
    let mut count = 0;
    let mut remaining = limit;
    while remaining > 0 {
        remaining -= 1;
        count += 1;
        let dir = if fallback { gradient } else { direction };
        let trial: Vec<_> = x
            .iter()
            .zip(dir)
            .map(|(x, d)| {
                let v = x + alpha * d;
                if projected.is_some() {
                    v.max(0.)
                } else {
                    v
                }
            })
            .collect();
        let evaluation = objective(&trial, matches!(rule, Search::Damped { .. }))
            .map_err(SearchError::Evaluation)?;
        let (value, g, _) = &evaluation;
        if g.len() != x.len() {
            return Err(SearchError::Dimension(count));
        }
        let accept = match rule {
            Search::Armijo { .. } => {
                value.is_finite()
                    && *value < loss
                    && *value <= loss + 1e-4 * alpha * slope
                    && g.iter().all(|x| x.is_finite())
                    && trial.iter().all(|x| x.is_finite())
            }
            Search::Damped { .. } if fallback => *value < loss,
            Search::Damped { slack, .. } => {
                if *value <= loss + slack || count == limit {
                    if let Some(extra) = projected.filter(|_| *value >= loss) {
                        // A stalled projection gets a bounded steepest descent
                        // search. Negative alpha records the gradient step.
                        fallback = true;
                        alpha = -1.
                            / gradient
                                .iter()
                                .fold(0.0f64, |m, g| m.max(g.abs()))
                                .max(1e-300);
                        remaining = extra;
                        continue;
                    }
                    true
                } else {
                    false
                }
            }
        };
        if accept {
            return Ok(Trial {
                x: trial,
                evaluation,
                step: alpha,
                count,
            });
        }
        alpha *= 0.5;
    }
    Err(SearchError::Stalled(count))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_nonfinite_trials_counts_steps_and_propagates_errors() {
        let x = [1.];
        let search = |d: f64, trials| {
            backtrack(&x, 1., &[2.], &[d], Search::Armijo { trials }, |t, _| {
                Ok::<_, ()>(if t[0] == -1. {
                    (f64::NAN, vec![0.], None)
                } else {
                    (t[0] * t[0], vec![2. * t[0]], None)
                })
            })
        };
        let t = search(-2., 2).unwrap();
        assert_eq!(
            (t.x, t.evaluation, t.count),
            (vec![0.], (0., vec![0.], None), 2)
        );
        assert!(matches!(search(-2., 1), Err(SearchError::Stalled(1))));
        assert!(matches!(search(2., 1), Err(SearchError::Stalled(0))));
        assert!(matches!(
            backtrack(
                &x,
                1.,
                &[2.],
                &[-1.],
                Search::Armijo { trials: 3 },
                |_, _| Err("cancel")
            ),
            Err(SearchError::Evaluation("cancel"))
        ));
        for (grad, dir) in [(&[][..], &[-1.][..]), (&[2.][..], &[][..])] {
            assert!(matches!(
                backtrack::<()>(
                    &x,
                    1.,
                    grad,
                    dir,
                    Search::Armijo { trials: 3 },
                    |_, _| panic!("invalid input evaluated")
                ),
                Err(SearchError::Dimension(0))
            ));
        }
        assert_eq!(x, [1.]);
    }
    #[test]
    fn projected_stall_uses_only_the_fallback_budget() {
        let search = |extra| {
            backtrack(
                &[1.],
                1.,
                &[2.],
                &[1.],
                Search::Damped {
                    ridge: 0.,
                    slack: 0.,
                    trials: 2,
                    projected_trials: Some(extra),
                },
                |t, _| Ok::<_, ()>((if t[0] == 0.5 { 0. } else { 2. }, vec![1.], Some(vec![1.]))),
            )
        };
        assert!(matches!(search(1), Err(SearchError::Stalled(3))));
        let t = search(2).unwrap();
        assert_eq!((t.x, t.count, t.step), (vec![0.5], 4, -0.25));
    }
}
