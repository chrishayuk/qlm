//! One bounded optimisation driver. The objective owns the observations,
//! the stopping predicate owns the metric. An accepted Newton point alone
//! requests a new Hessian. All trials share Armijo and error propagation.
use crate::fit::optim::{armijo, sub, Lbfgs, SearchError};
use qlm_wgraph::factorise::Cholesky;

pub(in crate::fit) enum End<C> {
    Converged(C),
    Limit,
    Stalled,
    Dimension,
    Indefinite,
}
pub(in crate::fit) struct Outcome<C> {
    pub initial: f64,
    pub loss: f64,
    pub gradient: Vec<f64>,
    pub steps: usize,
    pub evals: usize,
    pub reason: End<C>,
}
pub(in crate::fit) enum Direction {
    History(usize),
    Newton,
}
pub(in crate::fit) type Evaluation = (f64, Vec<f64>, Option<Vec<f64>>);

pub(in crate::fit) fn run<C, E>(
    x: &mut [f64],
    method: Direction,
    iterations: usize,
    trials: usize,
    mut objective: impl FnMut(&[f64], bool) -> Result<Evaluation, E>,
    mut stop: impl FnMut(usize, Option<f64>, f64, &[f64]) -> Option<C>,
) -> Result<Outcome<C>, E> {
    let mut hist = match method {
        Direction::History(memory) => Some(Lbfgs::new(memory)),
        Direction::Newton => None,
    };
    let (initial, mut gradient, mut curvature) = objective(x, hist.is_none())?;
    let (mut previous, mut loss, mut steps, mut evals) = (None, initial, 0, 1);
    let reason = loop {
        if gradient.len() != x.len() {
            break End::Dimension;
        }
        if let Some(c) = stop(steps, previous, loss, &gradient) {
            break End::Converged(c);
        }
        if steps == iterations {
            break End::Limit;
        }
        let dir = if let Some(h) = &hist {
            h.direction(&gradient)
        } else {
            let Some(h) = curvature.as_deref() else {
                break End::Dimension;
            };
            let Ok(d) = Cholesky::factor(h, x.len()).and_then(|c| c.solve(&gradient)) else {
                break End::Indefinite;
            };
            d.into_iter().map(|v| -v).collect()
        };
        let step = armijo(x, loss, &gradient, &dir, trials, |trial| {
            let (f, g, _) = objective(trial, false)?;
            Ok((f, g))
        });
        let (next, f, g, n) = match step {
            Ok(step) => step,
            Err(SearchError::Evaluation(e)) => return Err(e),
            Err(SearchError::Dimension(n)) => {
                evals += n;
                break End::Dimension;
            }
            Err(SearchError::Stalled(n)) => {
                evals += n;
                break End::Stalled;
            }
        };
        evals += n;
        if let Some(h) = &mut hist {
            h.push(sub(&next, x), sub(&g, &gradient));
        } else {
            curvature = objective(&next, true)?.2;
            evals += 1;
        }
        x.copy_from_slice(&next);
        previous = Some(loss);
        loss = f;
        gradient = g;
        steps += 1;
    };
    Ok(Outcome {
        initial,
        loss,
        gradient,
        steps,
        evals,
        reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_trials_and_cancelled_refresh_never_install_a_point() {
        for fail in [2, 3] {
            let mut x = [1.0];
            let mut calls = Vec::new();
            let result = run(
                &mut x,
                Direction::Newton,
                1,
                1,
                |v, h| {
                    calls.push(h);
                    if calls.len() == fail {
                        return Err("cancelled");
                    }
                    Ok((v[0] * v[0] / 2., v.to_vec(), h.then(|| vec![1.])))
                },
                |_, _, _, _| None::<()>,
            );
            assert!(matches!(result, Err("cancelled")));
            assert_eq!(x, [1.]);
            assert_eq!(calls, [true, false, true][..fail]);
        }
    }

    #[test]
    fn accepted_point_is_checked_before_the_iteration_limit() {
        for direction in [Direction::Newton, Direction::History(2)] {
            let mut x = [1.0];
            let result = run(
                &mut x,
                direction,
                1,
                1,
                |v, h| Ok::<_, ()>((v[0] * v[0] / 2., v.to_vec(), h.then(|| vec![1.]))),
                |step, previous, current, gradient| {
                    if step == 0 {
                        assert_eq!(previous, None);
                        return None;
                    }
                    assert_eq!(previous, Some(0.5));
                    assert_eq!(current, 0.);
                    assert_eq!(gradient, [0.]);
                    Some(step)
                },
            )
            .unwrap();
            assert!(matches!(result.reason, End::Converged(1)));
            assert_eq!(x, [0.]);
        }
    }
}
