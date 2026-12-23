//! Bounded local optimisation over a caller's objective. Curvature can
//! be refreshed on acceptance or supplied at every trial. Only accepted
//! iterates are published to the caller.
mod history;
mod pivot;
mod search;
use crate::{factorise::Cholesky, linalg::dot};
use history::Lbfgs;
use search::{backtrack, SearchError};

pub fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}
fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

pub enum End<C> {
    Converged(C),
    Limit,
    Stalled,
    Dimension,
    Indefinite,
}
pub struct Outcome<C> {
    pub initial: f64,
    pub loss: f64,
    pub gradient: Vec<f64>,
    pub steps: usize,
    pub evals: usize,
    pub reason: End<C>,
}
/// Direction for the shared local fitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Lbfgs { memory: usize },
    Newton,
}
pub type Evaluation = (f64, Vec<f64>, Option<Vec<f64>>);

/// Minimise a local objective by Armijo search. The objective may
/// cancel by returning an error, including during a Hessian refresh.
/// The stop predicate sees the initial point and each accepted step.
pub fn run<C, E>(
    x: &mut [f64],
    method: Method,
    iterations: usize,
    trials: usize,
    objective: impl FnMut(&[f64], bool) -> Result<Evaluation, E>,
    mut stop: impl FnMut(usize, Option<f64>, f64, &[f64]) -> Option<C>,
) -> Result<Outcome<C>, E> {
    optimise(
        x,
        method,
        iterations,
        Search::Armijo { trials },
        objective,
        |p| stop(p.iteration, p.previous, p.loss, p.gradient),
    )
}

#[derive(Clone, Copy)]
pub(crate) enum Search {
    Armijo {
        trials: usize,
    },
    Damped {
        ridge: f64,
        slack: f64,
        trials: usize,
        projected_trials: Option<usize>,
    },
}
pub(crate) struct Point<'a> {
    pub x: &'a [f64],
    pub iteration: usize,
    pub previous: Option<f64>,
    pub loss: f64,
    pub gradient: &'a [f64],
    pub step: f64,
}

pub(crate) fn optimise<C, E>(
    x: &mut [f64],
    method: Method,
    iterations: usize,
    search: Search,
    mut objective: impl FnMut(&[f64], bool) -> Result<Evaluation, E>,
    mut stop: impl FnMut(Point<'_>) -> Option<C>,
) -> Result<Outcome<C>, E> {
    let mut hist = match method {
        Method::Lbfgs { memory: m } => Some(Lbfgs::new(m)),
        Method::Newton => None,
    };
    let (initial, mut gradient, mut curvature) = objective(x, hist.is_none())?;
    let (mut previous, mut loss, mut steps, mut evals, mut step) = (None, initial, 0, 1, 0.);
    let reason = loop {
        if gradient.len() != x.len() {
            break End::Dimension;
        }
        if let Some(c) = stop(Point {
            x,
            iteration: steps,
            previous,
            loss,
            gradient: &gradient,
            step,
        }) {
            break End::Converged(c);
        }
        if steps == iterations {
            break End::Limit;
        }
        let direction = if let Some(h) = &hist {
            h.direction(&gradient)
        } else {
            let Some(h) = curvature.as_deref() else {
                break End::Dimension;
            };
            if x.len().checked_mul(x.len()) != Some(h.len()) {
                break End::Indefinite;
            }
            match search {
                Search::Armijo { .. } => {
                    let Ok(d) = Cholesky::factor(h, x.len()).and_then(|c| c.solve(&gradient))
                    else {
                        break End::Indefinite;
                    };
                    d.into_iter().map(|v| -v).collect()
                }
                Search::Damped {
                    ridge,
                    projected_trials,
                    ..
                } => {
                    let Some(step) =
                        search::damped(x, &gradient, h, ridge, projected_trials.is_some())
                    else {
                        break End::Indefinite;
                    };
                    step
                }
            }
        };
        let next = match backtrack(x, loss, &gradient, &direction, search, &mut objective) {
            Ok(next) => next,
            Err(SearchError::Evaluation(e)) => return Err(e),
            Err(SearchError::Dimension(n)) => {
                evals += n;
                break End::Dimension;
            }
            Err(SearchError::Stalled(n)) => {
                evals += n;
                if let Search::Damped {
                    projected_trials: Some(_),
                    ..
                } = search
                {
                    stop(Point {
                        x,
                        iteration: steps + 1,
                        previous: Some(loss),
                        loss,
                        gradient: &gradient,
                        step: 0.,
                    });
                }
                break End::Stalled;
            }
        };
        evals += next.count;
        let (f, g, h) = next.evaluation;
        if let Some(memory) = &mut hist {
            memory.push(sub(&next.x, x), sub(&g, &gradient));
        } else if matches!(search, Search::Armijo { .. }) {
            curvature = objective(&next.x, true)?.2;
            evals += 1;
        } else {
            curvature = h;
        }
        x.copy_from_slice(&next.x);
        previous = Some(loss);
        loss = f;
        gradient = g;
        steps += 1;
        step = next.step;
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
                Method::Newton,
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
        for direction in [Method::Newton, Method::Lbfgs { memory: 2 }] {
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

    #[test]
    fn malformed_or_nonfinite_newton_system_never_installs_a_trial() {
        for (h, search) in [
            (vec![1.], Search::Armijo { trials: 1 }),
            (
                vec![1., 0., f64::NAN, 1.],
                Search::Damped {
                    ridge: 1e-6,
                    slack: 1e-9,
                    trials: 15,
                    projected_trials: Some(40),
                },
            ),
        ] {
            let mut x = [1., 1.];
            let out = optimise(
                &mut x,
                Method::Newton,
                1,
                search,
                |_, _| Ok::<_, ()>((1., vec![1., 1.], Some(h.clone()))),
                |_| None::<()>,
            )
            .unwrap();
            assert!(matches!(out.reason, End::Indefinite));
            assert_eq!((out.steps, out.evals, x), (0, 1, [1., 1.]));
        }
    }
}
