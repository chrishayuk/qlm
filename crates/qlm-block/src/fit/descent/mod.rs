//! Bounded local minimisation of a caller's objective: the L-BFGS direction and an Armijo search. Only accepted iterates
//! reach the caller.
mod history;
mod search;

use history::Lbfgs;
use qlm_wgraph::linalg::dot;
use search::{backtrack, SearchError};

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}
fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

/// Why a minimisation ended.
pub enum End<C> {
    Converged(C),
    Limit,
    Stalled,
    Dimension,
}

pub struct Outcome<C> {
    pub loss: f64,
    pub steps: usize,
    pub reason: End<C>,
}

/// The loss at a point, and its gradient there.
pub type Evaluation = (f64, Vec<f64>);

/// What one minimisation may use.
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    /// Curvature pairs kept.
    pub memory: usize,
    /// Accepted steps.
    pub iterations: usize,
    /// Trials of one search.
    pub trials: usize,
}

/// Minimise `objective` from `x`. The objective cancels by returning an error, which leaves `x` at the last accepted
/// point. `stop` sees the step number, the previous loss, the loss and the gradient at the initial point and after each
/// accepted step.
pub fn run<C, E>(
    x: &mut [f64],
    bounds: Bounds,
    mut objective: impl FnMut(&[f64]) -> Result<Evaluation, E>,
    mut stop: impl FnMut(usize, Option<f64>, f64, &[f64]) -> Option<C>,
) -> Result<Outcome<C>, E> {
    let mut history = Lbfgs::new(bounds.memory);
    let (mut loss, mut gradient) = objective(x)?;
    let (mut previous, mut steps) = (None, 0);
    let reason = loop {
        if gradient.len() != x.len() {
            break End::Dimension;
        }
        if let Some(c) = stop(steps, previous, loss, &gradient) {
            break End::Converged(c);
        }
        if steps == bounds.iterations {
            break End::Limit;
        }
        let direction = history.direction(&gradient);
        let next = match backtrack(
            x,
            loss,
            &gradient,
            &direction,
            bounds.trials,
            &mut objective,
        ) {
            Ok(next) => next,
            Err(SearchError::Evaluation(e)) => return Err(e),
            Err(SearchError::Dimension) => break End::Dimension,
            Err(SearchError::Stalled) => break End::Stalled,
        };
        let (f, g) = next.evaluation;
        history.push(sub(&next.x, x), sub(&g, &gradient));
        x.copy_from_slice(&next.x);
        previous = Some(loss);
        loss = f;
        gradient = g;
        steps += 1;
    };
    Ok(Outcome {
        loss,
        steps,
        reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE_STEP: Bounds = Bounds {
        memory: 2,
        iterations: 1,
        trials: 1,
    };

    #[test]
    fn a_cancelled_trial_never_installs_a_point() {
        let mut x = [1.0];
        let mut calls = 0;
        let result = run(
            &mut x,
            ONE_STEP,
            |v| {
                calls += 1;
                match calls {
                    1 => Ok((v[0] * v[0] / 2., v.to_vec())),
                    _ => Err("cancelled"),
                }
            },
            |_, _, _, _| None::<()>,
        );
        assert!(matches!(result, Err("cancelled")));
        assert_eq!((x, calls), ([1.], 2));
    }

    #[test]
    fn accepted_point_is_checked_before_the_iteration_limit() {
        let mut x = [1.0];
        let result = run(
            &mut x,
            ONE_STEP,
            |v| Ok::<_, ()>((v[0] * v[0] / 2., v.to_vec())),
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

    #[test]
    fn a_gradient_of_another_width_ends_the_minimisation_where_it_was() {
        let mut x = [1., 1.];
        let out = run(
            &mut x,
            ONE_STEP,
            |_| Ok::<_, ()>((1., vec![1.])),
            |_, _, _, _| None::<()>,
        )
        .unwrap();
        assert!(matches!(out.reason, End::Dimension));
        assert_eq!((out.steps, x), (0, [1., 1.]));
    }
}
