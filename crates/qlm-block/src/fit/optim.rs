//! Small dense numerical helpers for the optimisers: L-BFGS directions, vector operations and
//! bounded Armijo backtracking.

/// The L-BFGS two-loop recursion over the last `memory` curvature pairs (pairs with s.y <= 0
/// are skipped, so the implied inverse Hessian stays positive definite).
pub(in crate::fit) struct Lbfgs {
    memory: usize,
    s: std::collections::VecDeque<Vec<f64>>,
    y: std::collections::VecDeque<Vec<f64>>,
}

impl Lbfgs {
    pub(in crate::fit) fn new(memory: usize) -> Self {
        Lbfgs {
            memory: memory.max(1),
            s: Default::default(),
            y: Default::default(),
        }
    }

    pub(in crate::fit) fn push(&mut self, s: Vec<f64>, y: Vec<f64>) {
        if dot(&s, &y) > 1e-12 * norm(&s) * norm(&y) {
            if self.s.len() == self.memory {
                self.s.pop_front();
                self.y.pop_front();
            }
            self.s.push_back(s);
            self.y.push_back(y);
        }
    }

    pub(in crate::fit) fn direction(&self, g: &[f64]) -> Vec<f64> {
        let mut q = g.to_vec();
        let k = self.s.len();
        let mut alpha = vec![0.0; k];
        for i in (0..k).rev() {
            let rho = 1.0 / dot(&self.y[i], &self.s[i]);
            alpha[i] = rho * dot(&self.s[i], &q);
            q.iter_mut()
                .zip(&self.y[i])
                .for_each(|(a, b)| *a -= alpha[i] * b);
        }
        if k > 0 {
            let gamma = dot(&self.s[k - 1], &self.y[k - 1]) / dot(&self.y[k - 1], &self.y[k - 1]);
            q.iter_mut().for_each(|x| *x *= gamma);
        } else {
            // first step: a unit-length steepest descent step
            let n = norm(g).max(1e-300);
            q.iter_mut().for_each(|x| *x /= n);
        }
        for i in 0..k {
            let rho = 1.0 / dot(&self.y[i], &self.s[i]);
            let b = rho * dot(&self.y[i], &q);
            q.iter_mut()
                .zip(&self.s[i])
                .for_each(|(a, s)| *a += (alpha[i] - b) * s);
        }
        q.iter_mut().for_each(|x| *x = -*x);
        q
    }
}

pub(in crate::fit) fn add(g: &mut [f64], values: &[f64], by: f64) {
    g.iter_mut().zip(values).for_each(|(g, v)| *g += by * v);
}

pub(in crate::fit) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(in crate::fit) fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

pub(in crate::fit) fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

const FIRST_STEP: f64 = 1.0;
const CONTRACTION: f64 = 0.5;
const SUFFICIENT_DECREASE: f64 = 1e-4;

#[derive(Debug)]
pub(in crate::fit) enum SearchError<E> {
    Stalled(usize),
    Dimension(usize),
    Evaluation(E),
}

pub(in crate::fit) type Step = (Vec<f64>, f64, Vec<f64>, usize);

/// Backtrack without mutating the current iterate. A non-finite trial is
/// rejected, while cancellation and objective errors propagate immediately.
/// The evaluation count includes rejected trials.
pub(in crate::fit) fn armijo<E>(
    current: &[f64],
    loss: f64,
    gradient: &[f64],
    direction: &[f64],
    limit: usize,
    mut objective: impl FnMut(&[f64]) -> Result<(f64, Vec<f64>), E>,
) -> Result<Step, SearchError<E>> {
    if gradient.len() != current.len() || direction.len() != current.len() {
        return Err(SearchError::Dimension(0));
    }
    let slope = dot(gradient, direction);
    if !slope.is_finite() || slope >= 0. {
        return Err(SearchError::Stalled(0));
    }
    let mut t = FIRST_STEP;
    for count in 1..=limit {
        let trial: Vec<_> = current
            .iter()
            .zip(direction)
            .map(|(x, d)| x + t * d)
            .collect();
        let (value, g) = objective(&trial).map_err(SearchError::Evaluation)?;
        if g.len() != current.len() {
            return Err(SearchError::Dimension(count));
        }
        if value.is_finite()
            && value < loss
            && value <= loss + SUFFICIENT_DECREASE * t * slope
            && g.iter().all(|x| x.is_finite())
            && trial.iter().all(|x| x.is_finite())
        {
            return Ok((trial, value, g, count));
        }
        t *= CONTRACTION;
    }
    Err(SearchError::Stalled(limit))
}

#[cfg(test)]
mod search_tests {
    use super::*;
    #[test]
    fn rejects_nonfinite_trials_counts_steps_and_propagates_errors() {
        let x = [1.];
        let search = |d: f64, n| {
            armijo(&x, 1., &[2.], &[d], n, |t| {
                Ok::<_, ()>(if t[0] == -1. {
                    (f64::NAN, vec![0.])
                } else {
                    (t[0] * t[0], vec![2. * t[0]])
                })
            })
        };
        assert_eq!(search(-2., 2).unwrap(), (vec![0.], 0., vec![0.], 2));
        assert!(matches!(search(-2., 1), Err(SearchError::Stalled(1))));
        assert!(matches!(search(2., 1), Err(SearchError::Stalled(0))));
        assert!(matches!(
            armijo(&x, 1., &[2.], &[-1.], 3, |_| Err("cancel")),
            Err(SearchError::Evaluation("cancel"))
        ));
        for (grad, dir) in [(&[][..], &[-1.][..]), (&[2.][..], &[][..])] {
            assert!(matches!(
                armijo::<()>(&x, 1., grad, dir, 3, |_| panic!("invalid input evaluated")),
                Err(SearchError::Dimension(0))
            ));
        }
        assert_eq!(x, [1.]);
    }
}
