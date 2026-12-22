//! Fitted strengths for the selected read's contribution ([`crate::selected_read::Fitted`]). Each observed position
//! keeps what the loss at any strength needs: its cell, the probability outside the eligible words, each eligible word's
//! probability and graph weight, and the observed word's weight (zero when it is not eligible). The loss change at
//! strength `s` is `−s·w_t + ln(rest + Σ p_j e^{s w_j}) − ln(rest + Σ p_j)`, convex in `s`.
//!
//! The table form solves each cell's bounded one-dimensional problem exactly, by bisection on its derivative. The
//! linear comparator (one coefficient per predicate and a constant, clipped to `[0, limit]`) uses the shared L-BFGS
//! direction and Armijo search ([`crate::fit::optim`]). Both are deterministic.
use crate::fit::optim::{armijo, dot, sub, Lbfgs, SearchError};
use std::f64::consts::LN_2;

/// One observed position with at least one eligible word.
#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    pub key: usize,
    /// Probability outside the eligible words (END included).
    pub rest: f64,
    /// (probability, graph weight) of each eligible word.
    pub members: Vec<(f64, f64)>,
    /// The observed word's graph weight; zero when it is not eligible.
    pub target: f64,
}

impl Point {
    /// From a row of log probabilities, the eligible words (id, weight) and the observed id.
    pub fn new(key: usize, row: &[f64], found: &[(u32, f64)], observed: u32) -> Self {
        let members: Vec<_> = found
            .iter()
            .map(|&(i, w)| (row[i as usize].exp(), w))
            .collect();
        let total: f64 = row.iter().map(|v| v.exp()).sum();
        let mass: f64 = members.iter().map(|m| m.0).sum();
        let target = found.iter().find(|f| f.0 == observed).map_or(0., |f| f.1);
        Self {
            key,
            rest: (total - mass).max(0.),
            members,
            target,
        }
    }

    /// The loss change in bits at strength `s`, and its derivative.
    fn delta(&self, s: f64) -> (f64, f64) {
        let base = self.rest + self.members.iter().map(|m| m.0).sum::<f64>();
        let (mut z, mut dz) = (self.rest, 0.);
        for &(p, w) in &self.members {
            let e = p * (s * w).exp();
            z += e;
            dz += e * w;
        }
        (
            (-s * self.target + z.ln() - base.ln()) / LN_2,
            (-self.target + dz / z) / LN_2,
        )
    }
}

/// The positions of each cell, each with the weight its population gives it in the objective.
pub struct Cells {
    pub points: Vec<Vec<(f64, Point)>>,
}

impl Cells {
    pub fn new(cells: usize) -> Self {
        Self {
            points: (0..cells).map(|_| vec![]).collect(),
        }
    }

    /// Add a population's positions, each weighted by `weight` (its share, any penalty, over its positions).
    pub fn add(&mut self, weight: f64, points: impl IntoIterator<Item = Point>) {
        for p in points {
            self.points[p.key].push((weight, p));
        }
    }

    pub fn counts(&self) -> Vec<usize> {
        self.points.iter().map(Vec::len).collect()
    }

    /// Cell `k`'s objective at strength `s` and its derivative, without the ridge.
    pub fn value(&self, k: usize, s: f64) -> (f64, f64) {
        self.points[k].iter().fold((0., 0.), |(f, d), (c, p)| {
            let (v, dv) = p.delta(s);
            (f + c * v, d + c * dv)
        })
    }
}

/// Bisection steps for one cell: the bracket shrinks by 2^-STEPS.
const STEPS: usize = 100;

/// The table: each cell with at least `minimum` positions gets the strength in `[0, limit]` that minimises its
/// objective plus `ridge·s²` (the ridge is on each cell's strength; the comparator's is on its coefficients, so the
/// same number is not the same penalty); every other cell gets none.
pub fn table(cells: &Cells, minimum: usize, ridge: f64, limit: f64) -> Vec<f64> {
    (0..cells.points.len())
        .map(|k| {
            if cells.points[k].len() < minimum {
                return 0.;
            }
            let slope = |s: f64| cells.value(k, s).1 + 2. * ridge * s;
            if slope(0.) >= 0. {
                return 0.;
            }
            if slope(limit) <= 0. {
                return limit;
            }
            let (mut lo, mut hi) = (0., limit);
            for _ in 0..STEPS {
                let mid = (lo + hi) / 2.;
                if slope(mid) < 0. {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            (lo + hi) / 2.
        })
        .collect()
}

/// The objective of strengths `s` over the cells with at least `minimum` positions, without any ridge: the table and the
/// comparator are compared on it.
pub fn objective(cells: &Cells, minimum: usize, s: &[f64]) -> f64 {
    (0..cells.points.len())
        .filter(|&k| cells.points[k].len() >= minimum)
        .map(|k| cells.value(k, s[k]).0)
        .sum()
}

/// The comparator's fit: `theta = [constant, coefficients…]`, the cell's strength `clamp(θ·x_k, 0, limit)`.
pub struct Linear {
    pub theta: Vec<f64>,
    pub objective: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Why the comparator's fit stopped without a result.
#[derive(Debug, PartialEq)]
pub enum LinearRefusal {
    Cancelled,
    /// The line search found no decrease from a point that is not yet converged.
    Stalled,
}

/// Fit the comparator over `predicates` with at most `iterations` accepted steps; converged when the gradient's largest
/// component is at most `gtol`. Cells with fewer than `minimum` positions are left out, as in the table.
pub fn linear(
    cells: &Cells,
    predicates: usize,
    minimum: usize,
    ridge: f64,
    limit: f64,
    (iterations, gtol): (usize, f64),
    cancel: &dyn Fn() -> bool,
) -> Result<Linear, LinearRefusal> {
    let used: Vec<usize> = (0..cells.points.len())
        .filter(|&k| cells.points[k].len() >= minimum)
        .collect();
    let x = |k: usize| -> Vec<f64> {
        std::iter::once(1.)
            .chain((0..predicates).map(|i| f64::from(u8::from(k >> i & 1 == 1))))
            .collect()
    };
    let objective = |theta: &[f64]| -> Result<(f64, Vec<f64>), LinearRefusal> {
        if cancel() {
            return Err(LinearRefusal::Cancelled);
        }
        let mut f = ridge * dot(theta, theta);
        let mut g: Vec<f64> = theta.iter().map(|t| 2. * ridge * t).collect();
        for &k in &used {
            let xk = x(k);
            let raw = dot(theta, &xk);
            let s = raw.clamp(0., limit);
            let (v, dv) = cells.value(k, s);
            f += v;
            // the one-sided derivative at the clip: a clipped cell counts when moving its raw value inward lowers the
            // loss, so a start at the clip (theta = 0) is not a stationary point
            if (raw > 0. && raw < limit) || (raw <= 0. && dv < 0.) || (raw >= limit && dv > 0.) {
                g.iter_mut().zip(&xk).for_each(|(gi, xi)| *gi += dv * xi);
            }
        }
        Ok((f, g))
    };
    let mut theta = vec![0.; predicates + 1];
    let (mut f, mut g) = objective(&theta)?;
    let mut memory = Lbfgs::new(8);
    let inf = |g: &[f64]| g.iter().fold(0f64, |m, v| m.max(v.abs()));
    for it in 0..iterations {
        if inf(&g) <= gtol {
            return Ok(Linear {
                theta,
                objective: f,
                iterations: it,
                converged: true,
            });
        }
        // already the descent direction
        let d = memory.direction(&g);
        let (next, value, grad, _) = match armijo(&theta, f, &g, &d, 60, objective) {
            Ok(step) => step,
            Err(SearchError::Evaluation(e)) => return Err(e),
            // a flat region of the clip: report where it stopped
            Err(_) if it > 0 => {
                return Ok(Linear {
                    theta,
                    objective: f,
                    iterations: it,
                    converged: false,
                })
            }
            Err(_) => return Err(LinearRefusal::Stalled),
        };
        memory.push(sub(&next, &theta), sub(&grad, &g));
        (theta, f, g) = (next, value, grad);
    }
    let converged = inf(&g) <= gtol;
    Ok(Linear {
        theta,
        objective: f,
        iterations,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(key: usize, target: f64) -> Point {
        Point {
            key,
            rest: 0.5,
            members: vec![(0.25, 1.), (0.25, 0.5)],
            target,
        }
    }

    #[test]
    fn the_delta_is_zero_at_no_strength_and_its_slope_matches_a_difference() {
        let p = point(0, 1.);
        assert_eq!(p.delta(0.).0, 0.);
        let h = 1e-6;
        let (a, b) = (p.delta(1. - h).0, p.delta(1. + h).0);
        assert!(((b - a) / (2. * h) - p.delta(1.).1).abs() < 1e-6);
        // an observed word outside the eligible ones only loses
        assert!(point(0, 0.).delta(1.).0 > 0.);
    }

    #[test]
    fn the_table_solves_each_cell_within_its_bounds_and_its_minimum() {
        let mut cells = Cells::new(4);
        cells.add(1., (0..10).map(|_| point(1, 1.)));
        cells.add(1., (0..10).map(|_| point(2, 0.)));
        cells.add(1., (0..2).map(|_| point(3, 1.)));
        let s = table(&cells, 5, 0., 8.);
        assert_eq!(s[0], 0.);
        assert!(s[1] > 0. && s[1] <= 8.);
        assert!(cells.value(1, s[1]).1.abs() < 1e-9 || s[1] == 8.);
        assert_eq!(s[2], 0.);
        assert_eq!(s[3], 0.);
        // the ridge pulls toward none
        assert!(table(&cells, 5, 1., 8.)[1] < s[1]);
        // a bound that binds
        assert_eq!(table(&cells, 5, 0., 0.01)[1], 0.01);
    }

    fn strengths(l: &Linear, predicates: usize, limit: f64) -> Vec<f64> {
        (0..1 << predicates)
            .map(|k: usize| {
                let raw = l.theta[0]
                    + (0..predicates)
                        .filter(|i| k >> i & 1 == 1)
                        .map(|i| l.theta[i + 1])
                        .sum::<f64>();
                raw.clamp(0., limit)
            })
            .collect()
    }

    #[test]
    fn with_one_predicate_the_comparator_finds_the_table() {
        // cell 1 gains from some strength (its observed words are the heavier and the lighter eligible word), cell 0
        // loses: the comparator must leave its start at the clip
        let mut cells = Cells::new(2);
        cells.add(1., (0..50).map(|_| point(1, 1.)));
        cells.add(1., (0..50).map(|_| point(1, 0.5)));
        cells.add(1., (0..50).map(|_| point(0, 0.)));
        let table = table(&cells, 1, 0., 8.);
        assert_eq!(table[0], 0.);
        assert!(table[1] > 0.5 && table[1] < 8.);
        let l = linear(&cells, 1, 1, 0., 8., (200, 1e-10), &|| false).unwrap();
        let s = strengths(&l, 1, 8.);
        assert!(
            l.iterations > 0,
            "the comparator did not move from its start"
        );
        assert!((s[1] - table[1]).abs() < 1e-4, "{s:?} against {table:?}");
        assert_eq!(s[0], 0.);
        assert!((objective(&cells, 1, &s) - objective(&cells, 1, &table)).abs() < 1e-8);
        // a bound that binds: both stop at it
        let bound = super::table(&cells, 1, 0., 0.05);
        let l = linear(&cells, 1, 1, 0., 0.05, (200, 1e-10), &|| false).unwrap();
        assert_eq!(bound[1], 0.05);
        assert_eq!(strengths(&l, 1, 0.05)[1], 0.05);
    }

    #[test]
    fn the_fit_objective_is_the_loss_change_of_the_settled_row() {
        use crate::selected_read::Contribution;
        // a row of four outcomes, two eligible with their graph weights; the observed word is eligible, then not
        let row = [0.4f64, 0.3, 0.2, 0.1].map(f64::ln);
        let found = [(1u32, 1.), (2, 0.5)];
        for observed in [1u32, 3] {
            let p = Point::new(0, &row, &found, observed);
            for s in [0., 0.7, 3.] {
                let settled = Contribution::additive(s).settle(&row, &found).unwrap();
                let change = (row[observed as usize] - settled[observed as usize]) / LN_2;
                assert!((p.delta(s).0 - change).abs() < 1e-12, "{s} {observed}");
            }
        }
    }

    #[test]
    fn the_comparator_stays_in_bounds_and_stops_when_cancelled() {
        let mut cells = Cells::new(4);
        cells.add(1., (0..10).map(|_| point(1, 1.)));
        cells.add(1., (0..10).map(|_| point(0, 0.)));
        let l = linear(&cells, 2, 1, 0.01, 8., (200, 1e-9), &|| false).unwrap();
        assert_eq!(l.theta.len(), 3);
        for k in 0..4 {
            let raw = l.theta[0]
                + (0..2)
                    .filter(|i| k >> i & 1 == 1)
                    .map(|i| l.theta[i + 1])
                    .sum::<f64>();
            assert!(raw.clamp(0., 8.) >= 0.);
        }
        assert_eq!(
            linear(&cells, 2, 1, 0., 8., (10, 1e-9), &|| true).err(),
            Some(LinearRefusal::Cancelled)
        );
    }
}
