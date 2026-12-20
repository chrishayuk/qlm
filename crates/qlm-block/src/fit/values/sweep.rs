//! Sweeps of the graph walk: colour classes of independent rows, optimised in parallel.

use super::row::{RowOpts, RowResult, Status};
use super::{ReadGraph, Work};
use rayon::prelude::*;

impl ReadGraph {
    /// Colour classes of the value rows: no two rows in a class are read at a common position,
    /// so their parts of F are independent and they can be optimised at once. Greedy, rows in
    /// decreasing consumer count (ties by id); rows without consumers are left out.
    pub fn colour_classes(&self) -> Vec<Vec<usize>> {
        let mut order: Vec<usize> = (0..self.rows)
            .filter(|&j| !self.consumers(j).0.is_empty())
            .collect();
        order.sort_by_key(|&j| (std::cmp::Reverse(self.consumers(j).0.len()), j));
        let mut colour = vec![usize::MAX; self.rows];
        let mut classes: Vec<Vec<usize>> = Vec::new();
        let mut used = Vec::new();
        for j in order {
            used.clear();
            for &t in self.consumers(j).0 {
                let t = t as usize;
                for e in self.fwd_ptr[t]..self.fwd_ptr[t + 1] {
                    let c = colour[self.fwd_tok[e] as usize];
                    if c != usize::MAX {
                        used.push(c);
                    }
                }
            }
            used.sort_unstable();
            used.dedup();
            let c = used
                .iter()
                .enumerate()
                .find(|(i, &c)| *i != c)
                .map(|(i, _)| i)
                .unwrap_or(used.len());
            colour[j] = c;
            if c == classes.len() {
                classes.push(Vec::new());
            }
            classes[c].push(j);
        }
        classes
    }

    /// One sweep: each class in turn, its rows optimised in parallel against the current table.
    /// Equal, bit for bit, to optimising the rows one at a time in class order (rows in a class
    /// share no position), and deterministic for any thread count.
    pub fn sweep(
        &self,
        vals: &mut [f64],
        v0: &[f64],
        o: &RowOpts,
        classes: &[Vec<usize>],
    ) -> SweepStats {
        let d = self.d;
        let mut st = SweepStats::default();
        for class in classes {
            let out: Vec<(Vec<f64>, RowResult, Work)> = class
                .par_iter()
                .map(|&j| {
                    let mut w = Work::default();
                    let (dl, r) = self.row_delta(j, vals, v0, o, &mut w);
                    (dl, r, w)
                })
                .collect();
            for (&j, (dl, r, w)) in class.iter().zip(out) {
                vals[j * d..(j + 1) * d]
                    .iter_mut()
                    .zip(&dl)
                    .for_each(|(v, x)| *v += x);
                st.add(&r, &w);
            }
        }
        st
    }
}

/// A sweep's totals.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SweepStats {
    /// Rows optimised (rows without consumers are not visited).
    pub rows: usize,
    /// Summed decrease of F (each row's decrease is exact for its own part).
    pub decrease: f64,
    pub steps: usize,
    pub evals: usize,
    pub converged: usize,
    pub stalled: usize,
    pub dimension_errors: usize,
    pub max_steps: usize,
    /// Rows stopped because Newton's Hessian was not positive definite.
    pub indefinite: usize,
    /// The largest returned row gradient norm.
    pub max_grad_norm: f64,
    pub work: Work,
}

impl SweepStats {
    pub(super) fn add(&mut self, r: &RowResult, w: &Work) {
        self.rows += 1;
        self.decrease += r.decrease;
        self.steps += r.steps;
        self.evals += r.evals;
        match r.status {
            Status::Converged => self.converged += 1,
            Status::Dimension => self.dimension_errors += 1,
            Status::Stalled => self.stalled += 1,
            Status::MaxSteps => self.max_steps += 1,
            Status::Indefinite => self.indefinite += 1,
            Status::Untouched => {}
        }
        self.max_grad_norm = self.max_grad_norm.max(r.grad_norm);
        self.work.add(w);
    }
}

#[cfg(test)]
mod tests {
    use super::super::row::{RowResult, Status};
    use super::{SweepStats, Work};

    /// A row stopped by an indefinite Hessian is counted as such, once, and by no other status.
    #[test]
    fn an_indefinite_row_is_counted_as_indefinite() {
        let mut st = SweepStats::default();
        let row = |status| RowResult {
            decrease: 0.0,
            steps: 0,
            evals: 1,
            grad_norm: 0.25,
            status,
        };
        st.add(&row(Status::Indefinite), &Work::default());
        st.add(&row(Status::Converged), &Work::default());
        assert_eq!((st.rows, st.indefinite, st.converged), (2, 1, 1));
        assert_eq!((st.stalled, st.max_steps), (0, 0));
    }
}
