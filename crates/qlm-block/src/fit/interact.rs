//! **Interaction-block credit** ([`crate::interact`]): the block's outputs for rows of states,
//! and the gradient of a loss with respect to `P`, `R`, `O` and the block's input, from the
//! credit `dL/do` its output receives.
//!
//! ```text
//!   s = (x - mu) / sd,  a1 = s P,  a2 = s R,  z = a1 ⊙ a2,  o = z O
//!   dO = Σ z ⊗ g          dz = g Oᵀ
//!   dP = Σ s ⊗ (dz ⊙ a2)  dR = Σ s ⊗ (dz ⊙ a1)
//!   dL/dx (through the block) = ((dz ⊙ a2) Pᵀ + (dz ⊙ a1) Rᵀ) / sd
//! ```
//!
//! The credit `g` is the frozen readout's input gradient on the block's output columns (the
//! chain rule across one frozen stage: `linear_nll_grad_input`). The states are whatever the
//! block reads: a [`crate::ReadPlan`]'s states, for example.
//!
//! **Learning constraint (docs/architecture/principles.md §3, credit-audit.md).** The block's own
//! fit (P, R, O through the frozen readout) is transitional: credit through one frozen component.
//! The input credit `state` is kept for parity tests only. Adding it to the readout's credit to fit
//! an upstream read passes credit across two components (class C, not allowed). The dv3 reference
//! story read was fitted that way, in the research layer. No engine fit may consume `state`.
//!
//! Deterministic: rows are summed in [`super::reads`]'s fixed parts, in order, so results do
//! not depend on the thread count.

use super::reads::part_ranges;
use crate::interact::Interaction;
use rayon::prelude::*;

/// Gradients of the block's matrices (in their own layouts), and of its input (rows x din).
#[derive(Clone, Debug, PartialEq)]
pub struct InteractionGrads {
    pub p: Vec<f64>,
    pub r: Vec<f64>,
    pub o: Vec<f64>,
    /// dL/dx through the block only (the caller adds any direct credit on x).
    /// Credit on the block's input. For parity tests only: no fit may consume it (class C; see the
    /// module docs).
    pub state: Vec<f64>,
}

impl Interaction {
    fn rows(&self, states: &[f64]) -> Result<usize, String> {
        let din = self.din();
        if !states.len().is_multiple_of(din) {
            return Err(format!(
                "{} state entries are not rows of width {din}",
                states.len()
            ));
        }
        if let Some(i) = states.iter().position(|x| !x.is_finite()) {
            return Err(format!("state entry {i} is not finite"));
        }
        Ok(states.len() / din)
    }

    /// The block's outputs (rows x dout) for rows of states (rows x din).
    pub fn outputs(&self, states: &[f64]) -> Result<Vec<f64>, String> {
        self.rows(states)?;
        Ok(states
            .par_chunks(self.din())
            .flat_map_iter(|x| self.output(x))
            .collect())
    }

    /// Credit for `P`, `R`, `O` and the input from output credit `g` (rows x dout).
    pub fn grads(&self, states: &[f64], g: &[f64]) -> Result<InteractionGrads, String> {
        let n = self.rows(states)?;
        let (din, m, dout) = (self.din(), self.rank(), self.dout());
        if g.len() != n * dout {
            return Err(format!(
                "credit has {} entries, {n} rows x dout {dout} need {}",
                g.len(),
                n * dout
            ));
        }
        if let Some(i) = g.iter().position(|x| !x.is_finite()) {
            return Err(format!("credit entry {i} is not finite"));
        }
        let parts: Vec<InteractionGrads> = part_ranges(n)
            .into_par_iter()
            .map(|rows| {
                let mut out = InteractionGrads {
                    p: vec![0.0; din * m],
                    r: vec![0.0; din * m],
                    o: vec![0.0; m * dout],
                    state: Vec::with_capacity(rows.len() * din),
                };
                for i in rows {
                    self.row_credit(
                        &states[i * din..(i + 1) * din],
                        &g[i * dout..(i + 1) * dout],
                        &mut out,
                    );
                }
                out
            })
            .collect();
        let mut total = InteractionGrads {
            p: vec![0.0; din * m],
            r: vec![0.0; din * m],
            o: vec![0.0; m * dout],
            state: Vec::with_capacity(n * din),
        };
        let add = |a: &mut [f64], b: &[f64]| a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
        for p in &parts {
            add(&mut total.p, &p.p);
            add(&mut total.r, &p.r);
            add(&mut total.o, &p.o);
            total.state.extend_from_slice(&p.state);
        }
        Ok(total)
    }

    /// One row: adds its matrix credit to `out` and appends its input credit.
    fn row_credit(&self, x: &[f64], g: &[f64], out: &mut InteractionGrads) {
        let (m, dout) = (self.rank(), self.dout());
        let (s, a1, a2) = self.factors(x);
        let mut d1 = vec![0.0; m]; // dz ⊙ a2: the credit of a1 = s P
        let mut d2 = vec![0.0; m]; // dz ⊙ a1: the credit of a2 = s R
        for k in 0..m {
            let orow = &self.o()[k * dout..(k + 1) * dout];
            let z = a1[k] * a2[k];
            let mut dz = 0.0;
            for ((o, w), gk) in out.o[k * dout..(k + 1) * dout].iter_mut().zip(orow).zip(g) {
                *o += z * gk;
                dz += gk * w;
            }
            d1[k] = dz * a2[k];
            d2[k] = dz * a1[k];
        }
        for (i, &si) in s.iter().enumerate() {
            let (pr, rr) = (&self.p()[i * m..(i + 1) * m], &self.r()[i * m..(i + 1) * m]);
            let mut ds = 0.0;
            for k in 0..m {
                ds += d1[k] * pr[k] + d2[k] * rr[k];
            }
            out.state.push(ds / self.sd()[i]);
            if si != 0.0 {
                out.p[i * m..(i + 1) * m]
                    .iter_mut()
                    .zip(&d1)
                    .for_each(|(o, d)| *o += si * d);
                out.r[i * m..(i + 1) * m]
                    .iter_mut()
                    .zip(&d2)
                    .for_each(|(o, d)| *o += si * d);
            }
        }
    }
}
