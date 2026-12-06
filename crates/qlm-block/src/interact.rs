//! **The interaction block**: explicit second-order interactions of a state's named quantities,
//! added to the columns the readout decodes.
//!
//! ```text
//!   s   = (x - mu) / sd                 the state, standardised by fixed column statistics
//!   o   = ((s P) ⊙ (s R)) O             a factorised bilinear form of rank m
//!   x'  = x,  x'[at .. at + dout] += o  the readout decodes x'
//! ```
//!
//! The readout is additive in the state: no term lets one quantity change what another
//! predicts. This block supplies those terms as products of two linear projections of the
//! state, with no activation and no hidden stack ("explicit feature interactions and
//! conjunctions"). `P`, `R` (din x m) and `O` (m x dout) are learned by local credit through the
//! frozen readout ([`crate::fit::interact`]); `mu`, `sd` are fixed statistics of the states the
//! block was fitted on. With `O = 0` the block is the identity.
//!
//! The block reads the state before its own addition (so it is not recursive), and a model
//! applies it last, after every read ([`crate::Model::finish_state`]). Reference:
//! `q-lm/v6/block2.py` (arm INT).

/// A fitted interaction block (see the module documentation). Matrices are row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Interaction {
    din: usize,
    rank: usize,
    dout: usize,
    at: usize,
    mu: Vec<f64>,
    sd: Vec<f64>,
    p: Vec<f64>,
    r: Vec<f64>,
    o: Vec<f64>,
}

/// The parts of an [`Interaction`], named (an eight-argument constructor would not say which
/// matrix is which).
#[derive(Clone, Debug, PartialEq)]
pub struct InteractionParts {
    /// Width of the state read.
    pub din: usize,
    /// Rank m: the number of products.
    pub rank: usize,
    /// Width of the output.
    pub dout: usize,
    /// The first state column the output is added to (columns `at .. at + dout`).
    pub at: usize,
    /// Column means and scales of the state (din each; scales positive).
    pub mu: Vec<f64>,
    pub sd: Vec<f64>,
    /// din x rank.
    pub p: Vec<f64>,
    /// din x rank.
    pub r: Vec<f64>,
    /// rank x dout.
    pub o: Vec<f64>,
}

impl Interaction {
    /// Validated: positive sizes, the output inside the state, matching shapes, finite entries,
    /// positive scales.
    pub fn new(parts: InteractionParts) -> Result<Self, String> {
        let InteractionParts {
            din,
            rank,
            dout,
            at,
            mu,
            sd,
            p,
            r,
            o,
        } = parts;
        if din == 0 || rank == 0 || dout == 0 {
            return Err(format!(
                "an interaction block needs positive sizes (din {din}, rank {rank}, dout {dout})"
            ));
        }
        if at.checked_add(dout).is_none_or(|e| e > din) {
            return Err(format!(
                "the output columns {at}..{at}+{dout} do not fit a state of width {din}"
            ));
        }
        for (name, a, want) in [
            ("mu", &mu, din),
            ("sd", &sd, din),
            ("P", &p, din * rank),
            ("R", &r, din * rank),
            ("O", &o, rank * dout),
        ] {
            if a.len() != want {
                return Err(format!("{name} has {} entries, expected {want}", a.len()));
            }
            if let Some(i) = a.iter().position(|x| !x.is_finite()) {
                return Err(format!("{name} has a non-finite entry at {i}"));
            }
        }
        if let Some(i) = sd.iter().position(|&x| x <= 0.0) {
            return Err(format!("sd must be positive (entry {i} is {})", sd[i]));
        }
        Ok(Interaction {
            din,
            rank,
            dout,
            at,
            mu,
            sd,
            p,
            r,
            o,
        })
    }

    pub fn din(&self) -> usize {
        self.din
    }
    pub fn rank(&self) -> usize {
        self.rank
    }
    pub fn dout(&self) -> usize {
        self.dout
    }
    /// The first state column the output is added to.
    pub fn at(&self) -> usize {
        self.at
    }
    pub fn parts(&self) -> InteractionParts {
        InteractionParts {
            din: self.din,
            rank: self.rank,
            dout: self.dout,
            at: self.at,
            mu: self.mu.clone(),
            sd: self.sd.clone(),
            p: self.p.clone(),
            r: self.r.clone(),
            o: self.o.clone(),
        }
    }
    pub(crate) fn sd(&self) -> &[f64] {
        &self.sd
    }
    pub(crate) fn p(&self) -> &[f64] {
        &self.p
    }
    pub(crate) fn r(&self) -> &[f64] {
        &self.r
    }
    pub(crate) fn o(&self) -> &[f64] {
        &self.o
    }

    /// The standardised state `s` and the two projections `s P`, `s R` of one state row.
    pub(crate) fn factors(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        debug_assert_eq!(x.len(), self.din);
        let m = self.rank;
        let s: Vec<f64> = x
            .iter()
            .zip(&self.mu)
            .zip(&self.sd)
            .map(|((x, mu), sd)| (x - mu) / sd)
            .collect();
        let (mut a1, mut a2) = (vec![0.0; m], vec![0.0; m]);
        for (i, &si) in s.iter().enumerate() {
            if si != 0.0 {
                let (pr, rr) = (&self.p[i * m..(i + 1) * m], &self.r[i * m..(i + 1) * m]);
                a1.iter_mut().zip(pr).for_each(|(a, w)| *a += si * w);
                a2.iter_mut().zip(rr).for_each(|(a, w)| *a += si * w);
            }
        }
        (s, a1, a2)
    }

    /// `z O` for the products `z` (rank).
    pub(crate) fn project(&self, z: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.dout];
        for (k, &zk) in z.iter().enumerate() {
            if zk != 0.0 {
                let row = &self.o[k * self.dout..(k + 1) * self.dout];
                out.iter_mut().zip(row).for_each(|(o, w)| *o += zk * w);
            }
        }
        out
    }

    /// The block's output `o` (dout) for one state row `x` (din).
    pub fn output(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.din, "a state row of the block's width");
        let (_, a1, a2) = self.factors(x);
        let z: Vec<f64> = a1.iter().zip(&a2).map(|(a, b)| a * b).collect();
        self.project(&z)
    }

    /// Adds the block's output to its columns of one state row, in place.
    pub fn apply(&self, x: &mut [f64]) {
        let o = self.output(x);
        x[self.at..self.at + self.dout]
            .iter_mut()
            .zip(&o)
            .for_each(|(a, b)| *a += b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts() -> InteractionParts {
        InteractionParts {
            din: 3,
            rank: 2,
            dout: 2,
            at: 1,
            mu: vec![1.0, 0.0, -1.0],
            sd: vec![2.0, 1.0, 0.5],
            p: vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            r: vec![0.0, 1.0, 1.0, 0.0, 2.0, -1.0],
            o: vec![1.0, 2.0, -1.0, 0.5],
        }
    }

    #[test]
    fn output_is_the_product_of_two_projections_by_hand() {
        let b = Interaction::new(parts()).unwrap();
        // x = [3, 2, 0]: s = [1, 2, 2]; s P = [1 + 2, 2 + 2] = [3, 4]; s R = [2 + 4, 1 - 2] = [6, -1]
        // z = [18, -4]; z O = [18 + 4, 36 - 2] = [22, 34]
        let x = [3.0, 2.0, 0.0];
        assert_eq!(b.output(&x), vec![22.0, 34.0]);
        let mut y = x;
        b.apply(&mut y);
        assert_eq!(y, [3.0, 24.0, 34.0], "added to columns 1..3 only");
    }

    #[test]
    fn a_zero_output_map_is_the_identity() {
        let mut p = parts();
        p.o = vec![0.0; 4];
        let b = Interaction::new(p).unwrap();
        let mut x = [0.3, -1.2, 5.0];
        b.apply(&mut x);
        assert_eq!(x, [0.3, -1.2, 5.0]);
    }

    #[test]
    fn malformed_parts_are_refused() {
        let bad = |f: &dyn Fn(&mut InteractionParts), what: &str| {
            let mut p = parts();
            f(&mut p);
            let e = Interaction::new(p).unwrap_err();
            assert!(e.contains(what), "{e} should mention {what}");
        };
        bad(&|p| p.rank = 0, "positive sizes");
        bad(&|p| p.at = 2, "do not fit");
        bad(&|p| p.at = usize::MAX, "do not fit");
        bad(&|p| p.mu.pop().map(|_| ()).unwrap(), "mu has 2");
        bad(&|p| p.p.push(0.0), "P has 7");
        bad(&|p| p.r[1] = f64::NAN, "R has a non-finite");
        bad(&|p| p.o[0] = f64::INFINITY, "O has a non-finite");
        bad(&|p| p.sd[1] = 0.0, "sd must be positive");
        bad(&|p| p.sd[2] = -1.0, "sd must be positive");
        assert_eq!(Interaction::new(parts()).unwrap().parts(), parts());
    }
}
