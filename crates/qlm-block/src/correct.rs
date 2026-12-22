//! **Correct.** Predictive corrections of a base distribution, independent of where their
//! evidence comes from, applied in an explicit order.
//!
//! Two operators:
//! - **additive evidence** on the logits: z'_w = z_w + Σ_i β_i φ_i(w), before the softmax
//!   ([`Evidence`]);
//! - **class-preserving redistribution** of the probabilities, after it:
//!   q_w = P(C_w) · p_w e^{b g_w} / Σ_{u ∈ C_w} p_u e^{b g_u}, which moves mass only within each
//!   class of a fixed partition ([`Classes`]) and leaves every class's total unchanged.
//!
//! Order matters (evidence before the softmax is not the same as a redistribution after it, and
//! redistributions over different partitions do not commute), so a [`Correction`] has two phases with a list
//! each: its evidence terms, applied to the logits in list order, then the softmax, then its
//! redistributions, applied in list order. An evidence term after a redistribution cannot be
//! expressed.
//!
//! Computed in the log domain: log q_w = log p_w + b g_w + log P(C_w) - log Q(C_w), with
//! log P and log Q per-class log-sum-exps, so no class underflows to 0 / 0.

use crate::cycle::selection::{normalise_log, Reduction};

/// A partition of the outcomes into classes: `of[w]` in 0..count.
#[derive(Clone, Debug, PartialEq)]
pub struct Classes {
    of: Vec<u32>,
    count: usize,
}

impl Classes {
    /// Classes of `of.len()` outcomes; every class id is below `count`.
    pub fn new(of: Vec<u32>, count: usize) -> Result<Self, String> {
        if count == 0 {
            return Err("a partition needs at least one class".into());
        }
        if let Some((w, &c)) = of.iter().enumerate().find(|&(_, &c)| c as usize >= count) {
            return Err(format!("outcome {w} has class {c}, outside 0..{count}"));
        }
        Ok(Classes { of, count })
    }
    pub fn of(&self, w: usize) -> usize {
        self.of[w] as usize
    }
    pub fn count(&self) -> usize {
        self.count
    }
    pub fn len(&self) -> usize {
        self.of.len()
    }
    pub fn is_empty(&self) -> bool {
        self.of.is_empty()
    }
}

/// An evidence vector φ over the outcomes: dense, or sparse (absent outcomes are 0).
#[derive(Clone, Debug, PartialEq)]
pub enum Evidence {
    Dense(Vec<f64>),
    Sparse { idx: Vec<usize>, val: Vec<f64> },
}

impl Evidence {
    /// z += beta · φ. Sparse entries are added in their order (repeated outcomes accumulate).
    pub fn add_to(&self, z: &mut [f64], beta: f64) {
        match self {
            Evidence::Dense(phi) => {
                assert_eq!(phi.len(), z.len(), "evidence over another outcome set");
                crate::cycle::selection::add_dense(z, phi, beta);
            }
            Evidence::Sparse { idx, val } => {
                assert_eq!(idx.len(), val.len());
                let terms = idx.iter().zip(val).map(|(&i, &f)| (i, beta * f));
                Reduction::LogScore
                    .accumulate(z, terms, |_, _| {})
                    .expect("sparse outcome outside row");
            }
        }
    }

    fn check(&self, n: usize) -> Result<(), String> {
        match self {
            Evidence::Dense(phi) if phi.len() != n => Err(format!(
                "dense evidence has {} entries for {n} outcomes",
                phi.len()
            )),
            Evidence::Sparse { idx, val } if idx.len() != val.len() => {
                Err("sparse evidence: indices and values differ in length".into())
            }
            Evidence::Sparse { idx, .. } if idx.iter().any(|&i| i >= n) => {
                Err(format!("sparse evidence names an outcome outside 0..{n}"))
            }
            _ => Ok(()),
        }
    }
}

/// One class-preserving redistribution: scores g over the outcomes, strength b.
#[derive(Clone, Debug)]
pub struct Redistribution<'a> {
    pub classes: &'a Classes,
    pub g: &'a [f64],
    pub b: f64,
}

/// An ordered correction: evidence terms (β, φ) on the logits, then the softmax, then
/// redistributions.
#[derive(Clone, Debug, Default)]
pub struct Correction<'a> {
    pub evidence: Vec<(f64, &'a Evidence)>,
    pub redistribute: Vec<Redistribution<'a>>,
}

impl<'a> Correction<'a> {
    /// Check every term against `n` outcomes: evidence and score lengths, class coverage, and
    /// finite coefficients.
    pub fn check(&self, n: usize) -> Result<(), String> {
        for (beta, phi) in &self.evidence {
            if !beta.is_finite() {
                return Err(format!("evidence coefficient {beta} is not finite"));
            }
            phi.check(n)?;
        }
        for r in &self.redistribute {
            if !r.b.is_finite() {
                return Err(format!("redistribution strength {} is not finite", r.b));
            }
            if r.g.len() != n || r.classes.len() != n {
                return Err(format!(
                    "redistribution over {} scores and {} classes for {n} outcomes",
                    r.g.len(),
                    r.classes.len()
                ));
            }
        }
        Ok(())
    }

    /// The corrected log-probabilities from base logits `z` (consumed as the working buffer).
    /// Panics on a term over another number of outcomes ([`Correction::check`] first to get an
    /// error instead).
    pub fn log_probs(&self, mut z: Vec<f64>) -> Vec<f64> {
        for (beta, phi) in &self.evidence {
            phi.add_to(&mut z, *beta);
        }
        normalise_log(&mut z);
        for r in &self.redistribute {
            redistribute_log(&mut z, r);
        }
        z
    }
}

/// Class-preserving redistribution of log-probabilities `lp`, in place.
pub fn redistribute_log(lp: &mut [f64], r: &Redistribution<'_>) {
    assert_eq!(lp.len(), r.g.len());
    assert_eq!(lp.len(), r.classes.len());
    if r.b == 0.0 {
        return;
    }
    let k = r.classes.count();
    // per-class log-sum-exp of lp (P) and of lp + b g (Q), each with its own maximum
    let (mut mp, mut mq) = (vec![f64::NEG_INFINITY; k], vec![f64::NEG_INFINITY; k]);
    for (w, &l) in lp.iter().enumerate() {
        let c = r.classes.of(w);
        mp[c] = mp[c].max(l);
        mq[c] = mq[c].max(l + r.b * r.g[w]);
    }
    let (mut sp, mut sq) = (vec![0.0; k], vec![0.0; k]);
    for (w, &l) in lp.iter().enumerate() {
        let c = r.classes.of(w);
        if mp[c] > f64::NEG_INFINITY {
            sp[c] += (l - mp[c]).exp();
            sq[c] += (l + r.b * r.g[w] - mq[c]).exp();
        }
    }
    let shift: Vec<f64> = (0..k)
        .map(|c| {
            if mp[c] == f64::NEG_INFINITY {
                0.0 // an empty or massless class: nothing to move
            } else {
                (mp[c] + sp[c].ln()) - (mq[c] + sq[c].ln())
            }
        })
        .collect();
    for (w, l) in lp.iter_mut().enumerate() {
        let c = r.classes.of(w);
        if mp[c] > f64::NEG_INFINITY {
            *l += r.b * r.g[w] + shift[c];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evidence_is_added_to_the_logits() {
        let z = vec![0.5, -1.0, 2.0, 0.0];
        let d = Evidence::Dense(vec![1.0, 0.0, -2.0, 3.0]);
        let s = Evidence::Sparse {
            idx: vec![3, 1, 3],
            val: vec![1.0, 2.0, 0.5],
        };
        let c = Correction {
            evidence: vec![(0.5, &d), (-1.0, &s)],
            redistribute: vec![],
        };
        c.check(4).unwrap();
        let want = [0.5 + 0.5, -1.0 - 2.0, 2.0 - 1.0, 0.0 + 1.5 - 1.5];
        let l = qlm_wgraph::linalg::logsumexp(&want);
        let got = c.log_probs(z);
        for (g, w) in got.iter().zip(want) {
            assert!((g - (w - l)).abs() < 1e-15);
        }
    }

    #[test]
    fn redistribution_preserves_class_mass_and_reweights_within_classes() {
        let z = vec![0.3, -0.7, 1.1, 0.0, -2.0, 0.9];
        let cl = Classes::new(vec![0, 1, 0, 1, 2, 0], 4).unwrap(); // class 3 is empty
        let g = vec![1.0, -0.5, 0.0, 2.0, 7.0, -1.0];
        let base = Correction::default().log_probs(z.clone());
        let c = Correction {
            evidence: vec![],
            redistribute: vec![Redistribution {
                classes: &cl,
                g: &g,
                b: 0.8,
            }],
        };
        let lq = c.log_probs(z);
        let (p, q): (Vec<f64>, Vec<f64>) = (
            base.iter().map(|x| x.exp()).collect(),
            lq.iter().map(|x| x.exp()).collect(),
        );
        assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        for k in 0..4 {
            let (pm, qm): (f64, f64) = (0..6)
                .filter(|&w| cl.of(w) == k)
                .fold((0.0, 0.0), |a, w| (a.0 + p[w], a.1 + q[w]));
            assert!((pm - qm).abs() < 1e-15, "class {k}: {pm} vs {qm}");
        }
        // the reference form: q = P(C) p e^{bg} / Σ_C p e^{bg}
        for w in 0..6 {
            let k = cl.of(w);
            let (pm, qm): (f64, f64) =
                (0..6).filter(|&u| cl.of(u) == k).fold((0.0, 0.0), |a, u| {
                    (a.0 + p[u], a.1 + p[u] * (0.8 * g[u]).exp())
                });
            let want = pm * p[w] * (0.8 * g[w]).exp() / qm;
            assert!((q[w] - want).abs() < 1e-15 * want.max(1.0), "{w}");
        }
        // a singleton class keeps its probability exactly
        assert!((lq[4] - base[4]).abs() < 1e-15);
    }

    #[test]
    fn order_is_explicit_and_matters() {
        // evidence then redistribution differs from redistributing the evidence-free
        // distribution; both orders of two redistributions are expressible and differ
        let z = vec![0.0, 1.0, -1.0, 0.5];
        let cl = Classes::new(vec![0, 0, 1, 1], 2).unwrap();
        let (g1, g2) = (vec![1.0, 0.0, 0.0, 2.0], vec![0.0, 3.0, 1.0, 0.0]);
        let r1 = Redistribution {
            classes: &cl,
            g: &g1,
            b: 1.0,
        };
        let r2 = Redistribution {
            classes: &cl,
            g: &g2,
            b: -0.5,
        };
        let a = Correction {
            evidence: vec![],
            redistribute: vec![r1.clone(), r2.clone()],
        }
        .log_probs(z.clone());
        let b = Correction {
            evidence: vec![],
            redistribute: vec![r2, r1],
        }
        .log_probs(z);
        // over one partition two tilts commute (the composition is the tilt by b1 g1 + b2 g2);
        // over different partitions they do not (below)
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-14);
        }
        let e = Evidence::Dense(vec![0.0, 0.0, 3.0, 0.0]);
        let ev_then = Correction {
            evidence: vec![(1.0, &e)],
            redistribute: vec![],
        }
        .log_probs(vec![0.0; 4]);
        // the same tilt as a redistribution cannot move mass between classes
        let cl2 = Classes::new(vec![0, 0, 1, 1], 2).unwrap();
        let g3 = vec![0.0, 0.0, 3.0, 0.0];
        let red = Correction {
            evidence: vec![],
            redistribute: vec![Redistribution {
                classes: &cl2,
                g: &g3,
                b: 1.0,
            }],
        }
        .log_probs(vec![0.0; 4]);
        let class1 = |v: &[f64]| v[2].exp() + v[3].exp();
        assert!((class1(&red) - 0.5).abs() < 1e-15);
        assert!(class1(&ev_then) > 0.9);
        // different partitions: the two orders differ
        let (pa, pb) = (
            Classes::new(vec![0, 0, 1, 1], 2).unwrap(),
            Classes::new(vec![0, 1, 1, 0], 2).unwrap(),
        );
        let (ga, gb) = (vec![2.0, 0.0, 0.0, 0.0], vec![0.0, 0.0, 2.0, 0.0]);
        let ra = Redistribution {
            classes: &pa,
            g: &ga,
            b: 1.0,
        };
        let rb = Redistribution {
            classes: &pb,
            g: &gb,
            b: 1.0,
        };
        let z = vec![0.0, 0.5, -0.5, 1.0];
        let ab = Correction {
            evidence: vec![],
            redistribute: vec![ra.clone(), rb.clone()],
        }
        .log_probs(z.clone());
        let ba = Correction {
            evidence: vec![],
            redistribute: vec![rb, ra],
        }
        .log_probs(z);
        assert!(ab.iter().zip(&ba).any(|(x, y)| (x - y).abs() > 1e-6));
    }

    #[test]
    fn extreme_values_stay_finite() {
        let z = vec![-800.0, -700.0, 0.0, 10.0];
        let cl = Classes::new(vec![0, 0, 1, 1], 2).unwrap();
        let g = vec![500.0, -500.0, 0.0, 0.0];
        let lq = Correction {
            evidence: vec![],
            redistribute: vec![Redistribution {
                classes: &cl,
                g: &g,
                b: 2.0,
            }],
        }
        .log_probs(z);
        assert!(lq.iter().all(|x| x.is_finite()), "{lq:?}");
        let mass0 = lq[0].exp() + lq[1].exp();
        assert!((0.0..1e-250).contains(&mass0));
    }

    #[test]
    fn invalid_terms_are_refused() {
        let cl = Classes::new(vec![0, 1], 2).unwrap();
        assert!(Classes::new(vec![0, 2], 2).is_err());
        assert!(Classes::new(vec![], 0).is_err());
        let d3 = Evidence::Dense(vec![0.0; 3]);
        let bad_idx = Evidence::Sparse {
            idx: vec![2],
            val: vec![1.0],
        };
        let ragged = Evidence::Sparse {
            idx: vec![0, 1],
            val: vec![1.0],
        };
        for ev in [&d3, &bad_idx, &ragged] {
            let c = Correction {
                evidence: vec![(1.0, ev)],
                redistribute: vec![],
            };
            assert!(c.check(2).is_err());
        }
        let ok = Evidence::Dense(vec![0.0; 2]);
        let c = Correction {
            evidence: vec![(f64::NAN, &ok)],
            redistribute: vec![],
        };
        assert!(c.check(2).is_err());
        let g = vec![0.0; 3];
        let c = Correction {
            evidence: vec![],
            redistribute: vec![Redistribution {
                classes: &cl,
                g: &g,
                b: 1.0,
            }],
        };
        assert!(c.check(2).is_err());
    }
}
