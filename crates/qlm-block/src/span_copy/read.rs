//! Configurable addressing of stored spans and successive reads.
//!
//! Spans are token sets. A query is a weight per token. Read h (h = 0..hops-1):
//! - **match:** m_i = Σ_{w ∈ span i} q(w) for every span not yet read; a span matches when
//!   m_i > 0. With recency r, m_i -= r · (spans after i);
//! - **address:** weights over the matched spans, softmax of m (sum 1);
//! - **gate** (read 0 only, optional): the weights are scaled by 1 - H(weights) / log k, k the
//!   number of matched spans (a fixed value when k = 1): a read that picks out few spans
//!   keeps its mass, a diffuse one loses it;
//! - **later reads** (h >= 1, with the gate): [`LaterReads`] says how much mass they carry.
//!   The reference renormalises each to sum 1 whatever the gate, which is discontinuous at
//!   gate 0: a first read gated to exactly 0 finds nothing and ends the read, while one gated
//!   to 1e-16 seeds a full-size second read. At uniform first-read weights the gate is 0 in
//!   exact arithmetic and a rounding residue of either sign in floating point.
//!   [`LaterReads::Scaled`] scales every later read by the first read's mass (the gate when it
//!   scaled the read), so the whole chain carries the first read's informativeness and the
//!   result is continuous in the gate;
//! - **accumulate:** total_i += rho^h · weight_i;
//! - **next query:** for each addressed span (weight > 0), its tokens not yet seen, weighted by
//!   weight_i · salience(w), summed over spans; spans with weight > 0.5 are marked read.
//!
//! Reference: `q-lm-arch/v6/eptr_backend.py` (`_Session._copy`, the read loop).

use std::collections::{BTreeMap, BTreeSet};

/// Sum in numpy's order (pairwise, blocks of 8 below 128 terms). The gate is 1 - H / log k: at
/// uniform weights it is a rounding residue around 0, and under [`LaterReads::Renormalised`]
/// its sign decides whether the second read happens at all, so the reference's summation order
/// is kept for parity.
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(0.0, |r, &x| r + x);
    }
    if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &x in &a[i..] {
            res += x;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}

/// The sharpness gate of the first read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FirstGate {
    /// No gate (gate reported as 0).
    Off,
    /// Scale the first read by 1 - H / log k; `single` is the gate when one span matches;
    /// `later` is the mass of the later reads.
    Sharpness { single: f64, later: LaterReads },
}

/// The mass of reads h >= 1 under the sharpness gate (no effect without the gate, or at
/// gate 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaterReads {
    /// Each later read sums to 1 (times rho^h), whatever the gate: the reference
    /// (`eptr_backend.py`) exactly. Discontinuous at gate 0, where the gate's sign at uniform
    /// first-read weights is a rounding residue (summed in numpy's order, [`pairwise_sum`]).
    Renormalised,
    /// Each later read sums to the first read's mass (times rho^h): the gate 1 - H / log k
    /// when it scaled the first read (k > 1), else 1 (one matched span is not scaled; its
    /// `single` gate only sets the strength). What the first read found is as informative as
    /// the first read itself. Continuous in the gate; a residue of 1e-16 adds 1e-16 of weight
    /// instead of a full read.
    Scaled,
}

/// The successive read's parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpanReadConfig {
    /// Successive reads (1 = a single read).
    pub hops: usize,
    /// Weight of read h is rho^h.
    pub rho: f64,
    /// Match penalty per span after the addressed one (0 = off).
    pub recency: f64,
    pub gate: FirstGate,
}

impl SpanReadConfig {
    pub fn check(&self) -> Result<(), String> {
        if self.hops == 0 {
            return Err("at least one read".into());
        }
        if !(self.rho >= 0.0 && self.rho.is_finite()) {
            return Err(format!("rho {} must be finite and >= 0", self.rho));
        }
        if !(self.recency >= 0.0 && self.recency.is_finite()) {
            return Err(format!("recency {} must be finite and >= 0", self.recency));
        }
        if let FirstGate::Sharpness { single, .. } = self.gate {
            if !(0.0..=1.0).contains(&single) {
                return Err(format!("single-span gate {single} outside [0, 1]"));
            }
        }
        Ok(())
    }
}

/// The result of a read: accumulated weight per span, and the first read's gate.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadResult {
    pub total: Vec<f64>,
    pub gate: f64,
}

/// Successive reads of `spans` from `query`. `seen` starts as the tokens that may not be added
/// to a later query (the query's own, at least); `read` marks spans that may not be addressed.
pub fn successive_read(
    spans: &[BTreeSet<u32>],
    mut query: BTreeMap<u32, f64>,
    mut seen: BTreeSet<u32>,
    mut read: Vec<bool>,
    salience: &[f64],
    cfg: &SpanReadConfig,
) -> ReadResult {
    let n = spans.len();
    let mut total = vec![0.0; n];
    let mut gate = 0.0;
    // the first read's total weight: the gate when it scaled the read, else 1
    let mut first_mass = 1.0;
    let sal = |w: u32| salience.get(w as usize).copied().unwrap_or(0.0);
    for hop in 0..cfg.hops {
        let mut m = vec![f64::NEG_INFINITY; n];
        for (i, s) in spans.iter().enumerate() {
            if !read[i] {
                m[i] = s.iter().map(|w| query.get(w).copied().unwrap_or(0.0)).sum();
            }
        }
        let ok: Vec<bool> = m.iter().map(|&x| x.is_finite() && x > 0.0).collect();
        if cfg.recency > 0.0 {
            for (i, x) in m.iter_mut().enumerate() {
                *x -= cfg.recency * (n - 1 - i) as f64;
            }
        }
        if !ok.iter().any(|&o| o) {
            break;
        }
        let mx = (0..n)
            .filter(|&i| ok[i])
            .map(|i| m[i])
            .fold(f64::NEG_INFINITY, f64::max);
        let mut wt = vec![0.0; n];
        for i in (0..n).filter(|&i| ok[i]) {
            wt[i] = (m[i] - mx).exp();
        }
        let z = pairwise_sum(&wt);
        for x in &mut wt {
            *x /= z;
        }
        if let (FirstGate::Sharpness { later, .. }, true) = (cfg.gate, hop > 0) {
            if later == LaterReads::Scaled {
                for x in &mut wt {
                    *x *= first_mass;
                }
            }
        }
        if let (FirstGate::Sharpness { single, .. }, 0) = (cfg.gate, hop) {
            let k = ok.iter().filter(|&&o| o).count();
            gate = if k == 1 { single } else { 0.0 };
            if k > 1 {
                let terms: Vec<f64> = wt
                    .iter()
                    .filter(|&&p| p > 0.0)
                    .map(|&p| p * p.ln())
                    .collect();
                let h = -pairwise_sum(&terms);
                gate = (1.0 - h / (k as f64).ln()).max(0.0);
                first_mass = gate;
                for x in &mut wt {
                    *x *= gate;
                }
            }
        }
        let weight = cfg.rho.powf(hop as f64);
        for (t, &w) in total.iter_mut().zip(&wt) {
            *t += weight * w;
        }
        let mut next: BTreeMap<u32, f64> = BTreeMap::new();
        for (i, s) in spans.iter().enumerate() {
            if wt[i] > 0.0 {
                for &w in s.difference(&seen) {
                    *next.entry(w).or_insert(0.0) += wt[i] * sal(w);
                }
            }
        }
        for (r, &w) in read.iter_mut().zip(&wt) {
            *r |= w > 0.5;
        }
        seen.extend(next.keys().copied());
        query = next;
    }
    ReadResult { total, gate }
}
