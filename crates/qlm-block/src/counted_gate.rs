//! **Counted gate.** A context-dependent mixture weight λ estimated by counting: how often, in
//! a context, the next word was one a read could give. Keys are the caller's (a sequence of
//! components: the research uses the last two words and the question type); the tables are
//! data, counted by the caller from independent text.
//!
//! λ(key) = (h + s·λc) / (n + s), with λc = (hc + a) / (nc + a + b) the estimate of the coarser
//! key (the first `coarse_len` components), whose counts are the sums over the fine keys that
//! share it: a hierarchical back-off. A read applies where λ ≥ `min_lam`.
//!
//! Reference: `q-lm-arch/v6/numread.py` (`NumReadBackend.lam`, `lam_bool`).

use std::collections::HashMap;

/// The gate's parameters (no defaults: the caller states them).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateParams {
    /// Prior hits and misses of the coarse estimate.
    pub a: f64,
    pub b: f64,
    /// Strength of the coarse estimate as a prior on the fine one.
    pub s: f64,
    /// Components of the coarse key.
    pub coarse_len: usize,
    /// The read applies where λ ≥ min_lam.
    pub min_lam: f64,
}

/// Counts: key → (occurrences, hits).
#[derive(Clone, Debug, PartialEq)]
pub struct CountedGate {
    params: GateParams,
    fine: HashMap<Vec<String>, (f64, f64)>,
    coarse: HashMap<Vec<String>, (f64, f64)>,
}

impl CountedGate {
    /// From (key, n, hits) entries; the coarse counts are summed from them. Repeated keys add.
    pub fn from_counts(
        entries: impl IntoIterator<Item = (Vec<String>, f64, f64)>,
        params: GateParams,
    ) -> Result<Self, String> {
        let p = params;
        if !(p.a >= 0.0 && p.b >= 0.0 && p.a + p.b > 0.0 && p.s > 0.0 && p.min_lam >= 0.0) {
            return Err("a, b >= 0 with a + b > 0, s > 0 and min_lam >= 0".into());
        }
        let mut fine: HashMap<Vec<String>, (f64, f64)> = HashMap::new();
        let mut coarse: HashMap<Vec<String>, (f64, f64)> = HashMap::new();
        for (k, n, h) in entries {
            if !(n >= 0.0 && h >= 0.0 && h <= n) {
                return Err(format!(
                    "counts of {k:?}: need 0 <= hits <= n, got {h} of {n}"
                ));
            }
            if k.len() < p.coarse_len {
                return Err(format!("key {k:?} is shorter than the coarse key"));
            }
            let c = coarse.entry(k[..p.coarse_len].to_vec()).or_default();
            c.0 += n;
            c.1 += h;
            let f = fine.entry(k).or_default();
            f.0 += n;
            f.1 += h;
        }
        Ok(CountedGate {
            params,
            fine,
            coarse,
        })
    }

    pub fn params(&self) -> GateParams {
        self.params
    }

    /// λ of a key (unseen keys back off to their coarse key, then to a / (a + b)).
    pub fn lam<S: AsRef<str>>(&self, key: &[S]) -> f64 {
        let p = &self.params;
        let k: Vec<String> = key.iter().map(|s| s.as_ref().to_string()).collect();
        let (nc, hc) = (k.get(..p.coarse_len))
            .and_then(|c| self.coarse.get(c))
            .copied()
            .unwrap_or((0.0, 0.0));
        let lc = (hc + p.a) / (nc + p.a + p.b);
        let (n, h) = self.fine.get(&k).copied().unwrap_or((0.0, 0.0));
        (h + p.s * lc) / (n + p.s)
    }

    /// λ, if the read applies (λ ≥ min_lam).
    pub fn open<S: AsRef<str>>(&self, key: &[S]) -> Option<f64> {
        let l = self.lam(key);
        (l >= self.params.min_lam).then_some(l)
    }

    pub fn len(&self) -> usize {
        self.fine.len()
    }
    pub fn is_empty(&self) -> bool {
        self.fine.is_empty()
    }
    /// Estimated bytes of the tables (entries and key strings).
    pub fn nbytes(&self) -> usize {
        let entry = |k: &Vec<String>| {
            std::mem::size_of::<(Vec<String>, (f64, f64))>()
                + k.iter()
                    .map(|s| std::mem::size_of::<String>() + s.len())
                    .sum::<usize>()
        };
        self.fine.keys().map(entry).sum::<usize>() + self.coarse.keys().map(entry).sum::<usize>()
    }
}
