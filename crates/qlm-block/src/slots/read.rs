//! The learned read: statistics tables (data) that decide when to read the slot memory, which
//! slot class is asked for, and what follows a value read from it.
//!
//! For a context key k (the last `context` tokens, -1 before the start) and an optional
//! condition token c (e.g. the question word of the previous span; the caller decides):
//! - **when:** λ(k) = (hit(k) + a) / (n(k) + a + b), or a fitted λ(k) where the table has one;
//! - **which slot:** P(class | k, c) = (count(class) + 1 / classes) / (total + 1) over the
//!   class counts at (k, c), falling back to (k, none), then to no counts;
//! - **composition:** p_state(v) ∝ weight(v) · P(class(v) | k, c) · exp(β lp(v) - max), and
//!   q = (1 - λ) p_model + λ p_state (linear mixture, floored at 1e-300 in the log domain);
//! - **after a read:** when the previous token was a value read at key k', with continuation
//!   counts C(k', ·) (total N, largest share m): μ = N / (N + post_k) · m², and
//!   q = (1 - μ) q + μ C / N.
//!
//! Reference: `q-lm-arch/v6/state.py` (`_StS._mix`, `_StS._post`; tables from `build_stats`,
//! `lam_em` from `v6/state_em.py`, which stays in the research layer).

use crate::cycle::selection::{Empty, Opens, ReadProposal, Scale, Selection, SelectionError};
use crate::mix::Floor;
use crate::select::{finite_nonneg, Observation, Rates};
use std::collections::{BTreeMap, HashMap};

/// The least probability the slot reads take a logarithm of.
/// Parity policy (declared in code, not model data): kept bit for bit for parity with the delivered models.
/// Migration and deletion condition: [`crate::cycle::selection`]'s "Policies kept for parity".
pub const SLOT_FLOOR: f64 = 1e-300;

/// Context key: the last `context` tokens, -1 for positions before the start.
pub type Key = Vec<i64>;

/// Sparse input statistics, before model construction.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Columns {
    /// Positions where the memory had values to offer after the key.
    pub n: HashMap<Key, f64>,
    /// Of those, positions whose next token was one of the values.
    pub hit: HashMap<Key, f64>,
    /// Fitted λ per key; overrides the count ratio where present.
    pub lam: HashMap<Key, f64>,
}

/// Editable observations for constructing a read or inspecting a legacy file.
pub type ReadTables = Tables<Columns>;

/// Addressed evidence and the class and continuation statistics it governs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tables<G> {
    pub context: usize,
    pub gate: G,
    /// Pseudo-counts of the count ratio.
    pub a: f64,
    pub b: f64,
    /// Class counts of the hits per (key, condition).
    pub classes: HashMap<(Key, Option<u32>), BTreeMap<u32, f64>>,
    /// Number of slot classes (the class prior's 1 / classes).
    pub n_classes: usize,
    /// What followed a value read at the key.
    pub post: HashMap<Key, BTreeMap<u32, f64>>,
    /// Evidence constant of the post-read continuation; 0 turns it off.
    pub post_k: f64,
    /// Weight of the model's own log-probability in p_state; 0 turns it off.
    pub beta: f64,
}

impl std::ops::Deref for ReadTables {
    type Target = Columns;
    fn deref(&self) -> &Columns {
        &self.gate
    }
}
impl std::ops::DerefMut for ReadTables {
    fn deref_mut(&mut self) -> &mut Columns {
        &mut self.gate
    }
}

impl<G> Tables<G> {
    pub(crate) fn with_gate<T>(self, gate: T) -> Tables<T> {
        let Self {
            context,
            a,
            b,
            classes,
            n_classes,
            post,
            post_k,
            beta,
            gate: _,
        } = self;
        Tables {
            context,
            gate,
            a,
            b,
            classes,
            n_classes,
            post,
            post_k,
            beta,
        }
    }
}

impl ReadTables {
    pub fn check(&self) -> Result<(), String> {
        if self.context == 0 {
            return Err("a context key needs at least one token".into());
        }
        if self.n_classes == 0 {
            return Err("at least one slot class".into());
        }
        finite_nonneg(self.a, "a")?;
        finite_nonneg(self.b, "b")?;
        finite_nonneg(self.post_k, "post_k")?;
        if !self.beta.is_finite() {
            return Err(format!("beta {} must be finite", self.beta));
        }
        if self.a + self.b <= 0.0 {
            return Err("a + b must be > 0 (λ of an unseen key)".into());
        }
        let keys = self
            .n
            .keys()
            .chain(self.hit.keys())
            .chain(self.lam.keys())
            .chain(self.post.keys())
            .chain(self.classes.keys().map(|(k, _)| k));
        for k in keys {
            if k.len() != self.context {
                return Err(format!("key {k:?} is not {} tokens", self.context));
            }
        }
        if let Some((k, l)) = self.lam.iter().find(|(_, &l)| !(0.0..=1.0).contains(&l)) {
            return Err(format!("λ {l} at {k:?} outside [0, 1]"));
        }
        let counts = self
            .n
            .values()
            .chain(self.hit.values())
            .chain(self.classes.values().flat_map(|c| c.values()))
            .chain(self.post.values().flat_map(|c| c.values()));
        for &c in counts {
            finite_nonneg(c, "count")?;
        }
        Ok(())
    }
}

impl<G> Tables<G> {
    /// The key of a history.
    pub fn key(&self, history: &[u32]) -> Key {
        let n = history.len();
        (0..self.context)
            .map(|i| {
                let back = self.context - i;
                if back <= n {
                    history[n - back] as i64
                } else {
                    -1
                }
            })
            .collect()
    }
}

impl ReadTables {
    fn observation(&self, key: &Key) -> Observation {
        Observation {
            total: self.n.get(key).copied().unwrap_or(0.),
            hits: self.hit.get(key).copied().unwrap_or(0.),
            fitted: self.lam.get(key).copied(),
        }
    }

    // The three sparse checkpoint columns may have different support.
    // Preserve every address, including one with only a fitted weight.
    pub(crate) fn rates(&self) -> Result<Rates<i64>, String> {
        let keys = self
            .n
            .keys()
            .chain(self.hit.keys().filter(|k| !self.n.contains_key(*k)))
            .chain(
                self.lam
                    .keys()
                    .filter(|k| !self.n.contains_key(*k) && !self.hit.contains_key(*k)),
            );
        Rates::compile((self.a, self.b), keys.map(|k| (k, self.observation(k))))
    }

    /// Inspect one observation of editable checkpoint data. The composed
    /// model compiles the same observations once during construction.
    pub fn lam(&self, key: &Key) -> f64 {
        self.observation(key).weight((self.a, self.b))
    }
}

impl<G> Tables<G> {
    /// The class counts used at (key, condition), with the fallback to no condition.
    pub fn class_counts(&self, key: &Key, cond: Option<u32>) -> Option<&BTreeMap<u32, f64>> {
        let nonempty = |c: &&BTreeMap<u32, f64>| !c.is_empty();
        self.classes
            .get(&(key.clone(), cond))
            .filter(nonempty)
            .or_else(|| self.classes.get(&(key.clone(), None)).filter(nonempty))
    }

    pub(crate) fn proposal(
        &self,
        lp: &[f64],
        weights: &[(u32, f64)],
        slot_of: &[u32],
        key: &Key,
        cond: Option<u32>,
        lam: f64,
    ) -> Result<Option<ReadProposal>, SelectionError> {
        let cc = self.class_counts(key, cond);
        let tot: f64 = cc.map(|c| c.values().sum()).unwrap_or(0.0);
        let inv = 1.0 / self.n_classes as f64;
        let mut ids = Vec::new();
        let mut ps = Vec::new();
        for &(v, w) in weights {
            if (v as usize) >= lp.len() {
                continue;
            }
            let class = slot_of.get(v as usize).copied().unwrap_or(u32::MAX);
            let c = cc.and_then(|c| c.get(&class)).copied().unwrap_or(0.0);
            ids.push(v as usize);
            ps.push(w * ((c + inv) / (tot + 1.0)));
        }
        if self.beta != 0.0 && !ps.is_empty() {
            let z: Vec<f64> = ids.iter().map(|&i| self.beta * lp[i]).collect();
            let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            for (p, zi) in ps.iter_mut().zip(&z) {
                *p *= (zi - m).exp();
            }
        }
        // the weights' total, which the additions are shares of: none (no weights, or none positive) proposes nothing
        let s: f64 = ps.iter().sum();
        if s <= 0.0 {
            return Ok(None);
        }
        let p = ReadProposal::new(
            lam,
            ids.into_iter().zip(ps).collect(),
            Scale::GateOfShare(s),
        )?;
        Ok(Some(p))
    }

    /// The slot reads' selection: always open (a read with no positive weight proposes nothing), each probability
    /// kept at least [`SLOT_FLOOR`] before its logarithm; a continuation with no outcome inside the row still scales
    /// it.
    /// Parity policy (declared in code, not model data): kept bit for bit for parity with the delivered models.
    /// Migration and deletion condition: [`crate::cycle::selection`]'s "Policies kept for parity".
    pub const SELECTION: Selection = Selection {
        opens: Opens::Always,
        floor: Floor::Max(SLOT_FLOOR),
        empty: Empty::Scale,
    };

    /// The post-read continuation of `lp` after a value read at `key` (unchanged when the key
    /// has no continuation counts or post_k is 0: no continuation read). A gate that is not finite is refused.
    pub fn post(&self, lp: &[f64], key: &Key) -> Result<Vec<f64>, SelectionError> {
        let p = self.post_proposal(lp, key)?;
        Self::SELECTION.apply(lp, p.as_ref())
    }
    pub(crate) fn post_proposal(
        &self,
        lp: &[f64],
        key: &Key,
    ) -> Result<Option<ReadProposal>, SelectionError> {
        let Some(pc) = self.post.get(key) else {
            return Ok(None);
        };
        if pc.is_empty() || self.post_k == 0.0 {
            return Ok(None);
        }
        let n: f64 = pc.values().sum();
        let pmax = pc.values().cloned().fold(f64::NEG_INFINITY, f64::max) / n;
        let mu = n / (n + self.post_k) * pmax.powi(2);
        let kept: f64 = pc
            .iter()
            .filter(|(&t, _)| (t as usize) < lp.len())
            .map(|(_, &c)| c)
            .sum();
        let weights = (pc.iter())
            .filter(|(&t, _)| (t as usize) < lp.len())
            .map(|(&t, &c)| (t as usize, c))
            .collect();
        let p = ReadProposal::new(mu, weights, Scale::ShareOfGated(kept))?;
        Ok(Some(p))
    }
}

impl ReadTables {
    /// Approximate bytes of the tables (keys, values and map overhead not counted).
    pub fn nbytes(&self) -> usize {
        let key = self.context * 8;
        let kv = |m: &HashMap<Key, f64>| m.len() * (key + 8);
        let inner = |m: &BTreeMap<u32, f64>| m.len() * 12;
        kv(&self.n)
            + kv(&self.hit)
            + kv(&self.lam)
            + self
                .classes
                .values()
                .map(|c| key + 8 + inner(c))
                .sum::<usize>()
            + self.post.values().map(|c| key + inner(c)).sum::<usize>()
    }
}
