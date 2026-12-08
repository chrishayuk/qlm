//! Derivations over quantity state: enumerated and executed by the engine, scored by a policy.

use super::transform::Transform;
use super::QuantityState;
use crate::invoke::Invocable;
use crate::readout::pairwise_sum;
use qlm_alu::{Alu, AluOp, ErrorClass, Value};
use std::ops::Range;

/// An operand of a derivation: a record of the state, or an earlier derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    Record(usize),
    Derived(usize),
}

/// One derivation: a record (level 0, no operation) or an operation over two operands.
#[derive(Clone, Debug, PartialEq)]
pub struct Derivation {
    pub value: Value,
    pub level: usize,
    pub op: Option<Transform>,
    pub operands: Vec<Operand>,
    /// The records it uses, ascending.
    pub used: Vec<usize>,
    /// The latest sentence among the records it uses.
    pub last_sentence: usize,
}

/// Scores derivations. The engine calls it once per level with every item so far and the range
/// of the new level's items; it returns one score per new item (log-linear: P ∝ exp(score)).
/// The policy is the learned, experimental part; the engine never scores by itself.
pub trait DerivationPolicy {
    fn score(
        &mut self,
        state: &QuantityState,
        items: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, String>;
}

/// Which derivations are enumerated. There are no defaults: the caller states every bound.
#[derive(Clone, Debug)]
pub struct DeriveConfig {
    /// The operations, in enumeration order (binary ALU operations).
    pub ops: Vec<AluOp>,
    /// Deepest level (0: records only).
    pub depth: usize,
    /// Items of a level extended to the next (the best by score; ties in enumeration order).
    pub beam: usize,
    /// Results with |v| above this bound are not items, from level `bound_from` on.
    pub max_abs: Option<Value>,
    pub bound_from: usize,
    /// Acquired capabilities offered after the ALU operations, in this order (empty: ALU only).
    /// Each is binary (two inputs, one output).
    pub capabilities: Vec<Invocable>,
}

impl DeriveConfig {
    pub fn check(&self) -> Result<(), String> {
        if let Some(op) = self.ops.iter().find(|op| op.arity() != 2) {
            return Err(format!("{op} is not a binary operation"));
        }
        for c in &self.capabilities {
            if c.arity() != 2 {
                return Err(format!(
                    "capability {} is not binary with one output",
                    c.name
                ));
            }
            c.check()?;
        }
        if self
            .max_abs
            .as_ref()
            .is_some_and(|m| m.as_rational().is_none())
        {
            return Err("max_abs must be a number".into());
        }
        Ok(())
    }
}

/// Every derivation of a state, its score and its probability.
#[derive(Clone, Debug, PartialEq)]
pub struct Derivations {
    pub items: Vec<Derivation>,
    pub scores: Vec<f64>,
    pub probs: Vec<f64>,
    /// Applications the ALU refused for a caller bound (not counted: invalid ones such as a
    /// zero divisor, which are never derivations).
    pub refused: usize,
}

impl Derivations {
    /// P(value): the probabilities of the derivations of each value, summed in enumeration
    /// order; values in order of first derivation.
    pub fn values(&self) -> Vec<(Value, f64)> {
        let mut out: Vec<(Value, f64)> = Vec::new();
        let mut at: std::collections::HashMap<Value, usize> = std::collections::HashMap::new();
        for (d, &p) in self.items.iter().zip(&self.probs) {
            match at.get(&d.value) {
                Some(&i) => out[i].1 += p,
                None => {
                    at.insert(d.value.clone(), out.len());
                    out.push((d.value.clone(), p));
                }
            }
        }
        out
    }
}

fn too_large(v: &Value, max: &Option<Value>) -> bool {
    match (max, v.as_rational()) {
        (Some(m), Some(r)) => {
            let m = m.as_rational().expect("checked");
            num_traits::Signed::abs(&r) > m
        }
        _ => false,
    }
}

struct Builder<'a> {
    alu: &'a Alu,
    cfg: &'a DeriveConfig,
    refused: usize,
}

impl Builder<'_> {
    /// The transformations in enumeration order: the ALU operations, then the capabilities.
    fn transforms(&self) -> Vec<(Transform, Option<usize>)> {
        let alu = self.cfg.ops.iter().map(|&op| (Transform::Alu(op), None));
        let caps =
            (self.cfg.capabilities.iter().enumerate()).map(|(i, c)| (c.transform(), Some(i)));
        alu.chain(caps).collect()
    }

    /// t(a, b), or None if it is refused or out of bounds at this level.
    fn apply(
        &mut self,
        t: &(Transform, Option<usize>),
        a: &Value,
        b: &Value,
        level: usize,
    ) -> Option<Value> {
        let op = match t {
            (Transform::Alu(op), _) => *op,
            (Transform::Capability { .. }, Some(i)) => {
                let (v, resource) =
                    self.cfg.capabilities[*i].apply(&[a.clone(), b.clone()], self.alu);
                if resource {
                    self.refused += 1;
                }
                return v
                    .filter(|v| level < self.cfg.bound_from || !too_large(v, &self.cfg.max_abs));
            }
            (Transform::Capability { .. }, None) => unreachable!("capabilities carry their index"),
        };
        match self.alu.apply(op, &[a.clone(), b.clone()]) {
            Ok(v) if level >= self.cfg.bound_from && too_large(&v, &self.cfg.max_abs) => None,
            Ok(v) => Some(v),
            Err(e) => {
                if e.class() == ErrorClass::Resource {
                    self.refused += 1;
                }
                None
            }
        }
    }
}

/// Enumerate, execute and score the derivations of `state`.
///
/// Order (the reference's): records; then for each ordered pair (i, k), i ≠ k, each operation;
/// then per level, for each beam item (best first), each unused record k ascending, each
/// operation, the item first then the record first.
pub fn derive(
    state: &QuantityState,
    policy: &mut dyn DerivationPolicy,
    cfg: &DeriveConfig,
    alu: &Alu,
) -> Result<Derivations, String> {
    derive_with(state, policy, cfg, alu, &mut Records(&state.records))
}

/// Where derivations read their operands and write their results: the records' values and
/// sentences, and the value of every earlier item, are read from it; every new item is reported
/// to it in enumeration order. [`Records`] is the state's own record list; the working graph's
/// implementation ([`super::graph::GraphDerivation`]) reads every operand from node attributes
/// and writes each result as a node as soon as it is derived, so later levels consume it there.
pub trait DerivationState {
    fn records(&self) -> usize;
    /// Record `k`'s value and sentence.
    fn record(&self, k: usize) -> Result<(Value, usize), String>;
    /// The value of item `ix` (already reported by `wrote`).
    fn item_value(&self, ix: usize, items: &[Derivation]) -> Result<Value, String>;
    /// A new item, at index `ix`.
    fn wrote(&mut self, ix: usize, d: &Derivation) -> Result<(), String>;
}

/// The records of a [`QuantityState`], with items held in memory.
pub struct Records<'a>(pub &'a [super::Record]);

impl DerivationState for Records<'_> {
    fn records(&self) -> usize {
        self.0.len()
    }
    fn record(&self, k: usize) -> Result<(Value, usize), String> {
        let r = self.0.get(k).ok_or("no such record")?;
        Ok((r.value.clone(), r.sentence))
    }
    fn item_value(&self, ix: usize, items: &[Derivation]) -> Result<Value, String> {
        Ok(items.get(ix).ok_or("no such item")?.value.clone())
    }
    fn wrote(&mut self, _: usize, _: &Derivation) -> Result<(), String> {
        Ok(())
    }
}

/// [`derive`], reading operands from and reporting results to `src` (same enumeration, same
/// scores; the policy still sees `state` for its features).
pub fn derive_with(
    state: &QuantityState,
    policy: &mut dyn DerivationPolicy,
    cfg: &DeriveConfig,
    alu: &Alu,
    src: &mut dyn DerivationState,
) -> Result<Derivations, String> {
    cfg.check()?;
    let n = src.records();
    let mut items: Vec<Derivation> = Vec::with_capacity(n);
    for i in 0..n {
        let (value, sentence) = src.record(i)?;
        let d = Derivation {
            value,
            level: 0,
            op: None,
            operands: vec![Operand::Record(i)],
            used: vec![i],
            last_sentence: sentence,
        };
        src.wrote(i, &d)?;
        items.push(d);
    }
    let mut scores = Vec::new();
    let mut b = Builder {
        alu,
        cfg,
        refused: 0,
    };
    let transforms = b.transforms();
    let mut score = |items: &[Derivation], new: Range<usize>, scores: &mut Vec<f64>| {
        if new.is_empty() {
            return Ok(());
        }
        let s = policy.score(state, items, new.clone())?;
        if s.len() != new.len() {
            return Err(format!(
                "the policy gave {} scores for {} items",
                s.len(),
                new.len()
            ));
        }
        scores.extend(s);
        Ok::<(), String>(())
    };
    score(&items, 0..items.len(), &mut scores)?;
    let mut level_range = items.len()..items.len();
    if cfg.depth >= 1 {
        let start = items.len();
        for i in 0..n {
            for k in 0..n {
                if i == k {
                    continue;
                }
                let (a, c) = (src.record(i)?, src.record(k)?);
                for t in &transforms {
                    if let Some(v) = b.apply(t, &a.0, &c.0, 1) {
                        let mut used = vec![i, k];
                        used.sort_unstable();
                        items.push(Derivation {
                            value: v,
                            level: 1,
                            op: Some(t.0.clone()),
                            operands: vec![Operand::Record(i), Operand::Record(k)],
                            used,
                            last_sentence: a.1.max(c.1),
                        });
                        src.wrote(items.len() - 1, items.last().expect("pushed"))?;
                    }
                }
            }
        }
        level_range = start..items.len();
        score(&items, level_range.clone(), &mut scores)?;
    }
    for level in 2..=cfg.depth {
        let mut order: Vec<usize> = level_range.clone().collect();
        order.sort_by(|&x, &y| {
            (scores[y].partial_cmp(&scores[x])).unwrap_or(std::cmp::Ordering::Equal)
        });
        let start = items.len();
        for &ix in order.iter().take(cfg.beam) {
            for k in 0..n {
                if items[ix].used.contains(&k) {
                    continue;
                }
                let c = src.record(k)?;
                let pv = src.item_value(ix, &items)?;
                for t in &transforms {
                    for item_first in [true, false] {
                        let p = &items[ix];
                        let v = if item_first {
                            b.apply(t, &pv, &c.0, level)
                        } else {
                            b.apply(t, &c.0, &pv, level)
                        };
                        let Some(v) = v else { continue };
                        let (d, r) = (Operand::Derived(ix), Operand::Record(k));
                        let mut used = p.used.clone();
                        used.push(k);
                        used.sort_unstable();
                        let last_sentence = p.last_sentence.max(c.1);
                        items.push(Derivation {
                            value: v,
                            level,
                            op: Some(t.0.clone()),
                            operands: if item_first { vec![d, r] } else { vec![r, d] },
                            used,
                            last_sentence,
                        });
                        src.wrote(items.len() - 1, items.last().expect("pushed"))?;
                    }
                }
            }
        }
        level_range = start..items.len();
        if level_range.is_empty() {
            break;
        }
        score(&items, level_range.clone(), &mut scores)?;
    }
    let probs = softmax(&scores);
    Ok(Derivations {
        items,
        scores,
        probs,
        refused: b.refused,
    })
}

/// exp(s − max) / Σ, the sum in numpy's pairwise order.
fn softmax(s: &[f64]) -> Vec<f64> {
    if s.is_empty() {
        return Vec::new();
    }
    let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = s.iter().map(|&x| (x - m).exp()).collect();
    let z = pairwise_sum(&e);
    e.iter().map(|&x| x / z).collect()
}
