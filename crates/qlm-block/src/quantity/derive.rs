//! Derivations over quantity state: enumerated and executed by the engine, scored by a policy.

use super::QuantityState;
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
    pub op: Option<AluOp>,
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
}

impl DeriveConfig {
    pub fn check(&self) -> Result<(), String> {
        if let Some(op) = self.ops.iter().find(|op| op.arity() != 2) {
            return Err(format!("{op} is not a binary operation"));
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
    /// op(a, b), or None if the ALU refuses it or it is out of bounds at this level.
    fn apply(&mut self, op: AluOp, a: &Value, b: &Value, level: usize) -> Option<Value> {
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
    cfg.check()?;
    let recs = &state.records;
    let mut items: Vec<Derivation> = recs
        .iter()
        .enumerate()
        .map(|(i, r)| Derivation {
            value: r.value.clone(),
            level: 0,
            op: None,
            operands: vec![Operand::Record(i)],
            used: vec![i],
            last_sentence: r.sentence,
        })
        .collect();
    let mut scores = Vec::new();
    let mut b = Builder {
        alu,
        cfg,
        refused: 0,
    };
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
        for i in 0..recs.len() {
            for k in 0..recs.len() {
                if i == k {
                    continue;
                }
                let (a, c) = (&recs[i], &recs[k]);
                for &op in &cfg.ops {
                    if let Some(v) = b.apply(op, &a.value, &c.value, 1) {
                        let mut used = vec![i, k];
                        used.sort_unstable();
                        items.push(Derivation {
                            value: v,
                            level: 1,
                            op: Some(op),
                            operands: vec![Operand::Record(i), Operand::Record(k)],
                            used,
                            last_sentence: a.sentence.max(c.sentence),
                        });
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
            for (k, c) in recs.iter().enumerate() {
                if items[ix].used.contains(&k) {
                    continue;
                }
                for &op in &cfg.ops {
                    for item_first in [true, false] {
                        let p = &items[ix];
                        let v = if item_first {
                            b.apply(op, &p.value, &c.value, level)
                        } else {
                            b.apply(op, &c.value, &p.value, level)
                        };
                        let Some(v) = v else { continue };
                        let (d, r) = (Operand::Derived(ix), Operand::Record(k));
                        let mut used = p.used.clone();
                        used.push(k);
                        used.sort_unstable();
                        let last_sentence = p.last_sentence.max(c.sentence);
                        items.push(Derivation {
                            value: v,
                            level,
                            op: Some(op),
                            operands: if item_first { vec![d, r] } else { vec![r, d] },
                            used,
                            last_sentence,
                        });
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
