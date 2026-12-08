//! The effect transform: a semantic effect ([`crate::effects`]) as a step kind. An update writes new state
//! versions of the bound entities; a query writes a Result. **Output order:** an update's outputs are its new state
//! nodes in role order, `Keep` roles omitted (the Event node is written but is not an output); a query's one output
//! is its Result. Each step reads the state version its own derivation
//! holds (the initial one, or one an earlier step wrote) and records it in its operands, so replay is defined.

use super::types::*;
use super::{by_score, check_scores, is_rejected, normalise};
use crate::effects::{apply_versions, state, Applied as Written, Bounds, EffectCapability};
use qlm_alu::{Alu, BigInt, Value};
use qlm_program::effect::Refusal as Undefined;
use qlm_program::exec::Work;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind};

/// Effects as a step kind. `score` scores `effects` (one log-score each, −∞ masks). Roles are bound to distinct
/// entity inputs (k-permutations in lexicographic order); the event's number, when the effect reads it, is an
/// integer operand (an input, a constant or an own Result). An effect that is defined on the snapshot without a
/// number is proposed without one. Each effect's proposals share its score uniformly.
pub struct EffectTransform<'a> {
    pub effects: &'a [EffectCapability],
    pub score: Scorer<'a>,
    pub alu: &'a Alu,
}

/// The role bindings: k-permutations of `0..n` in lexicographic order, at most `limit` (refused beyond).
fn permutations(n: usize, k: usize, limit: usize) -> Result<Vec<Vec<usize>>, String> {
    fn rec(
        n: usize,
        k: usize,
        cur: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
        limit: usize,
    ) -> bool {
        if cur.len() == k {
            if out.len() >= limit {
                return false;
            }
            out.push(cur.clone());
            return true;
        }
        for i in 0..n {
            if cur.contains(&i) {
                continue;
            }
            cur.push(i);
            let ok = rec(n, k, cur, out, limit);
            cur.pop();
            if !ok {
                return false;
            }
        }
        true
    }
    let mut out = Vec::new();
    if rec(n, k, &mut Vec::new(), &mut out, limit) {
        Ok(out)
    } else {
        Err(format!(
            "more than {limit} role bindings of {k} roles over {n} entities"
        ))
    }
}

impl EffectTransform<'_> {
    /// Integer operands for the event's number, with their values.
    fn numbers(&self, g: &Graph, t: &CycleTypes, at: &Partial) -> Vec<(Ref, i64)> {
        let mut refs: Vec<(Ref, NodeId)> = Vec::new();
        refs.extend(
            at.inputs
                .iter()
                .enumerate()
                .map(|(k, &n)| (Ref::Input(k), n)),
        );
        refs.extend(
            at.constants
                .iter()
                .enumerate()
                .map(|(c, &n)| (Ref::Constant(c), n)),
        );
        refs.extend(at.results());
        (refs.into_iter())
            .filter(|&(_, n)| !is_rejected(g, n))
            .filter_map(|(r, n)| match g.attr(n, t.quantity.value) {
                Some(Value::Int(v)) => i64::try_from(v.clone()).ok().map(|v| (r, v)),
                _ => None,
            })
            .collect()
    }
}

impl Transform for EffectTransform<'_> {
    fn kind(&self) -> Kind {
        Kind::Effect
    }

    fn propose(
        &self,
        g: &Graph,
        t: &CycleTypes,
        at: &Partial,
        b: &StepBounds,
    ) -> Result<Vec<Proposal>, String> {
        let scores = (self.score)(g, at)?;
        check_scores(&scores, self.effects.len(), "effects")?;
        for e in self.effects {
            e.check().map_err(|r| format!("{r:?}"))?;
        }
        let entities: Vec<usize> = (0..at.inputs.len())
            .filter(|&k| g.kind(at.inputs[k]) == Some(NodeKind::Entity))
            .collect();
        let numbers = self.numbers(g, t, at);
        let mut out: Vec<Proposal> = Vec::new();
        let mut taken = 0;
        for i in by_score(&scores) {
            if taken >= b.effect.top_effects {
                break;
            }
            let cap = &self.effects[i];
            let e = &cap.effect;
            if e.arity > entities.len() {
                continue;
            }
            let mut mine: Vec<Vec<Ref>> = Vec::new();
            for roles in permutations(entities.len(), e.arity, b.effect.max_bindings)? {
                let mut refs = Vec::with_capacity(e.arity + 1);
                let mut values = Vec::with_capacity(e.arity);
                for &r in &roles {
                    let entity = entities[r];
                    let version = at.current_version(g, &t.effect, entity);
                    let node = at.version_node(entity, version).flatten();
                    values.push(match node.map(|s| state::state_of_node(g, &t.effect, s)) {
                        Some(Ok(state::State::Value(v))) => Some(BigInt::from(v)),
                        Some(Err(err)) => return Err(format!("{err:?}")),
                        _ => None,
                    });
                    refs.push(Ref::State { entity, version });
                }
                let defined = |n: Option<i64>| {
                    let mut w = Work::new(b.effect.work);
                    let n = n.map(BigInt::from);
                    e.evaluate_on(n.as_ref(), &values, self.alu, b.effect.store_bits, &mut w)
                };
                match defined(None) {
                    Ok(_) => mine.push(refs),
                    Err(Undefined::NoNumber) => {
                        for &(r, n) in &numbers {
                            if defined(Some(n)).is_ok() {
                                let mut with = refs.clone();
                                with.push(r);
                                mine.push(with);
                            }
                        }
                    }
                    Err(_) => {}
                }
            }
            if mine.len() > b.effect.max_bindings {
                return Err(format!(
                    "more than {} proposals of one effect",
                    b.effect.max_bindings
                ));
            }
            if mine.is_empty() {
                continue;
            }
            taken += 1;
            let each = scores[i] - (mine.len() as f64).ln();
            out.extend(mine.into_iter().map(|operands| Proposal {
                kind: Kind::Effect,
                op: cap.id,
                operands,
                log_prob: each,
            }));
        }
        let mut lp: Vec<f64> = out.iter().map(|p| p.log_prob).collect();
        normalise(&mut lp);
        for (p, l) in out.iter_mut().zip(lp) {
            p.log_prob = l;
        }
        Ok(out)
    }

    fn apply(
        &self,
        g: &mut Graph,
        t: &CycleTypes,
        at: &Partial,
        p: &Proposal,
        b: &StepBounds,
    ) -> Result<Applied, StepRefusal> {
        let invalid = |s: &str| StepRefusal::Invalid(s.to_string());
        let cap = (self.effects.iter())
            .find(|c| c.id == p.op)
            .ok_or_else(|| invalid("no effect with the proposal's id"))?;
        let arity = cap.effect.arity;
        if p.operands.len() != arity && p.operands.len() != arity + 1 {
            return Err(invalid("not one operand per role, and at most a number"));
        }
        let (mut bindings, mut previous) = (Vec::new(), Vec::new());
        for r in &p.operands[..arity] {
            let Ref::State { entity, version } = *r else {
                return Err(invalid("a role bound to something other than a state"));
            };
            let node = at.version_node(entity, version);
            bindings.push(
                *at.inputs
                    .get(entity)
                    .ok_or_else(|| invalid("no such input"))?,
            );
            previous.push(node.ok_or_else(|| invalid("no such version"))?);
        }
        let n = match p.operands.get(arity) {
            None => None,
            Some(r) => match at.value(g, &t.quantity, r) {
                Some(Value::Int(v)) => {
                    Some(i64::try_from(v.clone()).map_err(|_| invalid("a number beyond 64 bits"))?)
                }
                _ => return Err(invalid("a number operand without an integer value")),
            },
        };
        let bounds = Bounds {
            region: b.effect.region,
            max_versions: b.effect.max_versions,
            alu: self.alu,
            store_bits: b.effect.store_bits,
            work: b.effect.work,
        };
        let (written, used) = apply_versions(g, &t.effect, cap, &bindings, &previous, n, bounds)
            .map_err(StepRefusal::Effect)?;
        let results = match written {
            Written::Event { states, .. } => states.into_iter().flatten().collect(),
            Written::Answer { result, .. } => vec![result],
        };
        Ok(Applied {
            results,
            work: used,
        })
    }
}
