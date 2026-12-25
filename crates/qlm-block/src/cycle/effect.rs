//! The effect transform: a semantic effect ([`crate::effects`]) as a step kind. An update writes new state
//! versions of the bound entities; a query writes a Result. **Output order:** an update's outputs are its new state
//! nodes in role order, `Keep` roles omitted (the Event node is written but is not an output); a query's one output
//! is its Result. Each step reads the state version its own derivation
//! holds (the initial one, or one an earlier step wrote) and records it in its operands, so replay is defined.

use super::types::*;
use super::{normalise, score_checked, Scored, Scorer, Selection};
use super::{LimitError, TransformError};
use crate::effects::{
    apply_versions_counted, state, Applied as Written, Bounds, EffectCapability, Refusal,
};
use qlm_alu::{Alu, BigInt};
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
    pub score: &'a dyn Scorer,
    pub alu: &'a Alu,
}

/// The role bindings: k-permutations of `0..n` in lexicographic order, at most `limit` (refused beyond).
fn permutations(n: usize, k: usize, limit: usize) -> Result<Vec<Vec<usize>>, LimitError> {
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
        Err(LimitError::RoleBindings {
            limit,
            roles: k,
            entities: n,
        })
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
            .filter_map(|(r, n)| {
                crate::effects::number_of(g, &t.effect, n)
                    .ok()
                    .map(|v| (r, v))
            })
            .collect()
    }
}

impl Transform for EffectTransform<'_> {
    fn kind(&self) -> Kind {
        Kind::Effect
    }

    fn scorer(&self) -> &dyn Scorer {
        self.score
    }

    fn propose(
        &self,
        g: &Graph,
        t: &CycleTypes,
        at: &Partial,
        b: &StepBounds,
        allowance: u64,
    ) -> Result<Proposed, TransformError> {
        let limit_of = |work: u64| b.effect.work.min(allowance.saturating_sub(work));
        let mut work = 0u64;
        let what = Scored::Proposal {
            at,
            ops: self.effects.len(),
        };
        let scores = score_checked(self.score, g, t, what)?;
        for e in self.effects {
            e.check().map_err(TransformError::Effect)?;
        }
        let entities: Vec<usize> = (0..at.inputs.len())
            .filter(|&k| g.kind(at.inputs[k]) == Some(NodeKind::Entity))
            .collect();
        let numbers = self.numbers(g, t, at);
        let mut out: Vec<Proposal> = Vec::new();
        let mut taken = 0;
        // an effect is eligible when its arity is met and its score is above -inf (a declared exclusion)
        let eligible = |i: usize| {
            self.effects[i].effect.arity <= entities.len() && scores[i] != f64::NEG_INFINITY
        };
        let ranked = Selection::operations(&scores);
        let mut unexamined = 0;
        for (pos, &i) in ranked.iter().enumerate() {
            if taken >= b.effect.top_effects {
                unexamined = ranked[pos..].iter().filter(|&&i| eligible(i)).count();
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
                        Some(Err(err)) => return Err(err.into()),
                        _ => None,
                    });
                    refs.push(Ref::State { entity, version });
                }
                // each definedness test is charged; one stopped by the allowance (not the effect's own bound)
                // ends proposing, spent
                let defined = |n: Option<i64>, work: &mut u64| {
                    let limit = limit_of(*work);
                    let mut w = Work::new(limit);
                    let n = n.map(BigInt::from);
                    let r =
                        e.evaluate_on(n.as_ref(), &values, self.alu, b.effect.store_bits, &mut w);
                    *work += w.used.min(limit);
                    let spent = r.is_err() && w.used >= limit && limit < b.effect.work;
                    (r, spent)
                };
                let spent = |work: u64| Proposed {
                    proposals: vec![],
                    work,
                    spent: true,
                    unexamined: 0,
                };
                match defined(None, &mut work) {
                    (_, true) => return Ok(spent(work)),
                    (Ok(_), _) => mine.push(refs),
                    (Err(Undefined::NoNumber), _) => {
                        for &(r, n) in &numbers {
                            match defined(Some(n), &mut work) {
                                (_, true) => return Ok(spent(work)),
                                (Ok(_), _) => {
                                    let mut with = refs.clone();
                                    with.push(r);
                                    mine.push(with);
                                }
                                _ => {}
                            }
                        }
                    }
                    (Err(_), _) => {}
                }
            }
            if mine.len() > b.effect.max_bindings {
                return Err(LimitError::EffectProposals {
                    limit: b.effect.max_bindings,
                }
                .into());
            }
            if mine.is_empty() {
                continue;
            }
            taken += 1;
            let each = scores[i] - (mine.len() as f64).ln();
            out.extend(mine.into_iter().map(|operands| Proposal {
                offer: None,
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
        Ok(Proposed {
            proposals: out,
            work,
            spent: false,
            unexamined,
        })
    }

    fn apply(
        &self,
        g: &mut Graph,
        t: &CycleTypes,
        at: &Partial,
        p: &Proposal,
        b: &StepBounds,
        allowance: u64,
    ) -> Result<Applied, StepRefusal> {
        let invalid = StepRefusal::invalid;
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
        use crate::effects::EffectNumber;
        let n = match p.operands.get(arity) {
            None => EffectNumber::Absent,
            Some(r) => EffectNumber::Node(
                at.node(r)
                    .ok_or_else(|| invalid("no such number operand"))?,
            ),
        };
        let bounds = Bounds {
            region: b.effect.region,
            max_versions: b.effect.max_versions,
            alu: self.alu,
            store_bits: b.effect.store_bits,
            work: b.effect.work.min(allowance),
        };
        let mut used = 0;
        let written = apply_versions_counted(
            g, &t.effect, cap, &bindings, &previous, n, bounds, &mut used,
        )
        .map_err(|r| StepRefusal {
            reason: match r {
                Refusal::Budget(_) if allowance < b.effect.work && used >= allowance => {
                    RefusalReason::Spent
                }
                r => RefusalReason::Effect(r),
            },
            work: used,
        })?;
        let (results, event) = match written {
            Written::Event { event, states } => {
                (states.into_iter().flatten().collect(), Some(event))
            }
            Written::Answer { result, .. } => (vec![result], None),
        };
        Ok(Applied {
            results,
            event,
            work: used,
            reused: false,
        })
    }
}
