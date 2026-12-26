//! The numeric read's derivations on the one cycle driver (T1.2c): the records are the cycle's inputs, the supplied
//! operations and the acquired capabilities are one operation list (library entries, one identity), bound
//! exhaustively ([`Binding::Exhaustive`]) and scored after execution by the derivation policy
//! ([`Search::EXHAUSTIVE`]) through the cycle's policy hook ([`crate::cycle::PolicyHook`]). This module is the call.

use super::derive::{softmax, Derivations, DeriveConfig};
use super::graph::{link_candidates, QuantityTypes};
use super::QuantityState;
use crate::cycle::{
    run_cycle, Binding, CycleConfig, CycleTypes, DenseBounds, DerivationPolicy, EffectBounds,
    InvokeBounds, InvokeTransform, Kind, Partial, PolicyHook, ResultBound, Search, Status,
    StepBounds, Verdict,
};
use crate::invoke::{Bindings, Invocable};
use qlm_alu::Alu;
use qlm_program::capability::Id;
use qlm_program::template::ContentHasher as Hasher;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, StateBudgets};

/// What [`derivation_id`] hashes: change it when a field is added or its meaning changes.
pub const DERIVATION_SEMANTICS: &str =
    "qlm.quantity.derivations/1: the cycle configuration's id; each operation's \
     entry id, in offer order; max_abs (its exact text, or none); bound_from";

// Search reports with configurable offers need their own identity. Fixed
// ALU-only reports retain the original representation within this engine.
const OFFER_SEARCH: &str = "qlm.quantity.derivations/2: cycle, ordered offers, max_abs, bound_from";

/// The operations a derivation is offered, in order: the supplied ALU operations (library entries), then the acquired
/// capabilities. The one list the run, its id and its budgets are taken from.
pub(crate) fn operations(cfg: &DeriveConfig) -> Result<Vec<Invocable>, String> {
    let supplied = super::supplied::set()?;
    let mut ops = Vec::with_capacity(cfg.ops.len() + cfg.capabilities.len());
    for &op in &cfg.ops {
        let e = (supplied.get(op)).ok_or_else(|| {
            format!(
                "{} is not an operation a derivation can be offered",
                op.name()
            )
        })?;
        ops.push(e.clone());
    }
    ops.extend(cfg.capabilities.iter().cloned());
    Ok(ops)
}

/// What a derivation set names as its search ([`Derivations::search`]): everything that decides which derivations
/// exist, namely the cycle configuration (strategy and every bound), the operations offered (including configurable limits, in order)
/// and the result bound. Not the policy (named apart) nor the inputs.
pub(crate) fn derivation_id(cfg: &DeriveConfig) -> Result<Id, String> {
    let fixed = cfg.capabilities.is_empty();
    let mut h = Hasher::new(if fixed {
        DERIVATION_SEMANTICS
    } else {
        OFFER_SEARCH
    });
    h.id(derivation_config(cfg).content_id());
    let ops = operations(cfg)?;
    if !fixed {
        h.n(ops.len() as u64);
    }
    for op in ops {
        h.id(if fixed {
            op.id
        } else {
            op.offer_id().ok_or("invalid capability offer")?
        });
    }
    match &cfg.max_abs {
        Some(v) => h.text(&v.to_string()),
        None => h.text(""),
    }
    h.n(cfg.bound_from as u64);
    Ok(h.finish())
}

/// The numeric read's derivation search: the one definition of its strategy.
pub(crate) const DERIVATION_SEARCH: Search = Search::EXHAUSTIVE;

/// The derivation search as the driver's data: the one configuration the run uses and a read-back names. Expansions
/// and work are the caller's (`DeriveConfig::max_expansions`, `max_work`), on the invoke account; the effect and
/// dense kinds do not run and their accounts are 0. The invoke, effect and dense step bounds are unused by exhaustive
/// binding and stated as zero.
pub(crate) fn derivation_config(cfg: &DeriveConfig) -> CycleConfig {
    let by_invoke = |n: u64| {
        let mut a = [0u64; 3];
        a[Kind::Invoke.index()] = n;
        a
    };
    CycleConfig {
        search: DERIVATION_SEARCH,
        max_steps: cfg.depth,
        beam: cfg.beam,
        max_branches: 1,
        max_rejected_nodes: 0,
        max_expansions: by_invoke(cfg.max_expansions),
        max_work: by_invoke(cfg.max_work),
        kind_log_prior: [0.0; 3],
        step: StepBounds {
            // one Result node, its operand edges and the identity revision each operand may pin
            region: StateBudgets {
                max_nodes: 1,
                max_edges: 2 * (1 + crate::cycle::identity::PINS_PER_DEPENDENCY),
                max_dense_values: 0,
            },
            invoke: InvokeBounds {
                top_caps: 0,
                max_operands: 0,
                max_bindings: 0,
                bindings: Bindings::Distinct,
            },
            effect: EffectBounds {
                top_effects: 0,
                max_bindings: 0,
                max_versions: 0,
                store_bits: 0,
                work: 0,
                region: StateBudgets {
                    max_nodes: 0,
                    max_edges: 0,
                    max_dense_values: 0,
                },
            },
            dense: DenseBounds {
                top_maps: 0,
                max_operands: 0,
            },
        },
    }
}

/// This low-level cycle writes incrementally. An error can leave intermediate
/// results on the graph. Callers sharing a graph must scope the records, fresh
/// goal and cycle together and discard that region on refusal.
///
/// Derivations over the quantity state held by the graph: the records' Quantity nodes are the cycle's inputs; each
/// derived value is written as a Result node as it is applied, and later steps read it there; the goal is linked to
/// every item (records included) by its probability (softmax over the policy's scores). Returns the derivation set
/// (the policy's view) and each item's node. Supply a fresh Goal for
/// each read. Its ordered candidates and input count belong to that read
/// even after its last holder has released it.
#[allow(clippy::too_many_arguments)]
pub fn derive_on_graph(
    state: &QuantityState,
    policy: &mut dyn DerivationPolicy,
    cfg: &DeriveConfig,
    alu: &Alu,
    g: &mut Graph,
    t: &QuantityTypes,
    records: &[NodeId],
    goal: NodeId,
) -> Result<(Derivations, Vec<NodeId>), String> {
    cfg.check()?;
    if g.kind(goal) != Some(qlm_wgraph::NodeKind::Goal)
        || super::graph::has_numeric_read(g, t, goal)
        || g.relation_edges(goal, t.candidate).next().is_some()
    {
        return Err("a derivation read requires a fresh Goal".into());
    }
    let ops = operations(cfg)?;
    let hook = PolicyHook::new(state, policy, &ops, g, t, records)?;
    let mut refused = 0;
    let ran = derivation_config(cfg);
    // nothing to offer: the records are the only items (no cycle runs, so its budgets are unused)
    if cfg.depth > 0 && !ops.is_empty() {
        // the types every composed session interned at its start: no new type name
        let ct = g
            .try_typed(
                u64::from(qlm_wgraph::basics::TypeId::MAX) + 1,
                &mut qlm_wgraph::WriteWork::default(),
                |mut w| CycleTypes::declare_in(&mut w, crate::compose::SESSION_EFFECT_ROLES),
            )
            .map_err(|e| format!("cycle declaration: {e:?}"))?;
        let tr = InvokeTransform {
            caps: &ops,
            binding: Binding::Exhaustive {
                bound: (cfg.max_abs.clone()).map(|max_abs| ResultBound {
                    max_abs,
                    from_depth: cfg.bound_from,
                }),
                scorer: &hook,
            },
            alu,
        };
        let depth = cfg.depth;
        // every derivation is a candidate answer (the selection decides among them); extend until the depth bound
        let test =
            move |_: &Graph, _: &CycleTypes, _: &[NodeId], at: &Partial| match at.depth() < depth {
                true => Verdict::Continue,
                false => Verdict::Accept,
            };
        let out = run_cycle(g, &ct, None, records, &[], &[&tr], &test, &ran, None)
            .map_err(|e| e.to_string())?; // E2 residue: derive_cycle's own error is a String (DB-2)
        if !matches!(out.status, Status::Reached | Status::Exhausted) {
            return Err(format!("the derivation cycle stopped: {:?}", out.status));
        }
        refused = out.bound_refused_by_kind[Kind::Invoke.index()] as usize;
    }
    let policy = hook.policy_identity();
    let s = hook.into_items();
    let probs = softmax(&s.scores).ok_or_else(|| crate::NO_DISTRIBUTION.to_string())?;
    let d = Derivations {
        items: s.items,
        scores: s.scores,
        probs,
        refused,
        search: derivation_id(cfg)?,
        policy,
    };
    link_candidates(&d, &s.nodes, goal, g, t).map_err(|e| format!("{e:?}"))?;
    Ok((d, s.nodes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlm_alu::AluOp;

    fn base() -> CycleConfig {
        derivation_config(&DeriveConfig {
            ops: vec![AluOp::Add],
            depth: 2,
            beam: 3,
            max_abs: None,
            bound_from: 2,
            capabilities: Vec::new(),
            max_expansions: 10,
            max_work: 100,
        })
    }

    #[test]
    fn every_field_of_the_configuration_is_in_its_id() {
        let id = base().content_id();
        assert_eq!(base().content_id(), id);
        let changes: Vec<fn(&mut CycleConfig)> = vec![
            |c| c.search = Search::PROPOSAL,
            |c| c.max_steps += 1,
            |c| c.beam += 1,
            |c| c.max_branches += 1,
            |c| c.max_rejected_nodes += 1,
            |c| c.max_expansions[0] += 1,
            |c| c.max_expansions[2] += 1,
            |c| c.max_work[1] += 1,
            |c| c.kind_log_prior[1] = -1.0,
            |c| c.step.region.max_nodes += 1,
            |c| c.step.region.max_edges += 1,
            |c| c.step.region.max_dense_values += 1,
            |c| c.step.invoke.top_caps += 1,
            |c| c.step.invoke.max_operands += 1,
            |c| c.step.invoke.max_bindings += 1,
            |c| c.step.invoke.bindings = Bindings::WithRepetition,
            |c| c.step.effect.top_effects += 1,
            |c| c.step.effect.max_bindings += 1,
            |c| c.step.effect.max_versions += 1,
            |c| c.step.effect.store_bits += 1,
            |c| c.step.effect.work += 1,
            |c| c.step.effect.region.max_nodes += 1,
            |c| c.step.dense.top_maps += 1,
            |c| c.step.dense.max_operands += 1,
        ];
        for (i, change) in changes.iter().enumerate() {
            let mut c = base();
            change(&mut c);
            assert_ne!(c.content_id(), id, "change {i} did not change the id");
        }
    }

    #[test]
    fn a_search_with_depth_needs_stated_budgets() {
        let mut cfg = DeriveConfig {
            ops: vec![AluOp::Add],
            depth: 1,
            beam: 1,
            max_abs: None,
            bound_from: 2,
            capabilities: Vec::new(),
            max_expansions: 0,
            max_work: 1,
        };
        assert!(cfg.check().unwrap_err().contains("max_expansions"));
        cfg.max_expansions = 1;
        cfg.max_work = 0;
        assert!(cfg.check().is_err());
        cfg.max_work = 1;
        assert!(cfg.check().is_ok());
        cfg.depth = 0;
        cfg.max_expansions = 0;
        cfg.max_work = 0;
        assert!(cfg.check().is_ok(), "records only: nothing to bound");
        // depth > 0 with no operation offered loads, and its budget is unused (0)
        cfg.depth = 2;
        cfg.ops.clear();
        assert!(cfg.check().is_ok(), "no operations: nothing to bound");
        assert_eq!(crate::compose::numeric_read_max_work(&cfg), Ok(0));
    }

    #[test]
    fn the_work_budget_is_in_steps_from_the_largest_operation_step_bound() {
        let mut cfg = DeriveConfig {
            ops: vec![AluOp::Add, AluOp::Mul],
            depth: 2,
            beam: 1,
            max_abs: None,
            bound_from: 2,
            capabilities: Vec::new(),
            max_expansions: 1,
            max_work: 1,
        };
        let per = (operations(&cfg).unwrap().iter())
            .map(|c| c.work)
            .max()
            .unwrap();
        assert!(per > 0);
        assert_eq!(
            crate::compose::numeric_read_max_work(&cfg),
            Ok(crate::compose::NUMERIC_READ_MAX_EXPANSIONS * per)
        );
        cfg.ops.push(AluOp::Div);
        let per3 = (operations(&cfg).unwrap().iter())
            .map(|c| c.work)
            .max()
            .unwrap();
        assert_eq!(
            crate::compose::numeric_read_max_work(&cfg),
            Ok(crate::compose::NUMERIC_READ_MAX_EXPANSIONS * per3)
        );
    }

    #[test]
    fn a_changed_operation_list_changes_the_derivation_id() {
        let cfg = DeriveConfig {
            ops: vec![AluOp::Add, AluOp::Sub],
            depth: 2,
            beam: 3,
            max_abs: None,
            bound_from: 2,
            capabilities: Vec::new(),
            max_expansions: 10,
            max_work: 100,
        };
        let id = derivation_id(&cfg).unwrap();
        assert_eq!(derivation_id(&cfg).unwrap(), id);
        let mut acquired = cfg.clone();
        let add = super::super::supplied::set()
            .unwrap()
            .get(AluOp::Add)
            .unwrap()
            .clone();
        acquired.capabilities.push(add);
        assert_ne!(
            derivation_id(&acquired).unwrap(),
            id,
            "a capability offered changes the id"
        );
        let mut swapped = cfg.clone();
        swapped.ops.reverse();
        assert_ne!(
            derivation_id(&swapped).unwrap(),
            id,
            "the offer order is in the id"
        );
    }
}
