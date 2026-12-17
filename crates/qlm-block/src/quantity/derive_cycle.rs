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
use crate::invoke::Bindings;
use qlm_alu::Alu;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, StateBudgets};
use std::cell::RefCell;

/// The derivation search as the driver's data. Work and expansions have no account of their own: the enumeration
/// bounds them (inputs × operations, `depth` steps, `beam` parents), as the caller states. The invoke, effect and
/// dense bounds are unused by exhaustive binding and stated as zero.
/// The numeric read's derivation search: the one definition, used by the run and named by what reads its Results back.
pub(crate) const DERIVATION_SEARCH: Search = Search::EXHAUSTIVE;

fn cycle_config(cfg: &DeriveConfig) -> CycleConfig {
    CycleConfig {
        search: DERIVATION_SEARCH,
        max_steps: cfg.depth,
        beam: cfg.beam,
        max_branches: 1,
        max_rejected_nodes: 0,
        max_expansions: [u64::MAX; 3],
        max_work: [u64::MAX; 3],
        kind_log_prior: [0.0; 3],
        step: StepBounds {
            // one Result node, its operand edges
            region: StateBudgets {
                max_nodes: 1,
                max_edges: 2,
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

/// Derivations over the quantity state held by the graph: the records' Quantity nodes are the cycle's inputs; each
/// derived value is written as a Result node as it is applied, and later steps read it there; the goal is linked to
/// every item (records included) by its probability (softmax over the policy's scores). Returns the derivation set
/// (the policy's view) and each item's node.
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
    let scorer = RefCell::new(PolicyHook::new(state, policy, &ops, g, t, records)?);
    let mut refused = 0;
    let ran = cycle_config(cfg);
    if cfg.depth > 0 {
        // the types every composed session interned at its start: no new type name
        let ct = CycleTypes::intern(g, crate::compose::SESSION_EFFECT_ROLES);
        let tr = InvokeTransform {
            caps: &ops,
            binding: Binding::Exhaustive {
                bound: (cfg.max_abs.clone()).map(|max_abs| ResultBound {
                    max_abs,
                    from_depth: cfg.bound_from,
                }),
                scorer: &scorer,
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
        let out = run_cycle(g, &ct, None, records, &[], &[&tr], &test, &ran, None)?;
        if !matches!(out.status, Status::Reached | Status::Exhausted) {
            return Err(format!("the derivation cycle stopped: {:?}", out.status));
        }
        refused = out.bound_refused_by_kind[Kind::Invoke.index()] as usize;
    }
    let s = scorer.into_inner();
    let probs = softmax(&s.scores);
    let policy = s.policy_identity();
    let d = Derivations {
        items: s.items,
        scores: s.scores,
        probs,
        refused,
        search: ran.search.content_id(),
        policy,
    };
    link_candidates(&d, &s.nodes, goal, g, t).map_err(|e| format!("{e:?}"))?;
    Ok((d, s.nodes))
}
