//! **Distribution steps in a composed session.** Where the composition's order (model data) places a sequence of
//! distribution steps ([`crate::cycle::DistributionSteps`]), the session writes the position as a node of the
//! document's working graph (the block's state as dense rows, and the distribution so far as the sequence's
//! first row), runs the sequence on the cycle driver, reads the last row back, and discards the region: nothing
//! of a position's prediction outlives it.
//!
//! The order below the open vocabulary is a list of steps (the composition's stages, each a step of the cycle);
//! a placed step's `after` counts the steps of that list before it. Folding the placed steps into the one list
//! (so that `after` goes) is the remaining part of migration plan step 11b.

use crate::cycle::{
    run_cycle, CycleConfig, CycleTypes, DenseBounds, DistributionStep, DistributionSteps,
    EffectBounds, InvokeBounds, Kind, Operator, Partial, Status, StepBounds, Verdict,
};
use crate::invoke::Bindings;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, NodeKind, Provenance, StateBudgets};
use std::sync::Arc;

/// The place of the steps that follow every stage, those above the open vocabulary included: they read and
/// write the complete distribution, at a word start only.
pub const END: usize = usize::MAX;

/// One distribution step and where the order places it.
#[derive(Clone, Debug)]
pub struct PlacedStep {
    /// How many composed stages come before it (0: directly above the base model), or [`END`].
    pub after: usize,
    /// Earlier distributions of the same position it also reads: (after how many composed stages, the dense
    /// row name it reads it under). The session keeps them for the position and offers them as rows.
    pub reads: Vec<(usize, String)>,
    pub name: String,
    /// The dense types it reads and writes.
    pub from: String,
    pub to: String,
    pub op: StepOperator,
}

/// The operator of a placed step: model data, shared by the sessions.
#[derive(Clone)]
pub enum StepOperator {
    EvidenceRead(Arc<crate::evidence_read::EvidenceRead>),
    CopyRead(Arc<crate::copy_read::CopyRead>),
    ExactMix(Arc<crate::exact::ExactMixStep>),
    MaskEvidence(Arc<super::MaskEvidence>),
    Slots(Arc<super::SlotStep>),
    Spell(Arc<super::SpellStep>),
    Numeric(Arc<super::NumericStep>),
    /// Any other operator of the cycle (the order is open to operators the engine does not name).
    Other(Arc<dyn Operator + Send + Sync>),
}

impl std::fmt::Debug for StepOperator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "StepOperator({})", self.kind())
    }
}

impl StepOperator {
    /// The operator's kind, as a composition's configuration names it.
    pub fn kind(&self) -> &'static str {
        match self {
            StepOperator::EvidenceRead(_) => "evidence_read",
            StepOperator::CopyRead(_) => "copy_read",
            StepOperator::ExactMix(_) => "exact_log_linear",
            StepOperator::MaskEvidence(_) => "mask_evidence",
            StepOperator::Slots(_) => "slots",
            StepOperator::Spell(_) => "spell",
            StepOperator::Numeric(_) => "numeric_read",
            StepOperator::Other(_) => "operator",
        }
    }
    fn operator(&self) -> &dyn Operator {
        match self {
            StepOperator::EvidenceRead(r) => &**r,
            StepOperator::CopyRead(r) => &**r,
            StepOperator::ExactMix(r) => &**r,
            StepOperator::MaskEvidence(r) => &**r,
            StepOperator::Slots(r) => &**r,
            StepOperator::Spell(r) => &**r,
            StepOperator::Numeric(r) => &**r,
            StepOperator::Other(r) => &**r,
        }
    }
}

/// The steps placed after `after` stages, as a checked chain (empty: none there).
fn chain(steps: &[PlacedStep], after: usize) -> Vec<DistributionStep<'_>> {
    (steps.iter().filter(|s| s.after == after))
        .map(|s| DistributionStep {
            name: &s.name,
            from: &s.from,
            to: &s.to,
            op: s.op.operator(),
        })
        .collect()
}

/// Checks every placed sequence is a chain and no place is beyond the `stages` composed stages.
pub fn check(steps: &[PlacedStep], stages: usize) -> Result<(), String> {
    for s in steps {
        if let Some(r) = s.reads.iter().find(|r| r.0 > stages || r.0 > s.after) {
            return Err(format!(
                "step '{}' reads the distribution after {} stages as {}: not a stage before it",
                s.name, r.0, r.1
            ));
        }
        if s.after != END && s.after > stages {
            return Err(format!(
                "step '{}' is placed after {} stages, the composition has {stages}",
                s.name, s.after
            ));
        }
        DistributionSteps::new(&chain(steps, s.after)).check()?;
    }
    Ok(())
}

/// What the steps of a session have cost so far. `work` is logical (multiply-adds, as the cycle charged it).
/// The two physical figures are **declared bounds, not measurements**: the sum of the nodes the operators said
/// they would at most traverse, and the largest number of temporary values one said it would at most hold. Each
/// application's own count is checked against its bound inside the step ([`crate::cycle::Output::counted`]) and
/// a count above the bound refuses the step, so these are upper limits on what was counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepCosts {
    pub applications: u64,
    pub work: u64,
    pub nodes_read_bound: u64,
    pub held_bound_peak: u64,
}

/// The physical limits of one application: set by the session from its document's token budget and width.
#[derive(Clone, Copy, Debug)]
pub struct StepLimits {
    pub max_nodes_read: u64,
    pub max_held: u64,
}

/// Whether origin `origin` can be pushed: every step's operator must accept it.
pub fn accepts(steps: &[PlacedStep], origin: Option<Mode>) -> Result<(), String> {
    steps
        .iter()
        .try_for_each(|s| s.op.operator().accepts(origin))
}

/// The cycle's bounds for a chain over rows of `width`: exactly its steps, one application each, the work its
/// operators declare, and one new node with one row per step.
fn bounds(chain: &[DistributionStep<'_>], width: usize) -> CycleConfig {
    let region = StateBudgets {
        max_nodes: 1,
        max_edges: 1,
        max_dense_values: width,
    };
    let mut expansions = [0; 3];
    let mut work = [0; 3];
    expansions[Kind::Dense.index()] = chain.len() as u64;
    work[Kind::Dense.index()] = chain.iter().map(|s| s.op.work()).sum();
    CycleConfig {
        max_steps: chain.len(),
        beam: 1,
        max_branches: 1,
        max_rejected_nodes: 0,
        max_expansions: expansions,
        max_work: work,
        kind_log_prior: [0.0; 3],
        step: StepBounds {
            region,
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
                region,
            },
            dense: DenseBounds {
                top_maps: 1,
                max_operands: 1,
            },
        },
    }
}

/// Runs the steps placed after `after` stages on distribution `lp` (returned unchanged when none is placed
/// there). `rows` are the position's dense rows (type name, values), written on the position node for the
/// operators to read. Everything written is discarded before returning, on success and on refusal alike.
pub fn run(
    g: &mut Graph,
    t: &CycleTypes,
    steps: &[PlacedStep],
    after: usize,
    rows: &[(String, Vec<f64>)],
    lp: Vec<f64>,
    account: (StepLimits, &mut StepCosts),
) -> Result<Vec<f64>, String> {
    run_chain(g, t, steps, chain(steps, after), rows, lp, account)
}

/// One step that stands in the order where a stage stood (an existing stage moved onto the cycle): `lp` through
/// its operator, as [`run`] runs a placed sequence. It reads the graph alone: the position offers it no rows.
pub fn run_entry(
    g: &mut Graph,
    t: &CycleTypes,
    step: &PlacedStep,
    lp: Vec<f64>,
    account: (StepLimits, &mut StepCosts),
) -> Result<Vec<f64>, String> {
    let chain = vec![DistributionStep {
        name: &step.name,
        from: &step.from,
        to: &step.to,
        op: step.op.operator(),
    }];
    run_chain(g, t, &[], chain, &[], lp, account)
}

fn run_chain(
    g: &mut Graph,
    t: &CycleTypes,
    steps: &[PlacedStep],
    chain: Vec<DistributionStep<'_>>,
    rows: &[(String, Vec<f64>)],
    lp: Vec<f64>,
    account: (StepLimits, &mut StepCosts),
) -> Result<Vec<f64>, String> {
    let (limits, costs) = account;
    let (Some(first), Some(last)) = (chain.first().map(|s| s.from), chain.last().map(|s| s.to))
    else {
        return Ok(lp);
    };
    let last_name = last.to_string();
    let e = |e: qlm_wgraph::StateError| format!("{e:?}");
    // physical bounds first: nothing is written for a step that would traverse or hold more than allowed
    for s in &chain {
        let p = s.op.physical(g);
        if p.nodes_read > limits.max_nodes_read || p.held > limits.max_held {
            return Err(format!(
                "step '{}' would read {} nodes and hold {} values; the session allows {} and {}",
                s.name, p.nodes_read, p.held, limits.max_nodes_read, limits.max_held
            ));
        }
        costs.nodes_read_bound += p.nodes_read;
        costs.held_bound_peak = costs.held_bound_peak.max(p.held);
    }
    prepare(g, &chain, rows)?;
    // each step's input type has the width of what reaches it, its output type the width its operator gives
    let (mut width, mut widest, mut total) = (lp.len(), lp.len(), lp.len());
    for s in &chain {
        g.declare_dense_log(s.from, width).map_err(e)?;
        width = s.op.out_width(width);
        g.declare_dense_log(s.to, width).map_err(e)?;
        widest = widest.max(width);
        total += width;
    }
    for (name, row) in rows {
        declare(g, steps, name, row.len())?;
    }
    let ty = |g: &Graph, name: &str| g.types.get(name).expect("declared above");
    let last = ty(g, last);
    let held: usize = rows.iter().map(|r| r.1.len()).sum();
    let region = g
        .open_region(StateBudgets {
            max_nodes: chain.len() + 1,
            max_edges: 1,
            max_dense_values: held + total,
        })
        .map_err(e)?;
    let result = (|| {
        let prov = Provenance {
            mode: Mode::Statistical,
            by: None,
            op: "position".into(),
        };
        let pos = g.add_node(NodeKind::Result, prov).map_err(e)?;
        for (name, row) in rows {
            g.set_dense(pos, ty(g, name), row).map_err(e)?;
        }
        g.set_dense(pos, ty(g, first), &lp).map_err(e)?;
        let seq = DistributionSteps::new(&chain);
        let done = |g: &Graph, _: &CycleTypes, r: &[NodeId], _: &Partial| match r
            .first()
            .and_then(|&n| g.dense(n, last))
        {
            Some(_) => Verdict::Accept,
            None => Verdict::Continue,
        };
        let cfg = bounds(&chain, widest);
        let out = run_cycle(g, t, None, &[pos], &[], &[&seq], &done, &cfg, None)?;
        costs.applications += out.expansions_by_kind[Kind::Dense.index()];
        costs.work += out.work_by_kind[Kind::Dense.index()];
        let row = (out.chains.first())
            .filter(|c| out.status == Status::Reached && c.verdict == Verdict::Accept)
            .and_then(|c| c.results.last()?.first().copied())
            .and_then(|n| g.dense(n, last));
        match row {
            Some(r) => Ok(r.to_vec()),
            None => Err(format!(
                "the distribution steps ending at {last_name} did not finish ({:?}){}",
                out.status,
                seq.fault().map_or(String::new(), |f| format!(": {f}"))
            )),
        }
    })();
    g.discard_region(&region).map_err(e)?;
    result
}

/// Writes on the document's newest Token node the rows the chain's operators need there ([`Operator::prepare`]).
fn prepare(
    g: &mut Graph,
    chain: &[DistributionStep<'_>],
    rows: &[(String, Vec<f64>)],
) -> Result<(), String> {
    let e = |e: qlm_wgraph::StateError| format!("{e:?}");
    for s in chain {
        let new = s.op.prepare(g, rows)?;
        let Some(&token) = g.token_nodes().last() else {
            continue;
        };
        for (name, row) in new {
            let t = g.declare_dense(&name, row.len()).map_err(e)?;
            g.set_dense(token, t, &row).map_err(e)?;
        }
    }
    Ok(())
}

/// Whether any step writes on Token nodes (so every word needs its position computed).
pub fn settles(steps: &[PlacedStep]) -> bool {
    steps.iter().any(|s| s.op.operator().token_room() != (0, 0))
}

/// The room one Token node needs for every step's rows and edges.
pub fn token_room(steps: &[PlacedStep]) -> (usize, usize) {
    (steps.iter().map(|s| s.op.operator().token_room())).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}

/// What the steps write on the Token of the next word, now known to be `word` ([`Operator::settle`]): computed
/// from the graph as it stands (the word is not on it yet) and the pending position's rows, which are written
/// on a position node in a region discarded before returning. The caller writes the result with [`write`]
/// once the Token exists.
pub fn settle(
    g: &mut Graph,
    steps: &[PlacedStep],
    rows: &[(String, Vec<f64>)],
    word: u32,
) -> Result<Vec<crate::cycle::Settlement>, String> {
    let all: Vec<DistributionStep<'_>> = (steps.iter())
        .map(|s| DistributionStep {
            name: &s.name,
            from: &s.from,
            to: &s.to,
            op: s.op.operator(),
        })
        .collect();
    prepare(g, &all, rows)?;
    let e = |e: qlm_wgraph::StateError| format!("{e:?}");
    for (name, row) in rows {
        declare(g, steps, name, row.len())?;
    }
    let region = g
        .open_region(StateBudgets {
            max_nodes: 1,
            max_edges: 1,
            max_dense_values: rows.iter().map(|r| r.1.len()).sum(),
        })
        .map_err(e)?;
    let result = (|| {
        let prov = Provenance {
            mode: Mode::Statistical,
            by: None,
            op: "position".into(),
        };
        let pos = g.add_node(NodeKind::Result, prov).map_err(e)?;
        for (name, row) in rows {
            let t = g.types.get(name).expect("declared above");
            g.set_dense(pos, t, row).map_err(e)?;
        }
        let mut out = Vec::new();
        for s in &all {
            out.extend(s.op.settle(g, pos, word)?);
        }
        Ok(out)
    })();
    g.discard_region(&region).map_err(e)?;
    result
}

/// Writes settlements on Token node `token`.
pub fn write(
    g: &mut Graph,
    token: NodeId,
    settlements: &[crate::cycle::Settlement],
) -> Result<crate::cycle::AppliedWrites, String> {
    let e = |e: qlm_wgraph::StateError| format!("{e:?}");
    let mut applied = crate::cycle::AppliedWrites::default();
    for s in settlements {
        for (name, row) in &s.rows {
            let t = g.declare_dense(name, row.len()).map_err(e)?;
            g.set_dense(token, t, row).map_err(e)?;
        }
        let w = crate::cycle::apply_writes(g, Some(token), &s.writes).map_err(|e| e.to_string())?;
        applied.entities.extend(w.entities);
        applied.edges.extend(w.edges);
    }
    Ok(applied)
}

/// Declares a position row: a distribution (a type some step reads or writes: log-probabilities, which may be
/// −∞) or one of the block's rows (finite).
fn declare(g: &mut Graph, steps: &[PlacedStep], name: &str, width: usize) -> Result<(), String> {
    let distribution = (steps.iter())
        .any(|s| s.from == name || s.to == name || s.reads.iter().any(|r| r.1 == name));
    match distribution {
        true => g.declare_dense_log(name, width),
        false => g.declare_dense(name, width),
    }
    .map(|_| ())
    .map_err(|e| format!("row {name}: {e:?}"))
}
