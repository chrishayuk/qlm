//! **Distribution steps in a composed session.** Where the composition's order (model data) places a sequence of
//! distribution steps ([`crate::cycle::DistributionSteps`]), the session writes the position as a node of the
//! document's working graph (the block's state as dense rows, and the distribution so far as the sequence's
//! first row), runs the sequence on the cycle driver, reads the last row back, and discards the region: nothing
//! of a position's prediction outlives it.
//!
//! **The order is one list** ([`Entry`] in a composition's data, [`PlacedStep`]s in a session): the stages
//! below the open vocabulary, the open vocabulary, the computation reads, and the steps on the complete
//! distribution, each a step of the cycle, in the order they are applied. A step that reads the position's rows
//! says so ([`PlacedStep::rows`]); consecutive such steps run as one sequence of the cycle. A step that reads an
//! earlier distribution of the position names the step that made it ([`PlacedStep::reads`]).

use crate::cycle::{
    run_cycle, CycleConfig, CycleTypes, DenseBounds, DistributionStep, DistributionSteps,
    EffectBounds, InvokeBounds, Kind, Operator, Partial, Status, StepBounds, Verdict,
};
use crate::invoke::Bindings;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, NodeKind, Provenance, StateBudgets};
use std::sync::Arc;

mod costs;
mod placement;
pub(super) use costs::needed;
pub(crate) use costs::Account;
pub use costs::{Prepared, StepAllowance, StepCosts, StepLimits};
pub use placement::{
    check_order, make_reads, order_of, read_place, refuse_reads, stages_only, steps_of, Entry,
    PlacedStep, StepReads, BASE,
};

/// The operator of a placed step: model data, shared by the sessions.
#[derive(Clone)]
pub enum StepOperator {
    Occurrences(Arc<crate::occurrence::Form>),
    Clauses(Arc<crate::clause_read::ClauseRead>),
    Selected(Arc<crate::selected_read::SelectedRead>),
    EvidenceRead(Arc<crate::evidence_read::EvidenceRead>),
    CopyRead(Arc<crate::copy_read::CopyRead>),
    ExactMix(Arc<crate::exact::ExactMixStep>),
    MaskEvidence(Arc<super::MaskEvidence>),
    Slots(Arc<super::SlotStep>),
    Spell(Arc<super::SpellStep>),
    Numeric(Arc<super::NumericStep>),
    /// A call in a checked, checkpoint-bound graph of program uses.
    Invocation(Arc<crate::invoke::scoped::Bound>),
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
            StepOperator::Occurrences(_) => crate::occurrence::NAME,
            StepOperator::Clauses(_) => crate::clause_read::NAME,
            StepOperator::Selected(_) => crate::selected_read::NAME,
            StepOperator::Invocation(_) => "graph_call",
            StepOperator::Other(_) => "operator",
        }
    }
    /// What the operator writes on the graph, by type name: all derived state ([`Operator::derived_types`]).
    pub fn derived_types(&self) -> Vec<String> {
        let op = self.operator();
        let mut names = op.derived_types();
        if op.occurrences().is_some() {
            names.extend(qlm_wgraph::occurrence::FIELDS.map(String::from));
        }
        names
    }

    /// The step's operator: what the cycle runs, through one lifecycle for every kind.
    pub fn operator(&self) -> &dyn Operator {
        match self {
            StepOperator::EvidenceRead(r) => &**r,
            StepOperator::CopyRead(r) => &**r,
            StepOperator::ExactMix(r) => &**r,
            StepOperator::MaskEvidence(r) => &**r,
            StepOperator::Slots(r) => &**r,
            StepOperator::Spell(r) => &**r,
            StepOperator::Numeric(r) => &**r,
            StepOperator::Occurrences(r) => r.operator(),
            StepOperator::Clauses(r) => &**r,
            StepOperator::Selected(r) => &**r,
            StepOperator::Invocation(r) => &**r,
            StepOperator::Other(r) => &**r,
        }
    }
}

fn chain(steps: &[PlacedStep]) -> Vec<DistributionStep<'_>> {
    (steps.iter())
        .map(|s| DistributionStep {
            name: &s.name,
            from: &s.from,
            to: &s.to,
            op: s.op.operator(),
        })
        .collect()
}

/// The end of the unit that starts at `i`: a step that reads the graph alone is a unit; steps that read the
/// position's rows and follow one another are one.
fn unit(order: &[PlacedStep], i: usize, end: usize) -> usize {
    match order[i].rows {
        false => i + 1,
        true => (i..end).find(|&j| !order[j].rows).unwrap_or(end),
    }
}

/// Checks a session's order: every sequence of row-reading steps is a chain, and a distribution a step reads
/// by name is the base's or made by a unit before it. `bounds` are where the order is cut (a sequence does not
/// run across the open vocabulary's place).
pub fn check(order: &[PlacedStep], bounds: &[usize]) -> Result<(), String> {
    use crate::sections::steps::check_inputs;
    use std::collections::BTreeMap;
    let mut made = BTreeMap::from([(BASE, 1usize)]);
    let aliases = crate::sections::steps::bindings(
        order
            .iter()
            .map(|s| (s.from.as_str(), s.to.as_str(), s.reads.as_slice())),
        |i, producer, alias| {
            // The chain input must be the same distribution kept for a
            // later unit. A placement boundary may change the domain.
            if !order[i].rows || bounds.contains(&i) {
                return false;
            }
            let made = if i == 0 {
                BASE
            } else {
                if order[i - 1].rows {
                    return false;
                }
                order[i - 1].to.as_str()
            };
            let end = bounds
                .iter()
                .copied()
                .find(|&b| b > i)
                .unwrap_or(order.len())
                .min(order.len());
            made == producer
                && !order[i..unit(order, i, end)]
                    .iter()
                    .any(|s| s.reads.iter().any(|(_, name)| name == alias))
        },
    )?;
    for s in order {
        if !s.rows && !s.reads.is_empty() {
            return Err(format!("step {:?} cannot read position rows", s.name));
        }
        match &s.op {
            StepOperator::CopyRead(r) => {
                check_inputs(&s.name, &s.reads, r.params().position_inputs())?
            }
            StepOperator::EvidenceRead(r) => {
                check_inputs(&s.name, &s.reads, r.params().position_inputs())?
            }
            _ => {}
        }
    }
    let mut i = 0;
    while i < order.len() {
        let cut = (bounds.iter().copied())
            .find(|&b| b > i)
            .unwrap_or(order.len());
        let j = unit(order, i, cut.min(order.len()));
        for s in &order[i..j] {
            if let Some(r) = s.reads.iter().find(|r| !made.contains_key(r.0.as_str())) {
                return Err(format!(
                    "step '{}' reads the distribution {} as {}: no step before it makes it",
                    s.name, r.0, r.1
                ));
            }
        }
        DistributionSteps::new(&chain(&order[i..j]))
            .check()
            .map_err(|e| e.to_string())?; // DB-2: this caller's own error is a String
        let output = order[j - 1].to.as_str();
        let count = made.entry(output).or_default();
        *count += 1;
        if *count > 1 && aliases.values().any(|&s| s == output) {
            return Err(format!("multiple producers for retained row {output:?}"));
        }
        i = j;
    }
    Ok(())
}

/// Whether origin `origin` can be pushed: every step's operator must accept it.
pub fn accepts(steps: &[PlacedStep], origin: Option<Mode>) -> Result<(), String> {
    (steps.iter().filter(|s| s.rows)).try_for_each(|s| s.op.operator().accepts(origin))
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
    work[Kind::Dense.index()] = chain
        .iter()
        .map(|s| s.op.work())
        .fold(0u64, u64::saturating_add);
    CycleConfig {
        search: crate::cycle::Search::PROPOSAL,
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

/// The distributions of a position that a later step reads by name, as they stood when they were made.
pub type Kept = Vec<(String, Arc<[f64]>)>;

/// Keeps `lp` under each name a step of `order` reads distribution `made` by.
pub fn keep(order: &[PlacedStep], kept: &mut Kept, made: &str, lp: &[f64]) {
    // One retained payload for this producer. Two equal rows made by
    // different producers still have distinct allocations and witnesses.
    let mut shared = None;
    for r in order.iter().flat_map(|s| &s.reads) {
        if r.0 == made && !kept.iter().any(|k| k.0 == r.1) {
            kept.push((
                r.1.clone(),
                Arc::clone(shared.get_or_insert_with(|| Arc::from(lp))),
            ));
        }
    }
}

/// Invoked before the temporary position and the step's input and output rows expire.
pub(crate) type Observer<'a> = dyn Fn(
        &Graph,
        NodeId,
        usize,
        &PlacedStep,
        &[f64],
        &[f64],
        &crate::cycle::Traversal<'_>,
    ) -> Result<(), String>
    + 'a;

/// Runs `order[range]` on distribution `lp`, unit by unit. `rows` are the position's dense rows (type name,
/// values), written on the position node for the steps that read them, with the distributions kept so far when
/// a step of the unit reads one. With `reads`, the steps' reads of the word start are made first ([`make_reads`]):
/// what a read writes is document state and stays. Everything else written is discarded before returning, on success
/// and on refusal alike.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_recorded(
    g: &mut Graph,
    t: &CycleTypes,
    order: &[PlacedStep],
    range: std::ops::Range<usize>,
    rows: &[(String, Vec<f64>)],
    kept: &mut Kept,
    mut lp: Vec<f64>,
    account: Account<'_>,
    reads: Option<&mut StepReads<'_>>,
    observe: Option<&Observer<'_>>,
) -> Result<Vec<f64>, String> {
    let Account {
        limits,
        costs,
        cancel,
        prepared,
    } = account;
    // address, select, write: the steps' reads of this word start, before any transform
    if let Some(r) = reads {
        make_reads(g, order, range.clone(), r)?;
    }
    let mut i = range.start;
    while i < range.end {
        let j = unit(order, i, range.end);
        let steps = &order[i..j];
        let with_kept;
        let unit_rows: &[(String, Vec<f64>)] =
            match (steps[0].rows, steps.iter().any(|s| !s.reads.is_empty())) {
                (false, _) => &[],
                (true, false) => rows,
                (true, true) => {
                    // Earlier units may retain rows for later consumers.
                    // Only publish aliases requested by the current chain.
                    let mut inputs = rows.to_vec();
                    for (name, row) in kept.iter() {
                        if steps.iter().any(|s| s.reads.iter().any(|r| r.1 == *name)) {
                            inputs.push((name.clone(), row.to_vec()));
                        }
                    }
                    with_kept = inputs;
                    &with_kept
                }
            };
        lp = run_chain(
            g,
            t,
            order,
            i..j,
            unit_rows,
            lp,
            Account {
                limits,
                costs: &mut *costs,
                cancel,
                prepared: &mut *prepared,
            },
            observe,
        )?;
        keep(order, kept, &order[j - 1].to, &lp);
        i = j;
    }
    Ok(lp)
}

#[allow(clippy::too_many_arguments)]
fn run_chain(
    g: &mut Graph,
    t: &CycleTypes,
    steps: &[PlacedStep],
    range: std::ops::Range<usize>,
    rows: &[(String, Vec<f64>)],
    lp: Vec<f64>,
    account: Account<'_>,
    observe: Option<&Observer<'_>>,
) -> Result<Vec<f64>, String> {
    let unit = &steps[range.clone()];
    let chain = chain(unit);

    let Account {
        limits,
        costs,
        cancel,
        prepared,
    } = account;
    let (Some(first), Some(last)) = (chain.first().map(|s| s.from), chain.last().map(|s| s.to))
    else {
        return Ok(lp);
    };
    let last_name = last.to_string();
    let e = |e: qlm_wgraph::StateError| format!("{e:?}");
    // physical bounds first: nothing is written for a step that would traverse or hold more than allowed
    for s in &chain {
        costs.admit(g, s.name, s.op, limits)?;
    }
    prepare(
        g,
        &chain,
        rows,
        chain.iter().filter_map(|s| s.op.occurrences()),
        prepared,
    )?;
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
        let meter = crate::cycle::Traversal::new(limits, *costs, cancel);
        let mut seq = DistributionSteps::new(&chain);
        seq.traversal = Some(&meter);
        let done = |g: &Graph, _: &CycleTypes, r: &[NodeId], _: &Partial| match r
            .first()
            .and_then(|&n| g.dense(n, last))
        {
            Some(_) => Verdict::Accept,
            None => Verdict::Continue,
        };
        let cfg = bounds(&chain, widest);
        let out = run_cycle(g, t, None, &[pos], &[], &[&seq], &done, &cfg, None)
            .map_err(|e| e.to_string())?; // E2 residue: this step's own error is a String (DB-2)
        *costs = meter.costs();
        costs.applications += out.expansions_by_kind[Kind::Dense.index()];
        costs.work += out.work_by_kind[Kind::Dense.index()];
        let row = (out.chains.first())
            .filter(|c| out.status == Status::Reached && c.verdict == Verdict::Accept)
            .and_then(|c| c.results.last()?.first().copied())
            .and_then(|n| g.dense(n, last));
        match row {
            Some(r) => {
                if let Some(f) = observe {
                    let mut previous = pos;
                    let results = &out.chains[0].results;
                    if results.len() != unit.len() {
                        return Err("incomplete distribution evidence".into());
                    }
                    for (index, (step, nodes)) in range.zip(unit.iter().zip(results)) {
                        let next = *nodes.first().ok_or("step without a result")?;
                        let input = g
                            .dense(previous, ty(g, &step.from))
                            .ok_or("step without an input row")?;
                        let output = g
                            .dense(next, ty(g, &step.to))
                            .ok_or("step without an output row")?;
                        // Explanations consume a separate bounded visit allowance.
                        // The measured prediction stays comparable to the unobserved read.
                        let inspection =
                            crate::cycle::Traversal::new(limits, StepCosts::default(), cancel);
                        f(g, pos, index, step, input, output, &inspection)?;
                        previous = next;
                    }
                }
                Ok(r.to_vec())
            }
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
    mut needs: impl Iterator<Item = qlm_wgraph::occurrence::Demand>,
    prepared: &mut Prepared,
) -> Result<(), String> {
    let e = |e: qlm_wgraph::StateError| format!("{e:?}");
    if let Some(mut demand) = needs.next() {
        for d in needs {
            if d.width != demand.width {
                return Err("inconsistent occurrence boundary".into());
            }
            demand.input_width = demand.input_width.min(d.input_width);
            demand.limit = demand.limit.min(d.limit);
            demand.depth = demand.depth.max(d.depth);
        }
        let written = g
            .prepare_runs(crate::lexical::FORM, demand)
            .map_err(|err| format!("occurrence preparation: {err:?}"))?;
        match written {
            true => prepared.written += 1,
            false => prepared.kept += 1,
        }
    }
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
pub fn settles(step: &PlacedStep) -> bool {
    step.op.operator().token_room() != (0, 0)
}

/// The room one Token node needs for every step's rows and edges.
pub fn token_room<'a>(steps: impl IntoIterator<Item = &'a PlacedStep>) -> (usize, usize) {
    (steps.into_iter().map(|s| s.op.operator().token_room()))
        .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}

/// What the steps write on the Token of the next word, now known to be `word` ([`Operator::settle`]): computed
/// from the graph as it stands (the word is not on it yet) and the pending position's rows, which are written
/// on a position node in a region discarded before returning. The caller writes the result with [`write`]
/// once the Token exists.
pub fn settle(
    g: &mut Graph,
    order: &[PlacedStep],
    steps: &[&PlacedStep],
    rows: &[(String, Vec<f64>)],
    word: u32,
    (origin, width): (Option<Mode>, usize),
    account: Account<'_>,
) -> Result<Vec<crate::cycle::Settlement>, String> {
    let Account {
        limits,
        costs,
        cancel,
        prepared,
    } = account;
    // Admit the entire group before preparing the first position.
    // A read-only operator can demand a deeper relation or a tighter
    // document limit. Admit its preparation even without a Token write.
    let mut staged = *costs;
    let participating = steps.iter().copied().filter(|s| settles(s));
    if participating.clone().next().is_none() {
        return Ok(vec![]);
    }
    for &step in steps {
        let op = step.op.operator();
        if settles(step) || op.occurrences().is_some() {
            staged.admit(g, &step.name, op, limits)?;
        }
    }
    let all: Vec<DistributionStep<'_>> = participating
        .map(|s| DistributionStep {
            name: &s.name,
            from: &s.from,
            to: &s.to,
            op: s.op.operator(),
        })
        .collect();
    prepare(
        g,
        &all,
        rows,
        steps.iter().filter_map(|s| s.op.operator().occurrences()),
        prepared,
    )?;
    let e = |e: qlm_wgraph::StateError| format!("{e:?}");
    for (name, row) in rows {
        declare(g, order, name, row.len())?;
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
        let meter = crate::cycle::Traversal::new(limits, staged, cancel);
        for s in &all {
            let mut visit = meter.visitor(s.op.physical(g));
            if !s.op.accepts_evidence(g, origin, word, width, &mut visit)? {
                continue;
            }
            out.extend(s.op.settle_metered(g, pos, word, &mut visit)?);
        }
        staged = meter.costs();
        Ok(out)
    })();
    g.discard_region(&region).map_err(e)?;
    if result.is_ok() {
        *costs = staged;
    }
    result
}

#[cfg(test)]
mod write_tests;

/// Writes settlements on Token node `token`: every settlement's rows (on the Token) and writes, in the settlements'
/// order, as ONE list applied once by [`crate::cycle::apply_writes`], so a push's writes are all made or none is.
/// A subsequent verification refusal aborts the enclosing push transaction.
pub fn write(
    g: &mut Graph,
    token: NodeId,
    settlements: &[crate::cycle::Settlement],
    charge: &mut crate::cycle::selection::Visit<'_>,
) -> Result<crate::cycle::AppliedWrites, String> {
    use crate::cycle::{GraphWrite, Place};
    // each settlement's list, rows first; its fresh-node references stay its own (`join_scoped`)
    let lists: Vec<Vec<GraphWrite>> = (settlements.iter())
        .map(|s| {
            let rows = s.rows.iter().map(|(name, values)| GraphWrite::Row {
                at: Place::Token,
                name: name.clone(),
                values: values.clone(),
            });
            rows.chain(s.writes.iter().cloned()).collect()
        })
        .collect();
    let list =
        crate::cycle::join_scoped(lists.iter().map(Vec::as_slice)).map_err(|e| e.to_string())?;
    crate::cycle::selection::apply_verified(g, token, &list, charge)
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

#[cfg(test)]
mod tests;
