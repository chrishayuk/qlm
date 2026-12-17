//! The driver: beam, budgets, regions, templates, goal tests, deduplication and determinism.

use super::template::{step_content, template_id};
use super::types::*;
use crate::effects::current_node;
use crate::invoke::enumerate::logsumexp;
use qlm_alu::Value;
use qlm_program::capability::Id;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};

/// A scored proposal for one derivation of the frontier.
struct Candidate {
    parent: usize,
    transform: usize,
    p: Proposal,
    raw: f64,
    combined: f64,
    total: f64,
    content: Id,
    template: Id,
}

fn err(e: qlm_wgraph::StateError) -> String {
    format!("{e:?}")
}

/// Runs the cycle from `inputs` (any nodes: quantities, entities, nodes carrying dense rows) and caller-declared
/// `constants`, toward `goal` (a node the goal test may read), with one transform per kind, the goal `test` and every
/// bound in `cfg`.
///
/// Per depth, for each derivation of the frontier (initially the empty one): every transform proposes (its work
/// charged to its kind's account); the driver drops proposals that repeat one of the derivation's steps, or that
/// start a new independent branch (read no earlier step) beyond `max_branches`; adds `kind_log_prior` and
/// renormalises over the union. A candidate's score is its derivation's plus the step's combined log-probability.
/// Candidates are deduplicated by template id (the first in order is kept) and ordered by score, ties by kind
/// (Invoke, Effect, Dense), op id, operand refs, then frontier position and template id. They are applied in that
/// order, each in its own region with at most the rest of its kind's work account, until `beam` are applied:
/// - a refusal discards the region and writes nothing (its work is charged);
/// - otherwise the goal test decides. Accept (only for a connected derivation: an Accept with a dead branch is
///   taken as Continue) and Continue commit; the stopping term enters the score. Reject, and Continue at the last
///   depth (it can never be extended), commit every node of the step's region marked [`super::REJECTED`] while
///   `max_rejected_nodes` allows, else discard them; either way a [`Rejection`] record is kept. Continue
///   derivations before the last depth form the next frontier.
///
/// The cycle stops: Reached after the FIRST depth where any derivation was accepted (later depths are not
/// explored: an accept is final for the cycle); Spent when the next application would pass an expansion account,
/// or proposing or applying ran out of a work account; Cancelled when `cancel` is set (checked before every
/// application); Full when the graph refused to commit an accepted or continued step; otherwise Exhausted. An
/// error (a malformed argument, a transform's refused enumeration, a malformed stopping probability, a goal test's
/// error) returns `Err`; steps already applied stay committed.
///
/// Derivations that change one entity write sibling state versions, which stay in the graph (that entity's
/// `current_node` is then refused as branched). [`run_cycle_scoped`] keeps only the chosen derivations.
#[allow(clippy::too_many_arguments)]
pub fn run_cycle(
    g: &mut Graph,
    t: &CycleTypes,
    goal: Option<NodeId>,
    inputs: &[NodeId],
    constants: &[NodeId],
    transforms: &[&dyn Transform],
    test: &dyn GoalTest,
    cfg: &CycleConfig,
    cancel: Option<&AtomicBool>,
) -> Result<CycleOutcome, String> {
    if cfg.beam == 0 && cfg.search.cut == Cut::Applied {
        return Err("a beam of 0 (nothing would be applied)".into());
    }
    if cfg.search.score == StepScore::Executed && transforms.len() != 1 {
        return Err("a search scored after execution takes exactly one transform".into());
    }
    if cfg.max_branches == 0 {
        return Err("max_branches of 0 (the first step is a branch)".into());
    }
    if goal.is_some_and(|n| g.kind(n).is_none()) {
        return Err("the goal is not a node".into());
    }
    if (cfg.kind_log_prior.iter()).any(|x| x.is_nan() || *x == f64::INFINITY) {
        return Err("a kind log-prior is NaN or +inf".into());
    }
    g.state_budgets()
        .ok_or("a graph without state budgets (regions need them)")?;
    let mut order: Vec<usize> = (0..transforms.len()).collect();
    order.sort_by_key(|&i| transforms[i].kind());
    if order
        .windows(2)
        .any(|w| transforms[w[0]].kind() == transforms[w[1]].kind())
    {
        return Err("two transforms of one kind".into());
    }
    let all: Vec<NodeId> = inputs.iter().chain(constants).copied().collect();
    if let Some(&n) = all.iter().find(|&&n| g.kind(n).is_none()) {
        return Err(format!("input or constant {n} is not a node"));
    }
    if (1..all.len()).any(|i| all[..i].contains(&all[i])) {
        return Err("a node given twice as an input or constant".into());
    }
    let mut initial = Vec::with_capacity(inputs.len());
    for &n in inputs {
        initial.push(if g.kind(n) == Some(NodeKind::Entity) {
            current_node(g, &t.effect, n).map_err(err)?
        } else {
            None
        });
    }
    let cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));

    let mut frontier = vec![Partial {
        inputs: inputs.to_vec(),
        constants: constants.to_vec(),
        initial,
        steps: vec![],
        log_score: 0.0,
    }];
    let mut chains: Vec<(Partial, Verdict)> = Vec::new();
    let mut rejected: Vec<Rejection> = Vec::new();
    let mut rejected_nodes = 0usize;
    let (mut expansions, mut work, mut refused) = ([0u64; 3], [0u64; 3], [0u64; 3]);
    let mut bound_refused = [0u64; 3];
    let mut status = None;
    'depths: for depth in 0..cfg.max_steps {
        if frontier.is_empty() {
            break;
        }
        if cancelled() {
            status = Some(Status::Cancelled);
            break;
        }
        let mut cands = Vec::new();
        for (pi, at) in frontier.iter().enumerate() {
            if propose_for(g, t, transforms, &order, cfg, pi, at, &mut work, &mut cands)? {
                status = Some(Status::Spent);
                break 'depths;
            }
        }
        // scored at proposal: best first; scored after execution: applied in enumeration order
        if cfg.search.score == StepScore::Proposal {
            cands.sort_by(|a, b| {
                (b.total.total_cmp(&a.total))
                    .then(a.p.kind.cmp(&b.p.kind))
                    .then(a.p.op.cmp(&b.p.op))
                    .then(a.p.operands.cmp(&b.p.operands))
                    .then(a.parent.cmp(&b.parent))
                    .then(a.template.cmp(&b.template))
            });
        }
        if cfg.search.dedup == Dedup::Template {
            let mut seen = HashSet::new();
            cands.retain(|c| seen.insert(c.template));
        }
        let last_depth = depth + 1 == cfg.max_steps;
        let depth_start = chains.len();

        let (mut next, mut applied, mut reached) = (Vec::new(), 0, false);
        for c in cands {
            if cfg.search.cut == Cut::Applied && applied >= cfg.beam {
                break;
            }
            if cancelled() {
                status = Some(Status::Cancelled);
                break 'depths;
            }
            let k = c.p.kind.index();
            if expansions[k] >= cfg.max_expansions[k] {
                status = Some(Status::Spent);
                break 'depths;
            }
            expansions[k] += 1;
            let at = &frontier[c.parent];
            let allowance = cfg.max_work[k].saturating_sub(work[k]);
            let region = g.open_region(cfg.step.region).map_err(err)?;
            let start = region.start();
            let applied_step = transforms[c.transform].apply(g, t, at, &c.p, &cfg.step, allowance);
            let used = match &applied_step {
                Ok(a) => a.work,
                Err(r) => r.work,
            };
            work[k] = work[k].saturating_add(used);
            let spent = used > allowance
                || matches!(&applied_step, Err(r) if r.reason == RefusalReason::Spent);
            let a = match applied_step {
                _ if spent => {
                    g.discard_region(&region).map_err(err)?;
                    status = Some(Status::Spent);
                    break 'depths;
                }
                Ok(a)
                    if !a.results.is_empty()
                        && a.results.iter().all(|&r| r >= start)
                        && a.event.is_none_or(|e| e >= start) =>
                {
                    a
                }
                other => {
                    g.discard_region(&region).map_err(err)?;
                    refused[k] += 1;
                    if matches!(
                        other,
                        Err(StepRefusal {
                            reason: RefusalReason::Bound,
                            ..
                        })
                    ) {
                        bound_refused[k] += 1;
                    }
                    continue;
                }
            };
            let mut child = at.clone();
            child.steps.push(StepRecord {
                step: TemplateStep {
                    kind: c.p.kind,
                    op: c.p.op,
                    operands: c.p.operands.clone(),
                },
                results: a.results.clone(),
                raw: c.raw,
                combined: c.combined,
                content: c.content,
                event: a.event,
                stop_log_prob: None,
            });
            child.log_score = c.total;
            let d = match test.test(g, t, goal, &a.results, &child) {
                Ok(d) if d.stop_log_prob.is_some_and(|x| x.is_nan() || x > 0.0) => {
                    Err("a stopping log-probability that is NaN or above 0".to_string())
                }
                d => d,
            };
            let d = match d {
                Ok(d) => d,
                Err(e) => {
                    g.discard_region(&region).map_err(err)?;
                    return Err(format!("the goal test: {e}"));
                }
            };
            // dead branches are never accepted
            let verdict = match d.verdict {
                Verdict::Accept if !child.is_connected() => Verdict::Continue,
                v => v,
            };
            child.log_score += stop_term(verdict, d.stop_log_prob);
            child.steps.last_mut().expect("pushed").stop_log_prob = d.stop_log_prob;
            applied += 1;
            // a Reject, or a Continue that can never be extended: stored as marked evidence within the bound
            if verdict == Verdict::Reject || (verdict == Verdict::Continue && last_depth) {
                let mut record = Rejection {
                    template: Template {
                        steps: child.steps.iter().map(|s| s.step.clone()).collect(),
                    },
                    template_id: c.template,
                    step: depth,
                    kind: c.p.kind,
                    op: c.p.op,
                    verdict,
                    step_log_score: (c.raw, c.combined),
                    log_score: child.log_score,
                    results: None,
                };
                let kept = g.len() - start;
                let fits = rejected_nodes + kept <= cfg.max_rejected_nodes;
                let marked = fits
                    && (start..g.len())
                        .all(|n| g.set_attr(n, t.rejected, Value::Bool(true)).is_ok());
                let keep: Vec<NodeId> = (start..g.len()).collect();
                match marked.then(|| g.commit_region(&region, &keep)) {
                    Some(Ok(remap)) => {
                        rejected_nodes += kept;
                        record.results = Some(
                            (a.results.iter())
                                .map(|&r| remap.get(r).expect("every region node is kept"))
                                .collect(),
                        );
                    }
                    _ => {
                        g.discard_region(&region).map_err(err)?;
                    }
                }
                rejected.push(record);
                continue;
            }
            let keep: Vec<NodeId> = (start..g.len()).collect();
            let remap = match g.commit_region(&region, &keep) {
                Ok(remap) => remap,
                Err(_) => {
                    // never dropped silently: the cycle stops, Full
                    g.discard_region(&region).map_err(err)?;
                    status = Some(Status::Full);
                    break 'depths;
                }
            };
            let last = child.steps.last_mut().expect("pushed");
            let kept = |n: NodeId| remap.get(n).expect("every region node is kept");
            for r in &mut last.results {
                *r = kept(*r);
            }
            last.event = last.event.map(kept);
            if verdict == Verdict::Continue {
                next.push(child.clone());
            } else {
                reached = true;
            }
            chains.push((child, verdict));
        }
        if cfg.search.score == StepScore::Executed {
            next = score_executed(g, t, transforms[0], &mut chains[depth_start..])?;
        }
        if reached {
            status = Some(Status::Reached);
            break;
        }
        if cfg.search.cut == Cut::Parents {
            // the best `beam` continued children, by score (stable: ties in application order)
            next.sort_by(|a, b| {
                (b.log_score.partial_cmp(&a.log_score)).unwrap_or(std::cmp::Ordering::Equal)
            });
            next.truncate(cfg.beam);
        }
        frontier = next;
    }
    let mut chains: Vec<Chain> = chains.into_iter().map(|(p, v)| chain(p, v)).collect();
    chains.sort_by(|a, b| {
        (a.verdict.cmp(&b.verdict))
            .then(b.log_score.total_cmp(&a.log_score))
            .then(a.template_id.cmp(&b.template_id))
    });
    Ok(CycleOutcome {
        status: status.unwrap_or(Status::Exhausted),
        chains,
        rejected,
        expansions_by_kind: expansions,
        work_by_kind: work,
        refused_by_kind: refused,
        bound_refused_by_kind: bound_refused,
    })
}

/// [`StepScore::Executed`]: the transform scores the children one depth applied (`depth`, in application order); each
/// child's score becomes its log-score (its stopping term kept) and its last step's raw and combined score. Returns
/// the continued children, in application order: the next frontier before the cut.
fn score_executed(
    g: &Graph,
    t: &CycleTypes,
    transform: &dyn Transform,
    depth: &mut [(Partial, Verdict)],
) -> Result<Vec<Partial>, String> {
    if depth.is_empty() {
        return Ok(Vec::new());
    }
    let children: Vec<&Partial> = depth.iter().map(|(p, _)| p).collect();
    let scores = transform.score_applied(g, t, &children)?;
    if scores.len() != depth.len() {
        return Err(format!(
            "the transform gave {} scores for {} children",
            scores.len(),
            depth.len()
        ));
    }
    let mut next = Vec::new();
    for ((child, verdict), s) in depth.iter_mut().zip(scores) {
        let last = child.steps.last_mut().expect("an applied child has a step");
        (last.raw, last.combined) = (s, s);
        child.log_score = s + stop_term(*verdict, last.stop_log_prob);
        if *verdict == Verdict::Continue {
            next.push(child.clone());
        }
    }
    Ok(next)
}

/// [`run_cycle`] inside one outer region (`scope.region`): when the cycle ends, only the best `scope.keep`
/// ACCEPTED chains are committed (every step's Results, Event nodes and state versions, and what they were derived
/// from inside the region); everything else the cycle wrote is released: continued derivations, sibling state
/// versions, rejected evidence. So an entity two derivations changed has one current state afterwards, and a
/// cycle that ends without an accept leaves the graph as it was.
///
/// The outcome reports only the kept chains, under their committed ids; rejections keep their records with
/// `results: None`. If the enclosing scope refuses the commit, nothing is kept and the status is `Full`. On an
/// error the outer region is discarded (the graph is as before the call).
#[allow(clippy::too_many_arguments)]
pub fn run_cycle_scoped(
    g: &mut Graph,
    t: &CycleTypes,
    goal: Option<NodeId>,
    inputs: &[NodeId],
    constants: &[NodeId],
    transforms: &[&dyn Transform],
    test: &dyn GoalTest,
    cfg: &CycleConfig,
    cancel: Option<&AtomicBool>,
    scope: Scope,
) -> Result<CycleOutcome, String> {
    let outer = g.open_region(scope.region).map_err(err)?;
    let mut out = match run_cycle(g, t, goal, inputs, constants, transforms, test, cfg, cancel) {
        Ok(out) => out,
        Err(e) => {
            g.discard_region(&outer).map_err(err)?;
            return Err(e);
        }
    };
    let kept: Vec<Chain> = (out.chains.drain(..))
        .filter(|c| c.verdict == Verdict::Accept)
        .take(scope.keep)
        .collect();
    let roots: Vec<NodeId> = (kept.iter())
        .flat_map(|c| c.results.iter().flatten().chain(c.events.iter().flatten()))
        .copied()
        .collect();
    for r in &mut out.rejected {
        r.results = None;
    }
    match g.commit_region(&outer, &roots) {
        Ok(remap) => {
            let id = |n: NodeId| remap.get(n).expect("a kept chain's node is kept");
            out.chains = (kept.into_iter())
                .map(|mut c| {
                    for r in c.results.iter_mut().flatten() {
                        *r = id(*r);
                    }
                    for e in c.events.iter_mut().flatten() {
                        *e = id(*e);
                    }
                    c
                })
                .collect();
        }
        Err(_) => {
            g.discard_region(&outer).map_err(err)?;
            out.status = Status::Full;
        }
    }
    Ok(out)
}

/// Every transform's proposals for derivation `at` (frontier position `pi`), checked, filtered and scored; their
/// work charged to `work`. True when a work account ran out (the cycle stops, Spent).
#[allow(clippy::too_many_arguments)]
fn propose_for(
    g: &Graph,
    t: &CycleTypes,
    transforms: &[&dyn Transform],
    order: &[usize],
    cfg: &CycleConfig,
    pi: usize,
    at: &Partial,
    work: &mut [u64; 3],
    out: &mut Vec<Candidate>,
) -> Result<bool, String> {
    let mut mine: Vec<(usize, Proposal, Id)> = Vec::new();
    for &ti in order {
        let tr = transforms[ti];
        let k = tr.kind().index();
        let allowance = cfg.max_work[k].saturating_sub(work[k]);
        let proposed = tr.propose(g, t, at, &cfg.step, allowance)?;
        work[k] = work[k].saturating_add(proposed.work);
        if proposed.spent || proposed.work > allowance {
            return Ok(true); // the kind's work account ran out while proposing
        }
        for p in proposed.proposals {
            if p.kind != tr.kind() {
                return Err(format!(
                    "a {} transform proposed a {} step",
                    tr.kind().name(),
                    p.kind.name()
                ));
            }
            if p.log_prob.is_nan() || p.log_prob == f64::INFINITY {
                return Err("a proposal's log-probability is NaN or +inf".into());
            }
            let resolves = |r: &Ref| match *r {
                Ref::State { entity, version } => at.version_node(entity, version).is_some(),
                _ => at.node(r).is_some(),
            };
            if !p.operands.iter().all(resolves) {
                return Err(format!(
                    "a {} proposal reads an operand the derivation does not have",
                    p.kind.name()
                ));
            }
            // a new independent branch only within max_branches
            if p.log_prob == f64::NEG_INFINITY
                || (p.operands.iter().all(|r| r.step().is_none())
                    && at.branches() >= cfg.max_branches)
            {
                continue;
            }
            let content = step_content(at, p.kind, p.op, &p.operands)?;
            if at.steps.iter().any(|s| s.content == content) {
                continue; // the derivation already has this step
            }
            mine.push((ti, p, content));
        }
    }
    let shifted: Vec<f64> = (mine.iter())
        .map(|(_, p, _)| p.log_prob + cfg.kind_log_prior[p.kind.index()])
        .collect();
    let z = logsumexp(&shifted);
    if !z.is_finite() {
        return Ok(false);
    }
    let mut contents: Vec<Id> = at.steps.iter().map(|s| s.content).collect();
    for ((ti, p, content), s) in mine.into_iter().zip(shifted) {
        if s == f64::NEG_INFINITY {
            continue; // the kind is disabled
        }
        contents.push(content);
        let template = template_id(&contents);
        contents.pop();
        out.push(Candidate {
            parent: pi,
            transform: ti,
            raw: p.log_prob,
            combined: s - z,
            total: at.log_score + (s - z),
            content,
            template,
            p,
        });
    }
    Ok(false)
}

/// What a goal test's stopping probability adds to a derivation's score: log P(stop) for an accept, log(1 − P(stop))
/// for a continue, nothing otherwise.
fn stop_term(verdict: Verdict, stop_log_prob: Option<f64>) -> f64 {
    match (verdict, stop_log_prob) {
        (Verdict::Accept, Some(lp)) => lp,
        (Verdict::Continue, Some(lp)) => (-lp.exp_m1()).ln(),
        _ => 0.0,
    }
}

fn chain(p: Partial, verdict: Verdict) -> Chain {
    let contents: Vec<Id> = p.steps.iter().map(|s| s.content).collect();
    Chain {
        template_id: template_id(&contents),
        results: p.steps.iter().map(|s| s.results.clone()).collect(),
        events: p.steps.iter().map(|s| s.event).collect(),
        step_log_scores: p.steps.iter().map(|s| (s.raw, s.combined)).collect(),
        stop_log_probs: p.steps.iter().map(|s| s.stop_log_prob).collect(),
        log_score: p.log_score,
        verdict,
        template: Template {
            steps: p.steps.into_iter().map(|s| s.step).collect(),
        },
    }
}
