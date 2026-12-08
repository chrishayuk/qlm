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
/// Per depth, for each derivation of the frontier (initially the empty one): every transform proposes; the
/// driver drops proposals that repeat one of the derivation's steps, or that start a new independent branch (read
/// no earlier step) beyond `max_branches`; adds `kind_log_prior` and renormalises over the union. A candidate's
/// score is its derivation's plus the step's combined log-probability. Candidates are deduplicated by template id
/// (the first in order is kept) and ordered by score, ties by kind (Invoke, Effect, Dense), op id, operand refs, then
/// frontier position and template id. They are applied in that order, each in its own region, until `beam` are
/// applied:
/// - a refusal (or a step past its kind's work bound) discards the region and writes nothing;
/// - otherwise the goal test decides. Accept (only for a connected derivation: an Accept with a dead branch is
///   taken as Continue) and Continue commit; the stopping term enters the score. Reject commits the Results marked
///   [`super::REJECTED`] while `max_rejected_nodes` allows, else discards them; either way a [`Rejection`] record is
///   kept. Continue derivations form the next frontier.
///
/// The cycle stops: Reached after the depth where a derivation was accepted; Spent when the next application would
/// pass an expansion account or a step would pass a work account; Cancelled when `cancel` is set (checked before
/// every application); otherwise Exhausted. An error (a malformed argument, a transform's refused enumeration, a
/// malformed stopping probability) returns `Err`; steps already applied stay committed.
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
    if cfg.beam == 0 {
        return Err("a beam of 0".into());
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
            propose_for(g, t, transforms, &order, cfg, pi, at, &mut cands)?;
        }
        cands.sort_by(|a, b| {
            (b.total.total_cmp(&a.total))
                .then(a.p.kind.cmp(&b.p.kind))
                .then(a.p.op.cmp(&b.p.op))
                .then(a.p.operands.cmp(&b.p.operands))
                .then(a.parent.cmp(&b.parent))
                .then(a.template.cmp(&b.template))
        });
        let mut seen = HashSet::new();
        cands.retain(|c| seen.insert(c.template));

        let (mut next, mut applied, mut reached) = (Vec::new(), 0, false);
        for c in cands {
            if applied >= cfg.beam {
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
            let region = g.open_region(cfg.step.region).map_err(err)?;
            let start = region.start();
            let a = match transforms[c.transform].apply(g, t, at, &c.p, &cfg.step) {
                Ok(a) if !a.results.is_empty() && a.results.iter().all(|&r| r >= start) => a,
                _ => {
                    g.discard_region(&region).map_err(err)?;
                    refused[k] += 1;
                    continue;
                }
            };
            if work[k].saturating_add(a.work) > cfg.max_work[k] {
                g.discard_region(&region).map_err(err)?;
                status = Some(Status::Spent);
                break 'depths;
            }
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
                stop_log_prob: None,
            });
            child.log_score = c.total;
            let d = test.test(g, t, goal, &a.results, &child);
            if d.stop_log_prob.is_some_and(|x| x.is_nan() || x > 0.0) {
                g.discard_region(&region).map_err(err)?;
                return Err("a stopping log-probability that is NaN or above 0".into());
            }
            // dead branches are never accepted
            let verdict = match d.verdict {
                Verdict::Accept if !child.is_connected() => Verdict::Continue,
                v => v,
            };
            child.log_score += match (verdict, d.stop_log_prob) {
                (Verdict::Accept, Some(lp)) => lp,
                (Verdict::Continue, Some(lp)) => (-lp.exp_m1()).ln(),
                _ => 0.0,
            };
            child.steps.last_mut().expect("pushed").stop_log_prob = d.stop_log_prob;
            work[k] += a.work;
            applied += 1;
            if verdict == Verdict::Reject {
                let mut record = Rejection {
                    template_id: c.template,
                    step: depth,
                    kind: c.p.kind,
                    op: c.p.op,
                    verdict,
                    log_score: child.log_score,
                    results: None,
                };
                let fits = rejected_nodes + a.results.len() <= cfg.max_rejected_nodes;
                let marked = fits
                    && (a.results.iter())
                        .all(|&r| g.set_attr(r, t.rejected, Value::Bool(true)).is_ok());
                let keep: Vec<NodeId> = (start..g.len()).collect();
                match marked.then(|| g.commit_region(&region, &keep)) {
                    Some(Ok(remap)) => {
                        rejected_nodes += a.results.len();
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
                    g.discard_region(&region).map_err(err)?;
                    work[k] -= a.work;
                    applied -= 1;
                    refused[k] += 1;
                    continue;
                }
            };
            let last = child.steps.last_mut().expect("pushed");
            for r in &mut last.results {
                *r = remap.get(*r).expect("every region node is kept");
            }
            if verdict == Verdict::Continue {
                next.push(child.clone());
            } else {
                reached = true;
            }
            chains.push((child, verdict));
        }
        if reached {
            status = Some(Status::Reached);
            break;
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
    })
}

/// Every transform's proposals for derivation `at` (frontier position `pi`), checked, filtered and scored.
#[allow(clippy::too_many_arguments)]
fn propose_for(
    g: &Graph,
    t: &CycleTypes,
    transforms: &[&dyn Transform],
    order: &[usize],
    cfg: &CycleConfig,
    pi: usize,
    at: &Partial,
    out: &mut Vec<Candidate>,
) -> Result<(), String> {
    let mut mine: Vec<(usize, Proposal, Id)> = Vec::new();
    for &ti in order {
        let tr = transforms[ti];
        for p in tr.propose(g, t, at, &cfg.step)? {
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
        return Ok(());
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
    Ok(())
}

fn chain(p: Partial, verdict: Verdict) -> Chain {
    let contents: Vec<Id> = p.steps.iter().map(|s| s.content).collect();
    Chain {
        template_id: template_id(&contents),
        results: p.steps.iter().map(|s| s.results.clone()).collect(),
        step_log_scores: p.steps.iter().map(|s| (s.raw, s.combined)).collect(),
        stop_log_probs: p.steps.iter().map(|s| s.stop_log_prob).collect(),
        log_score: p.log_score,
        verdict,
        template: Template {
            steps: p.steps.into_iter().map(|s| s.step).collect(),
        },
    }
}
