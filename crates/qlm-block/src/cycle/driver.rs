//! The driver: beam, budgets, regions, templates, goal tests, deduplication and determinism.

use super::error::{ConfigError, CycleError, GoalError, ProposalError};
use super::executed::{score_executed, stop_term};
use super::invoke::check_operand;
use super::search::{Cut, Dedup, OnStateRefusal, SearchError, StepScore};
use super::template::{step_content, template_id};
use super::types::*;
use crate::effects::current_node;
use qlm_alu::Value;
use qlm_program::capability::Id;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::linalg::logsumexp;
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
) -> Result<CycleOutcome, CycleError> {
    if cfg.beam == 0 && cfg.search.cut == Cut::Applied {
        return Err(SearchError::BeamZero.into());
    }
    if cfg.search.score == StepScore::Executed && transforms.len() != 1 {
        return Err(SearchError::Transforms(transforms.len()).into());
    }
    if let Some(tr) = (transforms.iter()).find(|tr| tr.scorer().when() != cfg.search.score) {
        return Err(SearchError::ScorerWhen {
            kind: tr.kind().name(),
            scores: tr.scorer().when(),
            search: cfg.search.score,
        }
        .into());
    }
    if cfg.max_branches == 0 {
        return Err(ConfigError::MaxBranchesZero.into());
    }
    if goal.is_some_and(|n| g.kind(n).is_none()) {
        return Err(ConfigError::GoalNotANode.into());
    }
    if (cfg.kind_log_prior.iter()).any(|x| x.is_nan() || *x == f64::INFINITY) {
        return Err(ConfigError::KindLogPrior.into());
    }
    g.state_budgets().ok_or(ConfigError::NoStateBudgets)?;
    let mut order: Vec<usize> = (0..transforms.len()).collect();
    order.sort_by_key(|&i| transforms[i].kind());
    if order
        .windows(2)
        .any(|w| transforms[w[0]].kind() == transforms[w[1]].kind())
    {
        return Err(ConfigError::DuplicateKind.into());
    }
    let all: Vec<NodeId> = inputs.iter().chain(constants).copied().collect();
    if let Some(&n) = all.iter().find(|&&n| g.kind(n).is_none()) {
        return Err(ConfigError::NotANode(n).into());
    }
    if (1..all.len()).any(|i| all[..i].contains(&all[i])) {
        return Err(ConfigError::DuplicateInput.into());
    }
    // the whole search shares its inputs: a quantity that is history is refused here, once, not once
    // per extension. An ineligible Result stays a cut of the extensions that meet it
    for &n in &all {
        if let Err(super::ScorerError::NotCurrent { node, cause }) = check_operand(g, n) {
            return Err(ConfigError::NotCurrent { node, cause }.into());
        }
    }
    let mut initial = Vec::with_capacity(inputs.len());
    for &n in inputs {
        initial.push(if g.kind(n) == Some(NodeKind::Entity) {
            current_node(g, &t.effect, n)?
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
    let mut cut = Cuts::default();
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
            if propose_for(
                g, t, transforms, &order, cfg, pi, at, &mut work, &mut cands, &mut cut,
            )? {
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
            let before = cands.len();
            cands.retain(|c| seen.insert(c.template));
            cut.dedup += before - cands.len();
        }
        let last_depth = depth + 1 == cfg.max_steps;
        let depth_start = chains.len();

        let (mut next, mut applied, mut reached) = (Vec::new(), 0, false);
        let offered = cands.len();
        for (ci, c) in cands.into_iter().enumerate() {
            if cfg.search.cut == Cut::Applied && applied >= cfg.beam {
                cut.beam += offered - ci;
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
            let region = g.open_region(cfg.step.region)?;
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
                    g.discard_region(&region)?;
                    status = Some(Status::Spent);
                    break 'depths;
                }
                Ok(a)
                    if !a.reused
                        && !a.results.is_empty()
                        && a.results.iter().all(|&r| r >= start)
                        && a.event.is_none_or(|e| e >= start) =>
                {
                    a
                }
                // an equivalent computation the graph already held: nothing written in the region, every result
                // before it, no event (constitution rule 4)
                Ok(a)
                    if a.reused
                        && !a.results.is_empty()
                        && a.results.iter().all(|&r| r < start)
                        && a.event.is_none()
                        && g.len() == start =>
                {
                    a
                }
                other => {
                    g.discard_region(&region)?;
                    // a graph write the graph or the write contract refused: one failure, however it was written
                    let written = match &other {
                        Err(StepRefusal {
                            reason: RefusalReason::State(e),
                            ..
                        }) => Some(format!("{e:?}")),
                        Err(StepRefusal {
                            reason: RefusalReason::Write(e),
                            ..
                        }) => Some(format!("{e:?}")),
                        _ => None,
                    };
                    if let (OnStateRefusal::Fail, Some(e)) = (cfg.search.state, written) {
                        return Err(SearchError::StateWrite(e).into());
                    }
                    refused[k] += 1;
                    // an evaluated refusal is part of a complete search; a bound's is a cut, counted by kind
                    if let Err(r) = &other {
                        match r.reason.class() {
                            RefusalClass::Evaluated => {}
                            RefusalClass::Bound => bound_refused[k] += 1,
                            RefusalClass::ResultBound => cut.result_bound += 1,
                            RefusalClass::Budget => cut.budget += 1,
                            RefusalClass::Range => cut.range += 1,
                            RefusalClass::Undecided => cut.undecided += 1,
                            // a spent application stopped the cycle above (Status::Spent, its own cut)
                            RefusalClass::Spent => {}
                        }
                    }
                    continue;
                }
            };
            let mut child = at.clone();
            child.steps.push(StepRecord {
                application: chains.len(),
                offer: c.p.offer,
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
                    Err(GoalError::StopLogProb)
                }
                d => d.map_err(GoalError::Test),
            };
            let d = match d {
                Ok(d) => d,
                Err(e) => {
                    g.discard_region(&region)?;
                    return Err(e.into());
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
            if verdict == Verdict::Continue && last_depth {
                cut.max_steps += 1; // a derivation that wanted another step and had none left
            }
            if verdict == Verdict::Reject || (verdict == Verdict::Continue && last_depth) {
                let mut record = Rejection {
                    offers: child.steps.iter().map(|s| s.offer).collect(),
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
                        g.discard_region(&region)?;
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
                    g.discard_region(&region)?;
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
            cut.stopped = Some(depth + 1);
            break;
        }
        if cfg.search.cut == Cut::Parents {
            // the best `beam` continued children, by score (stable: ties in application order)
            next.sort_by(|a, b| {
                (b.log_score.partial_cmp(&a.log_score)).unwrap_or(std::cmp::Ordering::Equal)
            });
            cut.parents += next.len().saturating_sub(cfg.beam);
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
        completeness: cut.report(status, bound_refused.iter().sum::<u64>() as usize),
    })
}

/// What the bounds removed during one cycle ([`Completeness`]).
#[derive(Default)]
struct Cuts {
    beam: usize,
    parents: usize,
    dedup: usize,
    branches: usize,
    result_bound: usize,
    budget: usize,
    range: usize,
    unexamined: usize,
    max_steps: usize,
    undecided: usize,
    stopped: Option<usize>,
}

impl Cuts {
    fn report(&self, status: Option<Status>, bound: usize) -> Completeness {
        let counted = [
            (
                self.beam,
                CutBy::Beam {
                    not_applied: self.beam,
                },
            ),
            (
                self.parents,
                CutBy::Parents {
                    dropped: self.parents,
                },
            ),
            (
                self.dedup,
                CutBy::Dedup {
                    dropped: self.dedup,
                },
            ),
            (
                self.branches,
                CutBy::Branches {
                    refused: self.branches,
                },
            ),
            (bound, CutBy::Bound { refused: bound }),
            (
                self.result_bound,
                CutBy::ResultBound {
                    refused: self.result_bound,
                },
            ),
            (
                self.budget,
                CutBy::Budget {
                    refused: self.budget,
                },
            ),
            (
                self.range,
                CutBy::Range {
                    refused: self.range,
                },
            ),
            (
                self.unexamined,
                CutBy::TopK {
                    unexamined: self.unexamined,
                },
            ),
            (
                self.max_steps,
                CutBy::MaxSteps {
                    unextended: self.max_steps,
                },
            ),
            (
                self.undecided,
                CutBy::Undecided {
                    refused: self.undecided,
                },
            ),
        ];
        let mut cuts: Vec<CutBy> = (counted.into_iter())
            .filter(|(n, _)| *n > 0)
            .map(|(_, c)| c)
            .collect();
        cuts.extend(self.stopped.map(|depth| CutBy::Stopped { depth }));
        cuts.extend(match status {
            Some(Status::Spent) => Some(CutBy::Spent),
            Some(Status::Cancelled) => Some(CutBy::Cancelled),
            Some(Status::Full) => Some(CutBy::Full),
            Some(Status::Reached | Status::Exhausted) | None => None,
        });
        Completeness::from_cuts(cuts)
    }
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
    cut: &mut Cuts,
) -> Result<bool, CycleError> {
    let mut mine: Vec<(usize, Proposal, Id)> = Vec::new();
    for &ti in order {
        let tr = transforms[ti];
        let k = tr.kind().index();
        let allowance = cfg.max_work[k].saturating_sub(work[k]);
        let proposed = match tr.propose(g, t, at, &cfg.step, allowance) {
            // An expired Result invalidates this extension only. A quantity is a problem input, checked
            // when the search started. Malformed dependencies and other scorer failures abort the search.
            Err(super::TransformError::Scorer(super::ScorerError::IneligibleResult { .. })) => {
                cut.undecided += 1;
                continue;
            }
            other => other.map_err(ProposalError::Transform)?,
        };
        work[k] = work[k].saturating_add(proposed.work);
        cut.unexamined += proposed.unexamined;
        if proposed.spent || proposed.work > allowance {
            return Ok(true); // the kind's work account ran out while proposing
        }
        for p in proposed.proposals {
            if p.kind != tr.kind() {
                return Err(ProposalError::WrongKind {
                    transform: tr.kind().name(),
                    step: p.kind.name(),
                }
                .into());
            }
            if p.log_prob.is_nan() || p.log_prob == f64::INFINITY {
                return Err(ProposalError::LogProb.into());
            }
            let resolves = |r: &Ref| match *r {
                Ref::State { entity, version } => at.version_node(entity, version).is_some(),
                _ => at.node(r).is_some(),
            };
            if !p.operands.iter().all(resolves) {
                return Err(ProposalError::MissingOperand {
                    kind: p.kind.name(),
                }
                .into());
            }
            // a new independent branch only within max_branches
            if p.log_prob == f64::NEG_INFINITY {
                continue;
            }
            if p.operands.iter().all(|r| r.step().is_none()) && at.branches() >= cfg.max_branches {
                cut.branches += 1;
                continue;
            }
            let content =
                step_content(at, p.kind, p.op, &p.operands).map_err(ProposalError::Content)?;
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

fn chain(p: Partial, verdict: Verdict) -> Chain {
    let contents: Vec<Id> = p.steps.iter().map(|s| s.content).collect();
    Chain {
        offers: p.steps.iter().map(|s| s.offer).collect(),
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
