//! The bounded cycle driver with the invoke kind (`qlm_block::cycle`): compositions, trees, templates and their
//! deduplication, rejected isolation, budgets, cancellation, determinism and atomicity. Capabilities:
//! MID-CURRICULUM-001's frozen library (qlm-synth fixture). Goal tests that compare values are ORACLES: evaluation
//! controls of these tests, never inference.

mod cycle_support;

use cycle_support::*;
use qlm_block::cycle::*;
use qlm_block::invoke::{operands, BindTable, Bindings, Invocable};
use qlm_block::state::NodeId;
use qlm_block::state::{Graph, Mode, ModelRef, NodeKind};
use std::sync::atomic::{AtomicBool, Ordering};

const NEG: f64 = f64::NEG_INFINITY;

type Test<'a> = dyn Fn(&Graph, &CycleTypes, &[NodeId], &Partial) -> Verdict + 'a;

/// An oracle (evaluation control): accept a Result holding `want`.
fn oracle(want: i64) -> Box<Test<'static>> {
    Box::new(move |g, t, r, _| {
        if value(g, t, r[0]) == Some(want) {
            Verdict::Accept
        } else {
            Verdict::Continue
        }
    })
}

fn always(v: Verdict) -> Box<Test<'static>> {
    Box::new(move |_, _, _, _| v)
}

#[allow(clippy::too_many_arguments)]
fn run(
    g: &mut Graph,
    t: &CycleTypes,
    inputs: &[NodeId],
    consts: &[NodeId],
    caps: &[Invocable],
    address: &dyn qlm_block::cycle::Scorer,
    bind: &BindTable,
    test: &Test<'_>,
    cfg: &CycleConfig,
    cancel: Option<&AtomicBool>,
) -> Result<CycleOutcome, CycleError> {
    let alu = alu();
    let inv = InvokeTransform {
        caps,
        binding: qlm_block::cycle::Binding::Counted {
            address,
            bind,
            extra: None,
        },
        alu: &alu,
    };
    run_cycle(g, t, None, inputs, consts, &[&inv], &test, cfg, cancel)
}

/// The steps `cap(v, v)` takes.
fn exec_work(cap: &Invocable, v: i64) -> u64 {
    let (r, _, used) = cap.apply_counted(&[qlm_alu::Value::int(v), qlm_alu::Value::int(v)], &alu());
    assert!(r.is_some());
    used
}

fn step(op: &Invocable, operands: Vec<Ref>) -> TemplateStep {
    TemplateStep {
        kind: Kind::Invoke,
        op: op.id,
        operands,
    }
}

/// MULTIPLY, ADD, QUOTIENT; binding counted so that add takes (quantity, constant:1), multiply (quantity, result)
/// and quotient (result, constant:2).
fn triangular_tables() -> (Vec<Invocable>, BindTable) {
    let c = caps(&[
        "arithmetic.multiply",
        "arithmetic.add",
        "arithmetic.quotient",
    ]);
    let mut b = BindTable::new(0.5).unwrap();
    for _ in 0..5 {
        b.count(1, 2, 0, &["kind:quantity".into()]).unwrap();
        b.count(1, 2, 1, &["constant:1".into()]).unwrap();
        b.count(0, 2, 0, &["kind:quantity".into()]).unwrap();
        b.count(0, 2, 1, &["kind:result".into()]).unwrap();
        b.count(2, 2, 0, &["kind:result".into()]).unwrap();
        b.count(2, 2, 1, &["constant:2".into()]).unwrap();
    }
    (c, b)
}

#[test]
fn a_composition_reaches_triangular() {
    let (c, b) = triangular_tables();
    let (mut g, t) = graph();
    let n = quantity(&mut g, &t, 9);
    let (one, two) = (constant(&mut g, &t, 1), constant(&mut g, &t, 2));
    // the research scorer's per-step address scores (multiply, add, quotient)
    let address = by_depth(vec![
        vec![-3.0, 0.0, -3.0],
        vec![0.0, -3.0, -3.0],
        vec![-3.0, -3.0, 0.0],
    ]);
    let out = run(
        &mut g,
        &t,
        &[n],
        &[one, two],
        &c,
        &address,
        &b,
        &*oracle(45),
        &config(3, 4, Bindings::Distinct),
        None,
    )
    .unwrap();
    assert_eq!(out.status, Status::Reached);
    let best = &out.chains[0];
    assert_eq!(best.verdict, Verdict::Accept);
    // triangular(n) = quotient(multiply(n, add(n, 1)), 2)
    let want = vec![
        step(&c[1], vec![Ref::Input(0), Ref::Constant(0)]),
        step(&c[0], vec![Ref::Input(0), Ref::Step { step: 0, output: 0 }]),
        step(
            &c[2],
            vec![Ref::Step { step: 1, output: 0 }, Ref::Constant(1)],
        ),
    ];
    assert_eq!(best.template.steps, want);
    let r: Vec<NodeId> = best.results.iter().map(|s| s[0]).collect();
    let vals: Vec<Option<i64>> = r.iter().map(|&x| value(&g, &t, x)).collect();
    assert_eq!(vals, [Some(10), Some(90), Some(45)]);
    // the derivation's derived_from tree
    assert_eq!(derived_from(&g, &t, r[0]), [n, one]);
    assert_eq!(derived_from(&g, &t, r[1]), [n, r[0]]);
    assert_eq!(derived_from(&g, &t, r[2]), [r[1], two]);
    let p = g.provenance(r[2]).unwrap();
    assert_eq!(
        (p.mode, p.by),
        (Mode::Acquired, Some(ModelRef(c[2].id.bytes())))
    );
    // per-step scores: one kind and no prior, so combined = raw, except where the driver dropped a proposal (a
    // repeated step, a branch past max_branches) and renormalised the rest, which can only raise it
    assert_eq!(best.step_log_scores.len(), 3);
    assert!((best.step_log_scores[0].0 - best.step_log_scores[0].1).abs() < 1e-12);
    for &(raw, combined) in &best.step_log_scores {
        assert!(raw < 0.0 && combined <= 0.0 && combined >= raw - 1e-12);
    }
    let sum: f64 = best.step_log_scores.iter().map(|s| s.1).sum();
    assert!((sum - best.log_score).abs() < 1e-12);
    // the template id is the content id of its steps
    let ids: Vec<_> = (out.chains.iter())
        .filter(|ch| ch.template.steps == want)
        .map(|ch| ch.template_id)
        .collect();
    assert_eq!(ids, [best.template_id]);
}

#[test]
fn independent_branches_join_into_a_tree() {
    let c = caps(&["arithmetic.multiply", "arithmetic.add"]);
    let (mut g, t) = graph();
    let (x, y) = (quantity(&mut g, &t, 3), quantity(&mut g, &t, 4));
    // g(x) = x*x and h(y) = y+y are independent; f(g, h) = g * h joins them: 9, 8, 72
    let address = by_depth(vec![vec![0.0, NEG], vec![NEG, 0.0], vec![0.0, NEG]]);
    let b = BindTable::new(0.5).unwrap();
    let mut cfg = config(3, 400, Bindings::WithRepetition);
    cfg.max_branches = 2;
    let out = run(
        &mut g,
        &t,
        &[x, y],
        &[],
        &c,
        &address,
        &b,
        &*oracle(72),
        &cfg,
        None,
    )
    .unwrap();
    assert_eq!(out.status, Status::Reached);
    let r0 = Ref::Step { step: 0, output: 0 };
    let r1 = Ref::Step { step: 1, output: 0 };
    let tree = (out.chains.iter())
        .filter(|ch| ch.verdict == Verdict::Accept)
        .find(|ch| {
            let s = &ch.template.steps;
            s[0].operands == [Ref::Input(0), Ref::Input(0)]
                && s[1].operands == [Ref::Input(1), Ref::Input(1)]
                && (s[2].operands == [r0, r1] || s[2].operands == [r1, r0])
        })
        .expect("f(g(x), h(y))");
    let r: Vec<NodeId> = tree.results.iter().map(|s| s[0]).collect();
    let mut merged = derived_from(&g, &t, r[2]);
    merged.sort();
    assert_eq!(merged, [r[0], r[1]]);
    assert_eq!(derived_from(&g, &t, r[0]), [x, x]);
    assert_eq!(derived_from(&g, &t, r[1]), [y, y]);
    assert_eq!(
        [r[0], r[1], r[2]].map(|n| value(&g, &t, n)),
        [Some(9), Some(8), Some(72)]
    );
}

#[test]
fn a_dead_branch_is_never_accepted() {
    let c = caps(&["arithmetic.multiply", "arithmetic.add"]);
    let (mut g, t) = graph();
    let (x, y) = (quantity(&mut g, &t, 3), quantity(&mut g, &t, 4));
    let mut cfg = config(2, 400, Bindings::WithRepetition);
    cfg.max_branches = 2;
    // the test accepts anything at depth 2; the driver accepts only connected derivations
    let test: Box<Test<'static>> = Box::new(|_, _, _, at| {
        if at.depth() == 2 {
            Verdict::Accept
        } else {
            Verdict::Continue
        }
    });
    let out = run(
        &mut g,
        &t,
        &[x, y],
        &[],
        &c,
        &uniform(2),
        &BindTable::new(0.5).unwrap(),
        &*test,
        &cfg,
        None,
    )
    .unwrap();
    assert_eq!(out.status, Status::Reached);
    let connected = |t: &Template| t.steps[1].operands.iter().any(|r| r.step() == Some(0));
    // every two-step chain is accepted and connected
    let two: Vec<&Chain> = (out.chains.iter())
        .filter(|ch| ch.template.steps.len() == 2)
        .collect();
    assert!(!two.is_empty());
    for ch in two {
        assert!(
            ch.verdict == Verdict::Accept && connected(&ch.template),
            "{ch:?}"
        );
    }
    // a dead-branch Accept is taken as Continue; at the last depth that is stored as a rejection record
    // (verdict Continue), not a chain
    let dead: Vec<&Rejection> = (out.rejected.iter())
        .filter(|r| r.template.steps.len() == 2)
        .collect();
    assert!(!dead.is_empty());
    for r in dead {
        assert!(
            r.verdict == Verdict::Continue && !connected(&r.template),
            "{r:?}"
        );
    }
}
#[test]
fn max_branches_bounds_independent_branches() {
    let c = caps(&["arithmetic.multiply", "arithmetic.add"]);
    for max in [1, 2] {
        let (mut g, t) = graph();
        let (x, y) = (quantity(&mut g, &t, 3), quantity(&mut g, &t, 4));
        let mut cfg = config(3, 50, Bindings::WithRepetition);
        cfg.max_branches = max;
        let out = run(
            &mut g,
            &t,
            &[x, y],
            &[],
            &c,
            &uniform(2),
            &BindTable::new(0.5).unwrap(),
            &*always(Verdict::Continue),
            &cfg,
            None,
        )
        .unwrap();
        // every bound that removed something is reported: the beam over applications, repeated templates, and
        // proposals past max_branches; the last depth's continues were never extended
        let (beam, dedup, branches) = if max == 1 {
            (998, 132, 464)
        } else {
            (1180, 224, 176)
        };
        assert_eq!(
            out.completeness,
            Completeness::Cut(vec![
                CutBy::Beam { not_applied: beam },
                CutBy::Dedup { dropped: dedup },
                CutBy::Branches { refused: branches },
                CutBy::MaxSteps { unextended: 50 },
            ])
        );
        assert_eq!(out.status, Status::Exhausted);
        let most = (out.chains.iter())
            .map(|ch| {
                (ch.template.steps.iter())
                    .filter(|s| s.operands.iter().all(|r| r.step().is_none()))
                    .count()
            })
            .max()
            .unwrap();
        assert_eq!(most, max);
    }
    let (mut g, t) = graph();
    let x = quantity(&mut g, &t, 3);
    let mut cfg = config(1, 1, Bindings::Distinct);
    cfg.max_branches = 0;
    let e = run(
        &mut g,
        &t,
        &[x],
        &[],
        &c,
        &uniform(2),
        &BindTable::new(0.5).unwrap(),
        &*always(Verdict::Continue),
        &cfg,
        None,
    );
    assert_eq!(
        e.unwrap_err(),
        CycleError::Config(ConfigError::MaxBranchesZero)
    );
}
#[test]
fn templates_collapse_by_content_not_by_value() {
    let c = caps(&["arithmetic.multiply", "arithmetic.add"]);
    let (mut g, t) = graph();
    let x = quantity(&mut g, &t, 2);
    let out = run(
        &mut g,
        &t,
        &[x],
        &[],
        &c,
        &uniform(2),
        &BindTable::new(0.5).unwrap(),
        &*always(Verdict::Continue),
        &config(3, 10_000, Bindings::WithRepetition),
        None,
    )
    .unwrap();
    // a template already proposed at a depth is dropped, a cut; so is a branch past max_branches, and the last
    // depth's continues were never extended
    assert_eq!(
        out.completeness,
        Completeness::Cut(vec![
            CutBy::Dedup { dropped: 30 },
            CutBy::Branches { refused: 28 },
            CutBy::MaxSteps { unextended: 150 },
        ])
    );
    // the last depth's Continues are rejection records (verdict Continue): templates of both
    let templates: Vec<(&Template, qlm_program::capability::Id)> = (out.chains.iter())
        .map(|ch| (&ch.template, ch.template_id))
        .chain(out.rejected.iter().map(|r| (&r.template, r.template_id)))
        .collect();
    assert!(out
        .rejected
        .iter()
        .all(|r| r.verdict == Verdict::Continue && r.step == 2));
    // no two derivations share a template id
    let mut ids: Vec<_> = templates.iter().map(|(_, id)| *id).collect();
    ids.sort();
    let all = ids.len();
    ids.dedup();
    assert_eq!(ids.len(), all);
    // equal values, different templates: add(x, x) = multiply(x, x) = 4, both kept
    let first: Vec<&Chain> = (out.chains.iter())
        .filter(|ch| ch.template.steps.len() == 1 && value(&g, &t, last(ch)) == Some(4))
        .collect();
    assert_eq!(first.len(), 2);
    assert_ne!(first[0].template.steps[0].op, first[1].template.steps[0].op);
    // two orders of independent steps, one template: [s0, add(r0, x), multiply(r0, x)] in either order
    let r0 = Ref::Step { step: 0, output: 0 };
    let s0 = step(&c[0], vec![Ref::Input(0), Ref::Input(0)]);
    let is = |t: &Template, a: usize, m: usize| {
        let s = &t.steps;
        s.len() == 3
            && s[0] == s0
            && s[a].op == c[1].id
            && s[a].operands == [r0, Ref::Input(0)]
            && s[m].op == c[0].id
            && s[m].operands == [r0, Ref::Input(0)]
    };
    let either: Vec<&Template> = (templates.iter())
        .map(|(t, _)| *t)
        .filter(|t| is(t, 1, 2) || is(t, 2, 1))
        .collect();
    assert_eq!(either.len(), 1);
    // and the ids agree with the order-free definition
    let a = Partial {
        inputs: vec![x],
        constants: vec![],
        initial: vec![None],
        steps: vec![],
        log_score: 0.0,
    };
    let c0 = step_content(&a, Kind::Invoke, c[0].id, &s0.operands).unwrap();
    let ids = [
        c0,
        step_content(&a, Kind::Invoke, c[1].id, &s0.operands).unwrap(),
    ];
    assert_eq!(template_id(&ids), template_id(&[ids[1], ids[0]]));
}

#[test]
fn a_rejected_result_is_never_an_operand() {
    let c = caps(&["arithmetic.multiply", "arithmetic.add"]);
    let (mut g, t) = graph();
    let (x, y) = (quantity(&mut g, &t, 3), quantity(&mut g, &t, 4));
    // reject every Result holding 7 (= 3 + 4)
    let test: Box<Test> = Box::new(|g, t, r, _| {
        if value(g, t, r[0]) == Some(7) {
            Verdict::Reject
        } else {
            Verdict::Continue
        }
    });
    let mut cfg = config(3, 10_000, Bindings::WithRepetition);
    cfg.max_branches = 2;
    // the last depth's Continues are stored as evidence too (verdict Continue), within the same bound
    cfg.max_rejected_nodes = 100_000;
    let out = run(
        &mut g,
        &t,
        &[x, y],
        &[],
        &c,
        &uniform(2),
        &BindTable::new(0.5).unwrap(),
        &*test,
        &cfg,
        None,
    )
    .unwrap();
    let rejected: Vec<NodeId> = (out.rejected.iter())
        .filter(|r| r.verdict == Verdict::Reject)
        .flat_map(|r| r.results.clone().expect("stored within the budget"))
        .collect();
    assert!(!rejected.is_empty());
    for &r in &rejected {
        assert!(is_rejected(&g, r));
        assert_eq!(g.kind(r), Some(NodeKind::Result)); // kept as evidence
        assert_eq!(value(&g, &t, r), Some(7));
    }
    assert!(out.chains.iter().all(|ch| ch.verdict != Verdict::Reject));
    // no Result of any chain was derived from a rejected one, and no chain holds one
    for n in g.nodes_of(NodeKind::Result) {
        assert!(derived_from(&g, &t, n)
            .iter()
            .all(|d| !rejected.contains(d)));
    }
    for ch in &out.chains {
        assert!(ch.results.iter().flatten().all(|n| !rejected.contains(n)));
    }
    // invoke's graph-wide operands skip them too
    let ops = operands(&g, &t.quantity, &|_| vec![]).unwrap();
    assert!(ops.iter().all(|o| !rejected.contains(&o.node)));
}

#[test]
fn rejected_storage_is_bounded_and_every_rejection_is_recorded() {
    let c = caps(&["arithmetic.multiply", "arithmetic.add"]);
    let (mut g, t) = graph();
    let x = quantity(&mut g, &t, 3);
    let mut cfg = config(1, 100, Bindings::WithRepetition);
    cfg.max_rejected_nodes = 1;
    let out = run(
        &mut g,
        &t,
        &[x],
        &[],
        &c,
        &uniform(2),
        &BindTable::new(0.5).unwrap(),
        &*always(Verdict::Reject),
        &cfg,
        None,
    )
    .unwrap();
    // multiply(x, x) and add(x, x): two rejections, one stored
    assert_eq!(out.rejected.len(), 2);
    assert!(out.rejected[0].results.is_some() && out.rejected[1].results.is_none());
    assert_eq!(g.nodes_of(NodeKind::Result).len(), 1);
    for r in &out.rejected {
        assert_eq!(
            (r.step, r.kind, r.verdict),
            (0, Kind::Invoke, Verdict::Reject)
        );
        assert!(r.log_score <= 0.0);
    }
    assert_ne!(out.rejected[0].template_id, out.rejected[1].template_id);
    assert!(out.chains.is_empty());
    assert_eq!(out.expansions_by_kind, [2, 0, 0]);
}

#[test]
fn a_scored_goal_changes_the_beam_order() {
    let c = caps(&["arithmetic.multiply", "arithmetic.add"]);
    // the beam keeps one derivation per depth; which one continues decides what depth 2 can reach
    let go = |stop: bool| {
        let (mut g, t) = graph();
        let x = quantity(&mut g, &t, 3);
        let address = by_depth(vec![vec![0.0, -1.0], vec![0.0, 0.0]]);
        // one feature: the Result's value (no gold answer); a large value says "stop here"
        let features = |g: &Graph, _: Option<NodeId>, r: &[NodeId], _: &Partial| {
            let v = g
                .attr(r[0], g.types.get("value").unwrap())
                .unwrap()
                .to_string();
            vec![v.parse::<f64>().unwrap()]
        };
        let scored = ScoredGoal {
            features: &features,
            weights: vec![if stop { 4.0 } else { 0.0 }],
            bias: -20.0,
            accept_at: 0.99,
        };
        let mut cfg = config(2, 2, Bindings::WithRepetition);
        cfg.max_expansions = [3, 0, 0];
        let alu = alu();
        let b = BindTable::new(0.5).unwrap();
        let inv = InvokeTransform {
            caps: &c,
            binding: qlm_block::cycle::Binding::Counted {
                address: &address,
                bind: &b,
                extra: None,
            },
            alu: &alu,
        };
        let out = run_cycle(&mut g, &t, None, &[x], &[], &[&inv], &scored, &cfg, None).unwrap();
        (out, g)
    };
    let (plain, _) = go(false);
    let (stopping, _) = go(true);
    // depth 0: multiply(x, x) = 9 scores above add(x, x) = 6. P(stop | 9) = σ(16) ≈ 1 is accepted, and the
    // add branch continues; without the stopping weight, both continue and multiply's extension comes first
    // (the last depth's Continue is a rejection record with verdict Continue)
    let first = |o: &CycleOutcome| -> Vec<Vec<TemplateStep>> {
        (o.chains.iter())
            .map(|ch| ch.template.steps.clone())
            .chain(o.rejected.iter().map(|r| r.template.steps.clone()))
            .collect()
    };
    assert_ne!(first(&plain), first(&stopping));
    assert_eq!(stopping.status, Status::Reached);
    let acc = &stopping.chains[0];
    assert_eq!(
        (acc.verdict, acc.template.steps[0].op),
        (Verdict::Accept, c[0].id)
    );
    assert!(acc.stop_log_probs[0].unwrap() > -1e-6);
    // the continuing derivation paid log(1 - P(stop)) in its score
    let cont = stopping
        .chains
        .iter()
        .find(|ch| ch.verdict == Verdict::Continue)
        .unwrap();
    let (_, combined) = cont.step_log_scores[0];
    let lp = cont.stop_log_probs[0].unwrap();
    assert!((cont.log_score - (combined + (-lp.exp_m1()).ln())).abs() < 1e-12);
    assert!(plain
        .chains
        .iter()
        .all(|ch| ch.verdict == Verdict::Continue));
    assert!(plain
        .rejected
        .iter()
        .all(|r| r.verdict == Verdict::Continue && r.step == 1));
}

#[test]
fn a_type_goal_is_a_value_free_baseline() {
    let c = caps(&["arithmetic.add"]);
    let (mut g, t) = graph();
    let x = quantity(&mut g, &t, 3);
    let goal = TypeGoal {
        kind: NodeKind::Result,
        carries: Some(t.quantity.value),
    };
    let alu = alu();
    let b = BindTable::new(0.5).unwrap();
    let s = uniform(1);
    let inv = InvokeTransform {
        caps: &c,
        binding: qlm_block::cycle::Binding::Counted {
            address: &s,
            bind: &b,
            extra: None,
        },
        alu: &alu,
    };
    let cfg = config(2, 4, Bindings::WithRepetition);
    let out = run_cycle(&mut g, &t, None, &[x], &[], &[&inv], &goal, &cfg, None).unwrap();
    assert_eq!(out.status, Status::Reached);
    assert_eq!(out.chains[0].template.steps.len(), 1);
    assert_eq!(out.chains[0].stop_log_probs, [None]);
}
#[test]
fn expansions_are_bounded_per_kind_exactly() {
    let c = caps(&["arithmetic.multiply", "arithmetic.add"]);
    let (mut g, t) = graph();
    let x = quantity(&mut g, &t, 3);
    let mut cfg = config(3, 100, Bindings::WithRepetition);
    cfg.max_expansions = [3, 0, 0];
    let out = run(
        &mut g,
        &t,
        &[x],
        &[],
        &c,
        &uniform(2),
        &BindTable::new(0.5).unwrap(),
        &*always(Verdict::Continue),
        &cfg,
        None,
    )
    .unwrap();
    assert_eq!(
        out.completeness,
        Completeness::Cut(vec![CutBy::Branches { refused: 4 }, CutBy::Spent])
    );
    assert_eq!(out.status, Status::Spent);
    assert_eq!(out.expansions_by_kind, [3, 0, 0]);
    assert_eq!(out.chains.len(), 3);
    assert_eq!(g.nodes_of(NodeKind::Result).len(), 3);
}

#[test]
fn work_is_bounded_per_kind_exactly() {
    let c = caps(&["arithmetic.multiply", "arithmetic.add"]);
    let go = |max_exp: u64, max_work: u64| {
        let (mut g, t) = graph();
        let x = quantity(&mut g, &t, 3);
        let mut cfg = config(2, 100, Bindings::WithRepetition);
        cfg.max_expansions = [max_exp, 0, 0];
        cfg.max_work = [max_work, 0, 0];
        let b = BindTable::new(0.5).unwrap();
        let out = run(
            &mut g,
            &t,
            &[x],
            &[],
            &c,
            &uniform(2),
            &b,
            &*always(Verdict::Continue),
            &cfg,
            None,
        )
        .unwrap();
        (out, g.nodes_of(NodeKind::Result).len())
    };
    // the work charged: depth 0's proposing (multiply(3, 3) and add(3, 3) executed to test definedness), then
    // each application
    let (mul, add) = (exec_work(&c[0], 3), exec_work(&c[1], 3));
    let propose = mul + add;
    // ties break by op id: add(x, x) is applied first
    let w1 = go(1, u64::MAX).0.work_by_kind[0];
    assert_eq!(w1, propose + add);
    let w2 = propose + add + mul;
    // exactly at the bound: depth 0's two steps fit; depth 1's proposing finds nothing left and the cycle is
    // spent there, before a third application
    let (out, results) = go(u64::MAX, w2);
    assert_eq!(out.status, Status::Spent);
    assert_eq!(out.work_by_kind, [w2, 0, 0]);
    assert_eq!((out.chains.len(), results), (2, 2));
    assert_eq!(out.expansions_by_kind, [2, 0, 0]);
    // one short: the second application is capped at what is left, runs out, and is discarded. The work done
    // is exactly the bound, never past it
    let (out, results) = go(u64::MAX, w2 - 1);
    assert_eq!(out.status, Status::Spent);
    assert_eq!(out.work_by_kind, [w2 - 1, 0, 0]);
    assert_eq!((out.chains.len(), results), (1, 1));
    // a bound proposing cannot finish: spent while proposing, nothing applied, work exactly the bound
    let (out, results) = go(u64::MAX, mul - 1);
    assert_eq!(out.status, Status::Spent);
    assert_eq!(out.work_by_kind, [mul - 1, 0, 0]);
    assert_eq!((out.expansions_by_kind, results), ([0, 0, 0], 0));
}

#[test]
fn cancellation_stops_before_the_next_application() {
    let c = caps(&["arithmetic.multiply", "arithmetic.add"]);
    let (mut g, t) = graph();
    let x = quantity(&mut g, &t, 3);
    let b = BindTable::new(0.5).unwrap();
    let cfg = config(3, 100, Bindings::WithRepetition);
    let flag = AtomicBool::new(true);
    let out = run(
        &mut g,
        &t,
        &[x],
        &[],
        &c,
        &uniform(2),
        &b,
        &*always(Verdict::Continue),
        &cfg,
        Some(&flag),
    )
    .unwrap();
    assert_eq!(out.completeness, Completeness::Cut(vec![CutBy::Cancelled]));
    assert_eq!(out.status, Status::Cancelled);
    assert_eq!((out.expansions_by_kind, out.chains.len()), ([0; 3], 0));
    // cancelled by the first goal test: exactly one step applied
    let flag = AtomicBool::new(false);
    let test: Box<Test<'_>> = Box::new(|_, _, _, _| {
        flag.store(true, Ordering::Relaxed);
        Verdict::Continue
    });
    let out = run(
        &mut g,
        &t,
        &[x],
        &[],
        &c,
        &uniform(2),
        &b,
        &*test,
        &cfg,
        Some(&flag),
    )
    .unwrap();
    assert_eq!(out.status, Status::Cancelled);
    assert_eq!((out.expansions_by_kind, out.chains.len()), ([1, 0, 0], 1));
}

#[test]
fn runs_are_deterministic_and_ties_break_by_op_then_operands() {
    let c = caps(&["arithmetic.multiply", "arithmetic.add"]);
    let once = || {
        let (mut g, t) = graph();
        let (x, y) = (quantity(&mut g, &t, 3), quantity(&mut g, &t, 4));
        let b = BindTable::new(0.5).unwrap();
        let out = run(
            &mut g,
            &t,
            &[x, y],
            &[],
            &c,
            &uniform(2),
            &b,
            &*always(Verdict::Continue),
            &config(2, 5, Bindings::WithRepetition),
            None,
        )
        .unwrap();
        (out, fingerprint(&g))
    };
    let (a, fa) = once();
    let (b, fb) = once();
    assert_eq!(a, b);
    assert_eq!(fa, fb);
    // every first step ties (uniform address, uncounted binding): the beam keeps the first five by op id, then
    // operand refs
    let mut all: Vec<(qlm_program::capability::Id, Vec<Ref>)> = Vec::new();
    for cap in &c {
        for i in 0..2 {
            for j in 0..2 {
                all.push((cap.id, vec![Ref::Input(i), Ref::Input(j)]));
            }
        }
    }
    all.sort();
    let mut kept: Vec<(qlm_program::capability::Id, Vec<Ref>)> = (a.chains.iter())
        .filter(|ch| ch.template.steps.len() == 1)
        .map(|ch| {
            (
                ch.template.steps[0].op,
                ch.template.steps[0].operands.clone(),
            )
        })
        .collect();
    kept.sort();
    assert_eq!(kept, all[..5]);
}

#[test]
fn a_refused_step_leaves_the_graph_unchanged() {
    let c = caps(&["arithmetic.multiply", "arithmetic.add"]);
    let (mut g, t) = graph();
    let x = quantity(&mut g, &t, 3);
    let before = fingerprint(&g);
    let mut cfg = config(2, 100, Bindings::WithRepetition);
    // a Result takes two derived_from edges; the step region allows one: every write is refused mid-step
    cfg.step.region.max_edges = 1;
    let out = run(
        &mut g,
        &t,
        &[x],
        &[],
        &c,
        &uniform(2),
        &BindTable::new(0.5).unwrap(),
        &*always(Verdict::Continue),
        &cfg,
        None,
    )
    .unwrap();
    assert_eq!(out.status, Status::Exhausted);
    assert!(out.chains.is_empty());
    assert_eq!(out.refused_by_kind, [2, 0, 0]);
    // the work was done (proposing, then both applications before their writes were refused) and is charged
    let w = exec_work(&c[0], 3) + exec_work(&c[1], 3);
    assert_eq!(out.work_by_kind, [2 * w, 0, 0]);
    assert_eq!(fingerprint(&g), before);
}

#[test]
fn malformed_arguments_are_refused() {
    let c = caps(&["arithmetic.multiply"]);
    let (mut g, t) = graph();
    let x = quantity(&mut g, &t, 3);
    let b = BindTable::new(0.5).unwrap();
    let go = |g: &mut Graph, inputs: &[NodeId], cfg: &CycleConfig, n: usize| {
        run(
            g,
            &t,
            inputs,
            &[],
            &c,
            &uniform(n),
            &b,
            &*always(Verdict::Continue),
            cfg,
            None,
        )
    };
    let ok = config(1, 1, Bindings::Distinct);
    let mut zero = ok;
    zero.beam = 0;
    assert_eq!(
        go(&mut g, &[x], &zero, 1).unwrap_err(),
        CycleError::Search(SearchError::BeamZero)
    );
    let mut nan = ok;
    nan.kind_log_prior[0] = f64::NAN;
    assert!(go(&mut g, &[x], &nan, 1).is_err());
    assert_eq!(
        go(&mut g, &[999], &ok, 1).unwrap_err(),
        CycleError::Config(ConfigError::NotANode(999))
    );
    assert_eq!(
        go(&mut g, &[x, x], &ok, 1).unwrap_err(),
        CycleError::Config(ConfigError::DuplicateInput)
    );
    // the invoke transform refuses a scorer that gives the wrong number of scores (its contract's message)
    assert!(matches!(
        go(&mut g, &[x], &ok, 2).unwrap_err(),
        CycleError::Proposal(ProposalError::Transform(TransformError::Scorer(
            ScorerError::Count {
                got: 2,
                want: 1,
                ..
            }
        )))
    ));
    let mut narrow = ok;
    narrow.step.invoke.max_operands = 0;
    // the invoke transform's own refusal (its contract's message, carried unchanged)
    assert!(matches!(
        go(&mut g, &[x], &narrow, 1).unwrap_err(),
        CycleError::Proposal(ProposalError::Transform(TransformError::Limit(
            LimitError::Operands { limit: 0, .. }
        )))
    ));
}
