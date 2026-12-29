//! The bounded cycle driver with effect and dense steps, alone and mixed with invocations (`qlm_block::cycle`).
//! Goal tests here are value-free (the kind of node a step wrote, the dense type it carries, the depth).

mod cycle_support;

use cycle_support::*;
use qlm_alu::AluOp;
use qlm_block::cycle::*;
use qlm_block::effects::{current_state, observe, EffectCapability, State};
use qlm_block::invoke::{BindTable, Bindings};
use qlm_block::maths::Matrix;
use qlm_block::state::NodeId;
use qlm_block::state::{Graph, Mode, ModelRef, NodeKind};
use qlm_program::effect::{Effect, Term, Update};
use qlm_program::graph::StepBound;
use qlm_program::modes::Mode as Execution;

const NEG: f64 = f64::NEG_INFINITY;
const STEPS: StepBound = StepBound {
    base: 16,
    per_unit: 0,
    max: 16,
};

fn app(op: AluOp, a: Term, b: Term) -> Term {
    Term::Apply(op, Box::new(a), Box::new(b))
}

/// Role 0 gives n to role 1.
fn give() -> EffectCapability {
    let set = |t: Term| Update::Set(t.compile(2, STEPS).unwrap());
    let e = Effect {
        arity: 2,
        updates: vec![
            set(app(AluOp::Sub, Term::Role(0), Term::Number)),
            set(app(AluOp::Add, Term::Role(1), Term::Number)),
        ],
        query: None,
    };
    EffectCapability::new(e, Execution::Acquired).unwrap()
}

/// How many roles 0 and 1 have together.
fn total() -> EffectCapability {
    let e = Effect {
        arity: 2,
        updates: vec![Update::Keep, Update::Keep],
        query: Some(
            app(AluOp::Add, Term::Role(0), Term::Role(1))
                .compile(2, STEPS)
                .unwrap(),
        ),
    };
    EffectCapability::new(e, Execution::Acquired).unwrap()
}

/// How many role 0 has.
fn have() -> EffectCapability {
    let e = Effect {
        arity: 1,
        updates: vec![Update::Keep],
        query: Some(Term::Role(0).compile(1, STEPS).unwrap()),
    };
    EffectCapability::new(e, Execution::Acquired).unwrap()
}

fn entity(g: &mut Graph, t: &CycleTypes, v: i64) -> NodeId {
    let e = g.add_node(NodeKind::Entity, observed()).unwrap();
    observe(g, &t.effect, e, State::Value(v), observed(), 16).unwrap();
    e
}

type Test = dyn Fn(&Graph, &CycleTypes, &[NodeId], &Partial) -> Verdict;

/// Value-free: accept a step that wrote a Result node at `depth` steps; continue before.
fn result_at(depth: usize) -> Box<Test> {
    Box::new(move |g, _, r, at| {
        if at.depth() == depth && g.kind(r[0]) == Some(NodeKind::Result) {
            Verdict::Accept
        } else if at.depth() < depth {
            Verdict::Continue
        } else {
            Verdict::Reject
        }
    })
}

#[test]
fn an_effect_then_a_query_reads_the_new_version() {
    let alu = alu();
    let (mut g, t) = graph();
    let (a, b) = (entity(&mut g, &t, 10), entity(&mut g, &t, 2));
    let n = quantity(&mut g, &t, 3);
    let fx = [give(), have()];
    let score = by_depth(vec![vec![0.0, NEG], vec![NEG, 0.0]]);
    let tr = EffectTransform {
        effects: &fx,
        score: &score,
        alu: &alu,
    };
    let test = result_at(2);
    let cfg = config(2, 8, Bindings::Distinct);
    let out = run_cycle(&mut g, &t, None, &[a, b, n], &[], &[&tr], &test, &cfg, None).unwrap();
    assert_eq!(out.status, Status::Reached);
    let events = g.nodes_of(qlm_block::state::NodeKind::Event);
    assert!(!events.is_empty());
    for event in events {
        assert_eq!(derived_from(&g, &t, event), [n]);
    }
    // b (2) cannot give 3: only a gives to b, then each entity's new count is read
    let mut got: Vec<(Vec<TemplateStep>, Option<i64>)> = (out.chains.iter())
        .filter(|c| c.verdict == Verdict::Accept)
        .map(|c| (c.template.steps.clone(), value(&g, &t, last(c))))
        .collect();
    got.sort_by_key(|x| std::cmp::Reverse(x.1));
    let s0 = TemplateStep {
        kind: Kind::Effect,
        op: fx[0].id,
        operands: vec![
            Ref::State {
                entity: 0,
                version: Version::Initial,
            },
            Ref::State {
                entity: 1,
                version: Version::Initial,
            },
            Ref::Input(2),
        ],
    };
    let query = |entity: usize, result: usize| TemplateStep {
        kind: Kind::Effect,
        op: fx[1].id,
        operands: vec![Ref::State {
            entity,
            version: Version::Step {
                step: 0,
                output: result,
            },
        }],
    };
    assert_eq!(
        got,
        [
            (vec![s0.clone(), query(0, 0)], Some(7)),
            (vec![s0, query(1, 1)], Some(5))
        ]
    );
    // the query's Result is derived from the version it read; the graph's state chains are linear
    let c = &out.chains[0];
    assert_eq!(derived_from(&g, &t, last(c)), [c.results[0][0]]);
    assert_eq!(current_state(&g, &t.effect, a).unwrap(), State::Value(7));
    assert_eq!(current_state(&g, &t.effect, b).unwrap(), State::Value(5));
    assert!(out.work_by_kind[1] > 0 && out.expansions_by_kind == [0, 3, 0]);
}

#[test]
fn a_refused_effect_leaves_the_graph_unchanged() {
    let alu = alu();
    let (mut g, t) = graph();
    let (a, b) = (entity(&mut g, &t, 10), entity(&mut g, &t, 2));
    let n = quantity(&mut g, &t, 3);
    let fx = [give()];
    let score = uniform(1);
    let tr = EffectTransform {
        effects: &fx,
        score: &score,
        alu: &alu,
    };
    let before = fingerprint(&g);
    let mut cfg = config(2, 8, Bindings::Distinct);
    cfg.step.effect.max_versions = 1; // each entity already has one version: the event is refused when applied
    let test = result_at(1);
    let out = run_cycle(&mut g, &t, None, &[a, b, n], &[], &[&tr], &test, &cfg, None).unwrap();
    assert_eq!(out.status, Status::Exhausted);
    assert_eq!((out.refused_by_kind, out.chains.len()), ([0, 1, 0], 0));
    assert_eq!(fingerprint(&g), before);
    // the version bound removed it before it was evaluated: a cut, not a complete search (guardian, 14937c04)
    assert_eq!(
        out.completeness,
        Completeness::Cut(vec![CutBy::Budget { refused: 1 }])
    );
}

/// Guardian, 14937c04: `top_effects` pruned by score inside the transform and nothing reported it. The eligible
/// effects past it are counted as a cut (`CutBy::TopK`); a top-k covering every effect is not one.
#[test]
fn the_effect_transform_s_top_k_is_a_counted_cut() {
    let alu = alu();
    let top = |top_effects: usize| {
        let (mut g, t) = graph();
        let (a, b) = (entity(&mut g, &t, 10), entity(&mut g, &t, 2));
        let n = quantity(&mut g, &t, 3);
        let fx = [give(), have()];
        let score = uniform(2);
        let tr = EffectTransform {
            effects: &fx,
            score: &score,
            alu: &alu,
        };
        let mut cfg = config(1, 8, Bindings::Distinct);
        cfg.step.effect.top_effects = top_effects;
        let out = run_cycle(
            &mut g,
            &t,
            None,
            &[a, b, n],
            &[],
            &[&tr],
            &result_at(1),
            &cfg,
            None,
        )
        .unwrap();
        match out.completeness {
            Completeness::Cut(cuts) => cuts.into_iter().find(|c| matches!(c, CutBy::TopK { .. })),
            Completeness::Complete => None,
        }
    };
    assert_eq!(top(1), Some(CutBy::TopK { unexamined: 1 }));
    assert_eq!(top(2), None);
}

fn maps() -> [DenseMap; 2] {
    let up = Matrix::from_rows(&[vec![1.0, 0.0, 2.0], vec![0.0, 1.0, -1.0]]).unwrap();
    let down = Matrix::from_rows(&[vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]]).unwrap();
    [
        DenseMap::new("up", "emb", "role", up),
        DenseMap::new("down", "role", "emb", down),
    ]
}

#[test]
fn a_dense_map_writes_a_new_node_a_later_step_addresses() {
    let (mut g, t) = graph();
    let emb = g.declare_dense("emb", 2).unwrap();
    let role = g.declare_dense("role", 3).unwrap();
    let x = g.add_node(NodeKind::Entity, observed()).unwrap();
    g.set_dense(x, emb, &[1.0, 2.0]).unwrap();
    let m = maps();
    let score = uniform(2);
    let tr = DenseTransform {
        maps: &m,
        score: &score,
    };
    let test: Box<Test> = Box::new(|g, _, r, at| {
        let emb = g.types.get("emb").unwrap();
        match (at.depth(), g.dense(r[0], emb)) {
            (2, Some(_)) => Verdict::Accept,
            (1, _) => Verdict::Continue,
            _ => Verdict::Reject,
        }
    });
    let cfg = config(2, 8, Bindings::Distinct);
    let out = run_cycle(&mut g, &t, None, &[x], &[], &[&tr], &test, &cfg, None).unwrap();
    assert_eq!(out.status, Status::Reached);
    let c = &out.chains[0];
    assert_eq!(c.verdict, Verdict::Accept);
    let r: Vec<NodeId> = c.results.iter().map(|s| s[0]).collect();
    assert_eq!(
        c.template.steps,
        [
            TemplateStep {
                kind: Kind::Dense,
                op: m[0].id,
                operands: vec![Ref::Input(0)]
            },
            TemplateStep {
                kind: Kind::Dense,
                op: m[1].id,
                operands: vec![Ref::Step { step: 0, output: 0 }]
            }
        ]
    );
    // x · up = [1, 2, 0]; then · down = [1, 2]; new nodes, the input untouched
    assert_eq!(g.dense(r[0], role).unwrap(), &[1.0, 2.0, 0.0]);
    assert_eq!(g.dense(r[1], emb).unwrap(), &[1.0, 2.0]);
    assert_eq!(g.dense(x, emb).unwrap(), &[1.0, 2.0]);
    assert!(g.dense(x, role).is_none());
    assert_eq!(derived_from(&g, &t, r[1]), [r[0]]);
    assert_eq!(derived_from(&g, &t, r[0]), [x]);
    let p = g.provenance(r[0]).unwrap();
    assert_eq!(
        (p.mode, p.by, g.kind(r[0])),
        (
            Mode::Statistical,
            Some(ModelRef(m[0].id.bytes())),
            Some(NodeKind::Result)
        )
    );
    assert_eq!(out.work_by_kind, [0, 0, 12]);
}

#[test]
fn a_dense_map_is_identified_by_its_content() {
    let [up, _] = maps();
    let renamed = DenseMap::new("other", "emb", "role", up.matrix.clone());
    assert_eq!(renamed.id, up.id);
    let mut data = up.matrix.data().to_vec();
    data[0] += 1e-9;
    let moved = DenseMap::new("up", "emb", "role", Matrix::new(2, 3, data).unwrap());
    assert_ne!(moved.id, up.id);
    assert_ne!(
        DenseMap::new("up", "emb", "role2", up.matrix.clone()).id,
        up.id
    );
    let mut forged = up.clone();
    forged.id = moved.id;
    assert!(forged.check().is_err() && up.check().is_ok());
}

#[test]
fn a_mixed_derivation_of_effects_and_an_invocation() {
    let alu = alu();
    let (mut g, t) = graph();
    let (a, b) = (entity(&mut g, &t, 10), entity(&mut g, &t, 2));
    let n = quantity(&mut g, &t, 3);
    let two = constant(&mut g, &t, 2);
    let fx = [give(), have(), total()];
    let caps = caps(&["arithmetic.multiply"]);
    let fscore = by_depth(vec![
        vec![0.0, NEG, NEG],
        vec![NEG, 0.0, NEG],
        vec![NEG, NEG, 0.0],
    ]);
    let iscore = by_depth(vec![vec![NEG], vec![NEG], vec![0.0]]);
    let bind = BindTable::new(0.5).unwrap();
    let ef = EffectTransform {
        effects: &fx,
        score: &fscore,
        alu: &alu,
    };
    let inv = InvokeTransform {
        caps: &caps,
        binding: qlm_block::cycle::Binding::Counted {
            address: &iscore,
            bind: &bind,
            extra: None,
        },
        alu: &alu,
    };
    let test = result_at(3);
    let mut cfg = config(3, 1000, Bindings::Distinct);
    cfg.kind_log_prior = [0.75f64.ln(), 0.25f64.ln(), 0.0];
    let out = run_cycle(
        &mut g,
        &t,
        None,
        &[a, b, n],
        &[two],
        &[&ef, &inv],
        &test,
        &cfg,
        None,
    )
    .unwrap();
    assert_eq!(out.status, Status::Reached);
    // give(a, b, 3); have(a) = 7; multiply(7, 2) = 14
    let mixed = (out.chains.iter())
        .find(|c| {
            let k: Vec<Kind> = c.template.steps.iter().map(|s| s.kind).collect();
            k == [Kind::Effect, Kind::Effect, Kind::Invoke]
                && c.template.steps[1].operands
                    == [Ref::State {
                        entity: 0,
                        version: Version::Step { step: 0, output: 0 },
                    }]
                && c.template.steps[2].operands.contains(&Ref::Constant(0))
                && (c.template.steps[2].operands).contains(&Ref::Step { step: 1, output: 0 })
                && c.verdict == Verdict::Accept
        })
        .expect("the mixed derivation");
    let r = last(mixed);
    assert_eq!(value(&g, &t, r), Some(14));
    assert!(derived_from(&g, &t, r).contains(&mixed.results[1][0]));
    // at the last step both kinds propose from the same derivation: one normaliser over the union, after the priors.
    // The last depth's Continues (here the effect siblings) are rejection records with verdict Continue.
    let prefix = &mixed.template.steps[..2];
    let siblings: Vec<(Kind, f64, f64)> = (out.chains.iter())
        .filter(|c| c.template.steps.len() == 3 && c.template.steps[..2] == *prefix)
        .map(|c| {
            (
                c.template.steps[2].kind,
                c.step_log_scores[2].0,
                c.step_log_scores[2].1,
            )
        })
        .chain(
            (out.rejected.iter())
                .filter(|r| r.template.steps.len() == 3 && r.template.steps[..2] == *prefix)
                .map(|r| (r.kind, r.step_log_score.0, r.step_log_score.1)),
        )
        .collect();
    let z = |&(kind, raw, combined): &(Kind, f64, f64)| {
        raw + cfg.kind_log_prior[kind.index()] - combined
    };
    let kinds: Vec<Kind> = siblings.iter().map(|c| c.0).collect();
    assert!(kinds.contains(&Kind::Effect) && kinds.contains(&Kind::Invoke));
    for c in &siblings {
        assert!((z(c) - z(&siblings[0])).abs() < 1e-12);
    }
    let total: f64 = siblings.iter().map(|c| c.2.exp()).sum();
    assert!(total <= 1.0 + 1e-12);
    assert!(out.expansions_by_kind[0] > 0 && out.expansions_by_kind[1] > 0);
}

#[test]
fn a_kinds_spent_account_stops_the_cycle() {
    let alu = alu();
    let (mut g, t) = graph();
    let (a, b) = (entity(&mut g, &t, 10), entity(&mut g, &t, 2));
    let n = quantity(&mut g, &t, 3);
    let fx = [give(), have()];
    let score = by_depth(vec![vec![0.0, NEG], vec![NEG, 0.0]]);
    let tr = EffectTransform {
        effects: &fx,
        score: &score,
        alu: &alu,
    };
    let mut cfg = config(2, 8, Bindings::Distinct);
    cfg.max_expansions = [100, 1, 100];
    let test = result_at(2);
    let out = run_cycle(&mut g, &t, None, &[a, b, n], &[], &[&tr], &test, &cfg, None).unwrap();
    assert_eq!(out.status, Status::Spent);
    assert_eq!((out.expansions_by_kind, out.chains.len()), ([0, 1, 0], 1));
}

#[test]
fn one_transform_per_kind() {
    let alu = alu();
    let (mut g, t) = graph();
    let x = quantity(&mut g, &t, 3);
    let caps = caps(&["arithmetic.multiply"]);
    let s = uniform(1);
    let bind = BindTable::new(0.5).unwrap();
    let inv = InvokeTransform {
        caps: &caps,
        binding: qlm_block::cycle::Binding::Counted {
            address: &s,
            bind: &bind,
            extra: None,
        },
        alu: &alu,
    };
    let test = result_at(1);
    let cfg = config(1, 1, Bindings::Distinct);
    let e = run_cycle(
        &mut g,
        &t,
        None,
        &[x],
        &[],
        &[&inv, &inv],
        &test,
        &cfg,
        None,
    )
    .unwrap_err();
    assert_eq!(e, CycleError::Config(ConfigError::DuplicateKind));
}

#[test]
fn a_later_step_reads_one_output_of_a_multi_output_effect() {
    let alu = alu();
    let (mut g, t) = graph();
    let (a, b) = (entity(&mut g, &t, 10), entity(&mut g, &t, 2));
    let n = quantity(&mut g, &t, 3);
    let two = constant(&mut g, &t, 2);
    let fx = [give()];
    let caps = caps(&["arithmetic.multiply"]);
    let fscore = by_depth(vec![vec![0.0], vec![NEG]]);
    let iscore = by_depth(vec![vec![NEG], vec![0.0]]);
    let bind = BindTable::new(0.5).unwrap();
    let ef = EffectTransform {
        effects: &fx,
        score: &fscore,
        alu: &alu,
    };
    let inv = InvokeTransform {
        caps: &caps,
        binding: qlm_block::cycle::Binding::Counted {
            address: &iscore,
            bind: &bind,
            extra: None,
        },
        alu: &alu,
    };
    let test = TypeGoal {
        kind: NodeKind::Result,
        carries: None,
    };
    let cfg = config(2, 100, Bindings::Distinct);
    let out = run_cycle(
        &mut g,
        &t,
        None,
        &[a, b, n],
        &[two],
        &[&ef, &inv],
        &test,
        &cfg,
        None,
    )
    .unwrap();
    assert_eq!(out.status, Status::Reached);
    // give writes two outputs in role order: a's new state (output 0, 7) and b's (output 1, 5)
    let out1 = Ref::Step { step: 0, output: 1 };
    let c = (out.chains.iter())
        .find(|c| {
            c.template.steps.len() == 2 && c.template.steps[1].operands == [out1, Ref::Constant(0)]
        })
        .expect("multiply(b's new count, 2)");
    let outputs = &c.results[0];
    assert_eq!(outputs.len(), 2);
    assert_eq!(
        (value(&g, &t, outputs[0]), value(&g, &t, outputs[1])),
        (Some(7), Some(5))
    );
    assert_eq!(value(&g, &t, last(c)), Some(10));
    assert_eq!(derived_from(&g, &t, last(c)), [outputs[1], two]);
}

#[test]
fn an_integer_on_an_entity_cannot_consume_an_effect_expansion() {
    let alu = alu();
    let (mut g, t) = graph();
    let (a, b) = (entity(&mut g, &t, 10), entity(&mut g, &t, 2));
    g.set_attr(a, t.quantity.value, qlm_alu::Value::int(3))
        .unwrap();
    let fx = [give()];
    let score = uniform(1);
    let tr = EffectTransform {
        effects: &fx,
        score: &score,
        alu: &alu,
    };
    let test = result_at(1);
    let cfg = config(1, 8, Bindings::Distinct);
    let out = run_cycle(&mut g, &t, None, &[a, b], &[], &[&tr], &test, &cfg, None).unwrap();
    assert_eq!(out.expansions_by_kind, [0, 0, 0]);
}
