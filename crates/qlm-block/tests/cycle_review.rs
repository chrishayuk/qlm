//! Regression tests for the cycle review of 2026-12-08: what the work bound charges, rejected and unextendable
//! steps never becoming current state, the scoped route that keeps one derivation, state versions not being
//! problem operands, the evidence bound, a full graph never dropping an accept silently, and malformed scored goals.

mod cycle_support;

use cycle_support::*;
use qlm_alu::AluOp;
use qlm_block::cycle::*;
use qlm_block::effects::{current_node, current_state, observe, versions, EffectCapability, State};
use qlm_block::invoke::{operands, state_features, BindTable, Bindings};
use qlm_program::effect::{Effect, Term, Update};
use qlm_program::graph::StepBound;
use qlm_program::modes::Mode as Execution;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind, StateBudgets};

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

fn entity(g: &mut Graph, t: &CycleTypes, v: i64) -> NodeId {
    let e = g.add_node(NodeKind::Entity, observed()).unwrap();
    observe(g, &t.effect, e, State::Value(v), observed(), 16).unwrap();
    e
}

fn always(v: Verdict) -> impl Fn(&Graph, &CycleTypes, &[NodeId], &Partial) -> Verdict {
    move |_: &Graph, _: &CycleTypes, _: &[NodeId], _: &Partial| v
}

fn invoke_run(
    g: &mut Graph,
    t: &CycleTypes,
    inputs: &[NodeId],
    cfg: &CycleConfig,
    test: &dyn GoalTest,
) -> CycleOutcome {
    let c = caps(&["arithmetic.multiply", "arithmetic.add"]);
    let (alu, b, address) = (alu(), BindTable::new(0.5).unwrap(), uniform(2));
    let inv = InvokeTransform {
        caps: &c,
        binding: qlm_block::cycle::Binding::Counted {
            address: &address,
            bind: &b,
            extra: None,
        },
        alu: &alu,
    };
    run_cycle(g, t, None, inputs, &[], &[&inv], test, cfg, None).unwrap()
}

// 1. max_work charges proposing and applying, and caps each execution at what is left.

#[test]
fn proposing_is_charged_and_stops_the_cycle_when_spent() {
    let (mut g, t) = graph();
    let inputs: Vec<NodeId> = (1..=6).map(|v| quantity(&mut g, &t, v)).collect();
    let mut cfg = config(2, 100, Bindings::WithRepetition);
    cfg.max_work = [1, 1 << 40, 1 << 40];
    let results = g.nodes_of(NodeKind::Result).len();
    let out = invoke_run(&mut g, &t, &inputs, &cfg, &always(Verdict::Continue));
    // before: Exhausted with work [1, 0, 0] reported, while proposing executed ~72,000 steps uncharged
    assert_eq!(out.status, Status::Spent);
    assert_eq!(out.work_by_kind, [1, 0, 0]);
    assert_eq!(out.expansions_by_kind, [0, 0, 0]);
    assert_eq!(g.nodes_of(NodeKind::Result).len(), results);
}

#[test]
fn a_long_execution_is_capped_at_the_work_left() {
    let (mut g, t) = graph();
    let (x, y) = (quantity(&mut g, &t, 5000), quantity(&mut g, &t, 5001));
    let mut cfg = config(1, 100, Bindings::Distinct);
    cfg.max_work = [10, 1 << 40, 1 << 40];
    let out = invoke_run(&mut g, &t, &[x, y], &cfg, &always(Verdict::Accept));
    // before: Spent with work [0, 0, 0], after ~30,000 steps ran; now the work done is the bound exactly
    assert_eq!(out.status, Status::Spent);
    assert_eq!(out.work_by_kind, [10, 0, 0]);
    assert!(out.chains.is_empty());
}

#[test]
fn the_work_charged_never_passes_the_bound() {
    for bound in [0u64, 1, 5, 17, 40, 100, 1000] {
        let (mut g, t) = graph();
        let (x, y) = (quantity(&mut g, &t, 3), quantity(&mut g, &t, 4));
        let mut cfg = config(3, 4, Bindings::WithRepetition);
        cfg.max_work = [bound, 0, 0];
        let out = invoke_run(&mut g, &t, &[x, y], &cfg, &always(Verdict::Continue));
        assert!(
            out.work_by_kind[0] <= bound,
            "{bound}: {:?}",
            out.work_by_kind
        );
    }
}

#[test]
fn effect_proposing_and_refusals_are_charged() {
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
    let go = |g: &mut Graph, max: u64| {
        let mut cfg = config(1, 4, Bindings::Distinct);
        cfg.max_work = [0, max, 0];
        run_cycle(
            g,
            &t,
            None,
            &[a, b, n],
            &[],
            &[&tr],
            &always(Verdict::Accept),
            &cfg,
            None,
        )
        .unwrap()
    };
    let free = go(&mut g.clone(), u64::MAX);
    assert_eq!(free.status, Status::Reached);
    // proposing tests definedness by executing the effect, so the work is more than the applications alone
    let applied: u64 = free.chains.len() as u64;
    assert!(free.work_by_kind[1] > applied);
    let spent = go(&mut g, 1);
    assert_eq!(spent.status, Status::Spent);
    assert_eq!(spent.work_by_kind, [0, 1, 0]);
    assert!(spent.chains.is_empty());
    assert_eq!(current_state(&g, &t.effect, a).unwrap(), State::Value(10));
}

// 2. A rejected effect step (and one that can never be extended) is not the entity's current state.

#[test]
fn a_rejected_effect_step_is_not_current_state() {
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
    for verdict in [Verdict::Reject, Verdict::Continue] {
        let cfg = config(1, 1, Bindings::Distinct);
        let test = always(verdict);
        let out = run_cycle(&mut g, &t, None, &[a, b, n], &[], &[&tr], &test, &cfg, None).unwrap();
        let r = &out.rejected[0];
        assert_eq!(r.verdict, verdict);
        // stored as evidence, marked rejected; before: current a = 7
        let stored = r.results.clone().unwrap();
        assert!(stored.iter().all(|&s| is_rejected(&g, s)));
        assert_eq!(current_state(&g, &t.effect, a).unwrap(), State::Value(10));
        assert_eq!(current_state(&g, &t.effect, b).unwrap(), State::Value(2));
        assert_eq!(versions(&g, &t.effect, a).unwrap().len(), 1);
        // one currency definition: the state effects read as current is current for eligibility too, so a Result
        // derived from it stays eligible after the rejected step (a rejected successor supersedes nothing)
        // and the rejected state nodes themselves are evidence, never current
        let rejected_states: Vec<NodeId> = (0..g.len())
            .filter(|&s| is_rejected(&g, s) && qlm_block::effects::is_state_node(&g, s))
            .collect();
        assert!(
            !rejected_states.is_empty(),
            "{verdict:?}: the rejected step kept state nodes"
        );
        for s in rejected_states {
            assert!(
                !qlm_block::slots::is_current(&g, s),
                "{verdict:?}: rejected state {s} is not current"
            );
        }
        let held = current_node(&g, &t.effect, a).unwrap().unwrap();
        assert!(
            qlm_block::slots::is_current(&g, held),
            "{verdict:?}: the read state is current"
        );
        let read = g
            .add_node(
                NodeKind::Result,
                qlm_wgraph::Provenance {
                    mode: qlm_wgraph::Mode::Observed,
                    by: None,
                    op: "test.read".into(),
                },
            )
            .unwrap();
        let from = g.types.id(qlm_block::quantity::graph::names::DERIVED_FROM);
        g.add_edge(read, from, held, 1.0).unwrap();
        assert_eq!(
            selection::is_eligible(&g, read),
            Ok(true),
            "{verdict:?}: a Result read from it is eligible"
        );
    }
}

// 3. The scoped route keeps one derivation.

#[test]
fn the_scoped_route_keeps_only_the_chosen_derivation() {
    let alu = alu();
    let (mut g, t) = graph();
    let (a, b) = (entity(&mut g, &t, 10), entity(&mut g, &t, 20));
    let (n1, n2) = (quantity(&mut g, &t, 3), quantity(&mut g, &t, 4));
    let fx = [give()];
    let score = uniform(1);
    let tr = EffectTransform {
        effects: &fx,
        score: &score,
        alu: &alu,
    };
    let accept = always(Verdict::Accept);
    let cfg = config(1, 2, Bindings::Distinct);
    // unscoped: two sibling versions, the entity's current state refused as branched (unchanged behaviour)
    let mut un = g.clone();
    let out = run_cycle(
        &mut un,
        &t,
        None,
        &[a, b, n1, n2],
        &[],
        &[&tr],
        &accept,
        &cfg,
        None,
    )
    .unwrap();
    assert_eq!(out.chains.len(), 2);
    assert!(current_state(&un, &t.effect, a).is_err());
    // scoped: only the best accepted chain is committed, Event included
    let scope = Scope {
        region: StateBudgets {
            max_nodes: 1000,
            max_edges: 64,
            max_dense_values: 0,
        },
        keep: 1,
    };
    let before = g.len();
    let out = run_cycle_scoped(
        &mut g,
        &t,
        None,
        &[a, b, n1, n2],
        &[],
        &[&tr],
        &accept,
        &cfg,
        None,
        scope,
    )
    .unwrap();
    assert_eq!(out.status, Status::Reached);
    assert_eq!(out.chains.len(), 1);
    // the second accepted chain was released, not refuted: the search is reported cut by the scope's keep
    let Completeness::Cut(cuts) = &out.completeness else {
        panic!("a released accepted chain is a cut: {:?}", out.completeness)
    };
    assert!(cuts.contains(&CutBy::Keep { released: 1 }), "{cuts:?}");
    let ch = &out.chains[0];
    let event = ch.events[0].expect("an effect update reports its Event");
    assert_eq!(g.kind(event), Some(NodeKind::Event));
    // the Event and its two state versions, nothing else
    assert_eq!(g.len() - before, 3);
    let state = current_state(&g, &t.effect, a).unwrap();
    assert!(
        matches!(state, State::Value(7) | State::Value(6)),
        "{state:?}"
    );
    assert_eq!(
        qlm_block::effects::current_node(&g, &t.effect, a).unwrap(),
        Some(ch.results[0][0])
    );
    // the entity stays usable: a later cycle over it runs
    let again = run_cycle(
        &mut g,
        &t,
        None,
        &[a, b, n1],
        &[],
        &[&tr],
        &accept,
        &cfg,
        None,
    );
    assert!(again.is_ok());
}

#[test]
fn a_scoped_cycle_without_an_accept_leaves_the_graph_as_it_was() {
    let alu = alu();
    let (mut g, t) = graph();
    let (a, b) = (entity(&mut g, &t, 10), entity(&mut g, &t, 20));
    let n = quantity(&mut g, &t, 3);
    let fx = [give()];
    let score = uniform(1);
    let tr = EffectTransform {
        effects: &fx,
        score: &score,
        alu: &alu,
    };
    let before = fingerprint(&g);
    let cfg = config(2, 1, Bindings::Distinct);
    let scope = Scope {
        region: StateBudgets {
            max_nodes: 1000,
            max_edges: 64,
            max_dense_values: 0,
        },
        keep: 1,
    };
    let out = run_cycle_scoped(
        &mut g,
        &t,
        None,
        &[a, b, n],
        &[],
        &[&tr],
        &always(Verdict::Continue),
        &cfg,
        None,
        scope,
    )
    .unwrap();
    assert_eq!(out.status, Status::Exhausted);
    assert!(out.chains.is_empty());
    assert!(out.rejected.iter().all(|r| r.results.is_none()));
    // the continued derivation's versions are not global current state
    assert_eq!(current_state(&g, &t.effect, a).unwrap(), State::Value(10));
    assert_eq!(fingerprint(&g), before);
}

// 4. Entity state versions are not problem operands.

#[test]
fn state_versions_are_not_operands_or_quantities() {
    let (mut g, t) = graph();
    let e = entity(&mut g, &t, 10);
    observe(&mut g, &t.effect, e, State::Value(7), observed(), 16).unwrap();
    let q = quantity(&mut g, &t, 3);
    let ops = operands(&g, &t.quantity, &|_| vec![]).unwrap();
    assert_eq!(ops.iter().map(|o| o.node).collect::<Vec<_>>(), vec![q]);
    assert!(state_features(&g, &t.quantity)
        .unwrap()
        .contains(&"state:quantities=1".to_string()));
}

// 5. The evidence bound counts every kept node.

#[test]
fn the_evidence_bound_counts_every_kept_node() {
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
    let test = always(Verdict::Reject);
    for (max, stored) in [(2, 0), (3, 3)] {
        let mut h = g.clone();
        let mut cfg = config(1, 1, Bindings::Distinct);
        cfg.max_rejected_nodes = max;
        let before = h.len();
        let out = run_cycle(&mut h, &t, None, &[a, b, n], &[], &[&tr], &test, &cfg, None).unwrap();
        // an update's Event and its two state versions: three nodes
        assert_eq!(h.len() - before, stored, "max {max}");
        assert_eq!(out.rejected[0].results.is_some(), stored > 0);
    }
}

// 8. A full graph never drops an accept silently.

#[test]
fn a_full_graph_stops_the_cycle_explicitly() {
    let (mut g, t) = graph();
    let x = quantity(&mut g, &t, 3);
    g.set_state_budgets(StateBudgets {
        max_nodes: g.len(),
        max_edges: 64,
        max_dense_values: 1 << 16,
    });
    let before = fingerprint(&g);
    let cfg = config(1, 4, Bindings::WithRepetition);
    let out = invoke_run(&mut g, &t, &[x], &cfg, &always(Verdict::Accept));
    // before: Exhausted, no chain, the accept dropped without a trace
    assert_eq!(out.status, Status::Full);
    assert!(out.chains.is_empty());
    assert_eq!(fingerprint(&g), before);
}

// 7. A malformed scored goal is an error.

#[test]
fn a_malformed_scored_goal_is_refused() {
    let features = |_: &Graph, _: Option<NodeId>, _: &[NodeId], _: &Partial| vec![1.0, 2.0];
    for bad in [0.0, -0.5, 1.5, f64::NAN] {
        assert!(ScoredGoal::new(&features, vec![1.0, 1.0], 0.0, bad).is_err());
    }
    assert!(ScoredGoal::new(&features, vec![f64::NAN, 1.0], 0.0, 0.5).is_err());
    assert!(ScoredGoal::new(&features, vec![1.0, 1.0], 0.0, 0.5).is_ok());
    // a feature vector of the wrong length stops the cycle with an error (before: taken as Continue)
    let wrong = ScoredGoal::new(&features, vec![1.0], 0.0, 0.5).unwrap();
    let (mut g, t) = graph();
    let x = quantity(&mut g, &t, 3);
    let c = caps(&["arithmetic.add"]);
    let (alu, b, address) = (alu(), BindTable::new(0.5).unwrap(), uniform(1));
    let inv = InvokeTransform {
        caps: &c,
        binding: qlm_block::cycle::Binding::Counted {
            address: &address,
            bind: &b,
            extra: None,
        },
        alu: &alu,
    };
    let cfg = config(1, 1, Bindings::WithRepetition);
    let e = run_cycle(&mut g, &t, None, &[x], &[], &[&inv], &wrong, &cfg, None).unwrap_err();
    assert!(
        matches!(
            &e,
            CycleError::Goal(GoalError::Test(GoalTestError::StopFeatures { .. }))
        ),
        "{e}"
    );
    // a threshold made malformed after construction is refused at test time
    let mut late = ScoredGoal::new(&features, vec![1.0, 1.0], 0.0, 0.5).unwrap();
    late.accept_at = 0.0;
    let e = run_cycle(&mut g, &t, None, &[x], &[], &[&inv], &late, &cfg, None).unwrap_err();
    assert!(
        matches!(
            &e,
            CycleError::Goal(GoalError::Test(GoalTestError::AcceptAt(_)))
        ),
        "{e}"
    );
}

/// ARCH-01. Supplied role edges and effect. The fixture binds the cycle inputs from
/// the edges. It makes no claim about learned construction or ordering of roles.
#[test]
fn changing_only_the_source_moves_the_debit_and_restores_exactly() {
    let (mut g, t) = graph();
    for token in [1, 2, 3] {
        g.add(token);
    }
    let tokens = g.token_nodes().to_vec();
    let people = [3, 3, 0].map(|v| entity(&mut g, &t, v));
    let original = people.map(|e| current_node(&g, &t.effect, e).unwrap().unwrap());
    let amount = quantity(&mut g, &t, 1);
    let from = g.types.id("fixture/source");
    let to = g.types.id("fixture/destination");
    let request = g.add_node(NodeKind::Goal, observed()).unwrap();
    g.add_edge(request, to, people[2], 1.).unwrap();
    g.add_edge(request, from, people[0], 1.).unwrap();
    let before = fingerprint(&g);
    let fx = [give()];
    let tr = EffectTransform {
        effects: &fx,
        score: &uniform(1),
        alu: &alu(),
    };
    let execute = |base: &Graph, source: usize| {
        let mut graph = base.clone();
        let roles = [from, to].map(|rel| graph.edges(request, rel)[0].dst);
        let out = run_cycle_scoped(
            &mut graph,
            &t,
            None,
            &[roles[0], roles[1], amount],
            &[],
            &[&tr],
            &always(Verdict::Accept),
            &config(1, 2, Bindings::Distinct),
            None,
            Scope {
                region: StateBudgets {
                    max_nodes: 16,
                    max_edges: 64,
                    max_dense_values: 0,
                },
                keep: 1,
            },
        )
        .unwrap();
        let event = out.chains[0].events[0].unwrap();
        let mut total = 0;
        for (i, e) in people.into_iter().enumerate() {
            let State::Value(v) = current_state(&graph, &t.effect, e).unwrap() else {
                panic!()
            };
            total += v;
            let n = current_node(&graph, &t.effect, e).unwrap().unwrap();
            if i == source || i == 2 {
                assert_eq!(v, if i == source { 2 } else { 1 });
                assert_eq!(
                    graph.edges(event, t.effect.roles[usize::from(i == 2)])[0].dst,
                    e
                );
                assert_eq!(graph.edges(n, t.effect.version_of)[0].dst, original[i]);
            } else {
                assert_eq!((v, n), (3, original[i]));
            }
        }
        assert_eq!(total, 6);
        assert_eq!(graph.token_nodes(), tokens);
        fingerprint(&graph)
    };
    let first = execute(&g, 0);
    g.set_edge(request, from, people[1], 1.).unwrap();
    assert_ne!(first, execute(&g, 1));
    g.set_edge(request, from, people[0], 1.).unwrap();
    assert_eq!(before, fingerprint(&g));
    assert_eq!(first, execute(&g, 0));
}

/// E7 on invariant 8's run (kept apart: the invariant test above is QLM-ARCH's): a refused commit is a cut.
#[test]
fn a_full_graph_reports_its_search_cut() {
    let (mut g, t) = graph();
    let x = quantity(&mut g, &t, 3);
    g.set_state_budgets(StateBudgets {
        max_nodes: g.len(),
        max_edges: 64,
        max_dense_values: 1 << 16,
    });
    let cfg = config(1, 4, Bindings::WithRepetition);
    let out = invoke_run(&mut g, &t, &[x], &cfg, &always(Verdict::Accept));
    assert_eq!(out.status, Status::Full);
    let Completeness::Cut(cuts) = &out.completeness else {
        panic!("a refused commit is a cut: {:?}", out.completeness)
    };
    assert_eq!(cuts.last(), Some(&CutBy::Full), "{cuts:?}");
}

#[test]
fn late_engine_name_refusal_restores_the_callers_namespace() {
    use qlm_wgraph::{Predict, StateError, WriteWork};
    let mut graph = Graph::try_new(&[], vec![], vec![], 0, false, Predict::Final).unwrap();
    while graph.types.len() < u16::MAX as usize {
        graph
            .types
            .try_id(&format!("private-{}", graph.types.len()))
            .unwrap();
    }
    let mut work = WriteWork::default();
    let result = graph.try_typed(64, &mut work, |mut w| CycleTypes::declare_in(&mut w, 8));
    assert!(matches!(result, Err(StateError::Budget("type names"))));
    assert_eq!(graph.types.len(), u16::MAX as usize);
    assert_eq!(graph.types.try_id("last"), Some(u16::MAX));
    assert_eq!(graph.types.try_id("last"), Some(u16::MAX));
}
