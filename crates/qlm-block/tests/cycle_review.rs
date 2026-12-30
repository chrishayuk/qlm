//! Regression tests for the cycle review of 2026-12-08: what the work bound charges, a full graph never dropping an
//! accept silently, malformed scored goals, and an operand that only an edge chooses.

mod cycle_support;

use cycle_support::*;
use qlm_block::cycle::*;
use qlm_block::invoke::{BindTable, Bindings};
use qlm_block::state::NodeId;
use qlm_block::state::{Graph, NodeKind, StateBudgets};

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
    cfg.max_work = [1, 1 << 40];
    let results = g.nodes_of(NodeKind::Result).len();
    let out = invoke_run(&mut g, &t, &inputs, &cfg, &always(Verdict::Continue));
    // before: Exhausted with work [1, 0] reported, while proposing executed ~72,000 steps uncharged
    assert_eq!(out.status, Status::Spent);
    assert_eq!(out.work_by_kind, [1, 0]);
    assert_eq!(out.expansions_by_kind, [0, 0]);
    assert_eq!(g.nodes_of(NodeKind::Result).len(), results);
}

#[test]
fn a_long_execution_is_capped_at_the_work_left() {
    let (mut g, t) = graph();
    let (x, y) = (quantity(&mut g, &t, 5000), quantity(&mut g, &t, 5001));
    let mut cfg = config(1, 100, Bindings::Distinct);
    cfg.max_work = [10, 1 << 40];
    let out = invoke_run(&mut g, &t, &[x, y], &cfg, &always(Verdict::Accept));
    // before: Spent with work [0, 0], after ~30,000 steps ran; now the work done is the bound exactly
    assert_eq!(out.status, Status::Spent);
    assert_eq!(out.work_by_kind, [10, 0]);
    assert!(out.chains.is_empty());
}

#[test]
fn the_work_charged_never_passes_the_bound() {
    for bound in [0u64, 1, 5, 17, 40, 100, 1000] {
        let (mut g, t) = graph();
        let (x, y) = (quantity(&mut g, &t, 3), quantity(&mut g, &t, 4));
        let mut cfg = config(3, 4, Bindings::WithRepetition);
        cfg.max_work = [bound, 0];
        let out = invoke_run(&mut g, &t, &[x, y], &cfg, &always(Verdict::Continue));
        assert!(
            out.work_by_kind[0] <= bound,
            "{bound}: {:?}",
            out.work_by_kind
        );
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

/// ARCH-01. The fixture binds the call's operand from a supplied edge, so only the edge says which quantity is read. It
/// makes no claim about learned construction.
#[test]
fn changing_only_the_source_changes_the_result_and_restores_exactly() {
    let (mut g, t) = graph();
    // the first two are equal in value and are still two quantities
    let held = [3, 3, 5].map(|v| quantity(&mut g, &t, v));
    let amount = quantity(&mut g, &t, 1);
    let from = g.types.id("fixture/source");
    let request = g.add_node(NodeKind::Goal, observed()).unwrap();
    let point = |g: &mut Graph, source: usize| {
        g.remove_edges(request, from).unwrap();
        g.add_edge(request, from, held[source], 1.).unwrap();
    };
    let execute = |base: &Graph, source: usize| {
        let mut graph = base.clone();
        let read = graph.edges(request, from)[0].dst;
        let cfg = config(1, 100, Bindings::Distinct);
        let inputs = [read, amount];
        let out = invoke_run(&mut graph, &t, &inputs, &cfg, &always(Verdict::Accept));
        let add = caps(&["arithmetic.add"])[0].id;
        let sum = (out.chains.iter())
            .find(|c| {
                let s = &c.template.steps[0];
                s.op == add && s.operands == [Ref::Input(0), Ref::Input(1)]
            })
            .expect("the sum of the source and the amount");
        assert_eq!(derived_from(&graph, &t, last(sum)), [held[source], amount]);
        (value(&graph, &t, last(sum)).unwrap(), fingerprint(&graph))
    };
    point(&mut g, 0);
    let (before, first) = (fingerprint(&g), execute(&g, 0));
    point(&mut g, 1);
    let equal = execute(&g, 1);
    assert_eq!((first.0, equal.0), (4, 4));
    assert_ne!(first.1, equal.1, "equal values, another source");
    point(&mut g, 2);
    assert_eq!(execute(&g, 2).0, 6);
    point(&mut g, 0);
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
    use qlm_block::state::{StateError, WriteWork};
    let mut graph = Graph::new();
    while graph.types.len() < u16::MAX as usize {
        graph
            .types
            .try_id(&format!("private-{}", graph.types.len()))
            .unwrap();
    }
    let mut work = WriteWork::default();
    let result = graph.try_typed(64, &mut work, |mut w| CycleTypes::declare_in(&mut w));
    assert!(matches!(result, Err(StateError::Budget("type names"))));
    assert_eq!(graph.types.len(), u16::MAX as usize);
    assert_eq!(graph.types.try_id("last"), Some(u16::MAX));
    assert_eq!(graph.types.try_id("last"), Some(u16::MAX));
}
