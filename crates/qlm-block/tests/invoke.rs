//! Invoking acquired capabilities over the working graph, one step of the cycle at a time: address by counted keys,
//! filter by arity/domain/definedness, bind, execute, write; a later step consumes an earlier result node.
//! Capabilities: MID-CURRICULUM-001's frozen library (qlm-synth fixture).

#[path = "common/results.rs"]
mod common_results;
mod cycle_support;
use cycle_support::counted::{start, Counted};
use cycle_support::{caps, observed};
use qlm_alu::Value;
use qlm_block::cycle::{
    step_content, CycleTypes, DefinitionError, LimitError, Partial, Proposal, RefusalReason,
    ScorerError, StepRecord, TemplateStep, TransformError, WriteRefusal,
};
use qlm_block::invoke::*;
use qlm_block::quantity::graph::QuantityTypes;
use qlm_block::state::{Graph, Mode, ModelRef, NodeId, NodeKind, Provenance, StateBudgets};

const ARITHMETIC: [&str; 3] = ["arithmetic.add", "arithmetic.double", "arithmetic.subtract"];

/// A graph with one observed quantity per value, and a Goal.
fn setup(vals: &[i64]) -> (Graph, CycleTypes, Partial, NodeId) {
    let mut g = Graph::new();
    g.set_state_budgets(StateBudgets {
        max_nodes: 1000,
        max_edges: 1000,
        max_dense_values: 0,
    });
    let t = CycleTypes::intern(&mut g);
    let inputs: Vec<NodeId> = (vals.iter())
        .map(|&v| cycle_support::quantity(&mut g, &t, v))
        .collect();
    let goal = g.add_node(NodeKind::Goal, observed()).unwrap();
    (g, t, start(&inputs, &[]), goal)
}

/// The nodes a later step may read, in the whole graph.
fn live(g: &Graph, t: &QuantityTypes) -> Vec<Operand> {
    operands(g, t, &|_| vec![]).unwrap()
}

fn w(s: &str) -> Vec<String> {
    s.split_whitespace().map(|x| format!("w:{x}")).collect()
}

fn keys() -> CountedKeys {
    // classes: 0 add, 1 double, 2 subtract
    let mut k = CountedKeys::new(3, 0.5).unwrap();
    for s in ["what is the sum of", "add together", "total of"] {
        k.count(0, &w(s)).unwrap();
    }
    for s in ["twice", "double the number", "two times"] {
        k.count(1, &w(s)).unwrap();
    }
    for s in ["take away", "minus", "how many are left after removing"] {
        k.count(2, &w(s)).unwrap();
    }
    k
}

fn binds() -> BindTable {
    let mut b = BindTable::new(0.5).unwrap();
    // subtract: the first-mentioned number is the minuend
    for _ in 0..5 {
        b.count(2, 2, 0, &["rank:0".into()]).unwrap();
        b.count(2, 2, 1, &["rank:1".into()]).unwrap();
    }
    b
}

/// The three arithmetic programs, addressed by the words of `goal`.
fn addressed<'a>(c: &'a [Invocable], goal: &str) -> Counted<'a> {
    Counted::new(c, keys().log_posterior(&w(goal)), binds())
}

/// `at` after `proposal`, which wrote `result`.
fn after(mut at: Partial, proposal: Proposal, result: NodeId) -> Partial {
    let content = step_content(&at, proposal.kind, proposal.op, &proposal.operands).unwrap();
    at.steps.push(StepRecord {
        application: 0,
        offer: proposal.offer,
        step: TemplateStep {
            kind: proposal.kind,
            op: proposal.op,
            operands: proposal.operands,
        },
        results: vec![result],
        raw: proposal.log_prob,
        combined: proposal.log_prob,
        content,
        stop_log_prob: None,
    });
    at
}

#[test]
fn addresses_binds_executes_and_writes() {
    let c = caps(&ARITHMETIC);
    let (mut g, t, at, _) = setup(&[9, 4]);
    let out = addressed(&c, "minus").run(&mut g, &t, &at);
    let best = &out[0];
    assert_eq!(c[best.cap].name, "arithmetic.subtract");
    assert_eq!(best.value, Value::int(5)); // 9 - 4 by the counted binding, not 4 - 9
    assert_eq!(g.kind(best.node), Some(NodeKind::Result));
    let p = g.provenance(best.node).unwrap();
    assert_eq!(
        (p.mode, p.by),
        (Mode::Acquired, Some(ModelRef(c[2].id.bytes())))
    );
    assert_eq!(
        cycle_support::derived_from(&g, &t, best.node),
        best.operands
    );
    let total: f64 = out.iter().map(|x| x.prob).sum();
    assert!((total - 1.0).abs() < 1e-12);
}

#[test]
fn a_later_step_consumes_the_written_result() {
    let c = caps(&ARITHMETIC);
    let (mut g, t, at, _) = setup(&[3, 4]);
    let sum = addressed(&c, "sum of");
    let proposal = sum.propose(&g, &t, &at).unwrap().remove(0);
    let first = sum.apply(&mut g, &t, &at, &proposal).unwrap();
    assert_eq!(first.value, Value::int(7));
    // Re-address: the result is an operand now.
    assert!(live(&g, &t.quantity)
        .iter()
        .any(|o| o.node == first.node && o.feats.contains(&"kind:result".to_string())));
    let at = after(at, proposal, first.node);
    let second = addressed(&c, "twice").run(&mut g, &t, &at);
    assert_eq!(c[second[0].cap].name, "arithmetic.double");
    let chained = (second.iter())
        .find(|x| x.operands == [first.node])
        .expect("the program is offered the result");
    assert_eq!(chained.value, Value::int(14));
    assert_eq!(
        cycle_support::derived_from(&g, &t, chained.node),
        [first.node]
    );
}

#[test]
fn the_state_filters_arity_domain_and_definedness() {
    let c = caps(&ARITHMETIC);
    // One operand: binary capabilities are not proposed, whatever the address says.
    let (mut g, t, at, _) = setup(&[6]);
    let out = addressed(&c, "sum of minus").run(&mut g, &t, &at);
    assert!(out.iter().all(|x| c[x.cap].name == "arithmetic.double"));
    assert_eq!(out[0].value, Value::int(12));
    // Outside the declared domain: refused, not guessed.
    let (g, t, at, _) = setup(&[-6]);
    assert!(addressed(&c, "twice")
        .propose(&g, &t, &at)
        .unwrap()
        .is_empty());
    // A work bound too small to finish: no candidate.
    let mut tight = c.clone();
    for x in &mut tight {
        x.work = 0;
    }
    let (g, t, at, _) = setup(&[2, 3]);
    assert!(addressed(&tight, "sum")
        .propose(&g, &t, &at)
        .unwrap()
        .is_empty());
}

#[test]
fn bounds_and_errors_are_named() {
    let c = caps(&ARITHMETIC);
    let (g, t, at, _) = setup(&[1, 2, 3, 4, 5]);
    let refused = |step: &Counted<'_>| step.propose(&g, &t, &at).unwrap_err();
    let mut small = addressed(&c, "");
    small.bounds.invoke.max_operands = 4;
    assert!(matches!(
        refused(&small),
        TransformError::Limit(LimitError::Operands { found: 5, limit: 4 })
    ));
    let mut few = addressed(&c, "");
    few.bounds.invoke.max_bindings = 3;
    assert!(matches!(
        refused(&few),
        TransformError::Limit(LimitError::Bindings { limit: 3, .. })
    ));
    let two = CountedKeys::new(2, 0.5).unwrap().log_posterior(&[]);
    for scores in [two, vec![f64::NAN, 0.0, 0.0]] {
        let step = Counted::new(&c, scores, binds());
        assert!(matches!(refused(&step), TransformError::Scorer(_)));
    }
    assert!(CountedKeys::new(0, 1.0).is_err());
    assert!(CountedKeys::new(2, 0.0).is_err());
    let mut k = CountedKeys::new(2, 1.0).unwrap();
    assert!(k.count(2, &[]).is_err());
    let mut b = BindTable::new(1.0).unwrap();
    b.count(0, 2, 0, &[]).unwrap();
    assert!(b.count(0, 3, 0, &[]).is_err());
    // A write beyond the graph's budget is refused, and writes nothing.
    let (mut g, t, at, _) = setup(&[2, 3]);
    g.set_state_budgets(StateBudgets {
        max_nodes: g.len(),
        max_edges: 1000,
        max_dense_values: 0,
    });
    let sum = addressed(&c, "sum");
    let before = g.clone();
    for proposal in sum.propose(&g, &t, &at).unwrap() {
        let refusal = sum.apply(&mut g, &t, &at, &proposal).unwrap_err();
        assert!(matches!(refusal.reason, RefusalReason::Write(_)));
        assert_eq!(g.first_difference(&before, &|_| false), None);
    }
}

/// An address score of -inf masks a capability: it is not proposed, and the rest are.
#[test]
fn a_masked_capability_is_not_proposed() {
    let c = caps(&ARITHMETIC);
    let (mut g, t, at, _) = setup(&[9, 4]);
    let mut step = addressed(&c, "minus");
    let best = (0..c.len())
        .max_by(|&a, &b| step.scores[a].total_cmp(&step.scores[b]))
        .unwrap();
    step.scores[best] = f64::NEG_INFINITY;
    let out = step.run(&mut g, &t, &at);
    assert!(!out.is_empty());
    assert!(out.iter().all(|x| x.cap != best && x.prob.is_finite()));
    assert!((out.iter().map(|x| x.prob).sum::<f64>() - 1.0).abs() < 1e-12);
    step.scores = vec![f64::NEG_INFINITY; c.len()];
    assert!(step.propose(&g, &t, &at).unwrap().is_empty());
}

#[test]
fn deterministic_and_counting_is_a_posterior() {
    let k = keys();
    let lp = k.log_posterior(&w("twice"));
    let z: f64 = lp.iter().map(|x| x.exp()).sum();
    assert!((z - 1.0).abs() < 1e-12);
    assert!(lp[1] > lp[0] && lp[1] > lp[2]);
    assert_eq!(k.log_posterior(&w("unseen words")), k.log_posterior(&[]));
    let c = caps(&ARITHMETIC);
    let run = || {
        let (mut g, t, at, _) = setup(&[9, 4, 2]);
        addressed(&c, "minus").run(&mut g, &t, &at)
    };
    assert_eq!(run(), run());
}

/// Inside a region, a step's writes are checked against the region's budgets before the first: a Result node
/// that needs more edges than the region allows is refused with nothing written.
#[test]
fn a_step_in_a_region_is_checked_against_the_regions_budgets() {
    for (name, values, bindings) in [
        ("arithmetic.quotient", &[8, 0][..], Bindings::Distinct), // 0 / 8 is the only defined binding
        ("arithmetic.multiply", &[5][..], Bindings::WithRepetition),
    ] {
        let c = caps(&[name]);
        let (mut g, t, at, _) = setup(values);
        let r = g
            .open_region(StateBudgets {
                max_nodes: 8,
                max_edges: 1,
                max_dense_values: 0,
            })
            .unwrap();
        let step = Counted::flat(&c, bindings);
        let proposals = step.propose(&g, &t, &at).unwrap();
        assert_eq!(proposals.len(), 1);
        let len = g.len();
        let refusal = step.apply(&mut g, &t, &at, &proposals[0]).unwrap_err();
        assert!(
            matches!(
                refusal.reason,
                RefusalReason::Write(WriteRefusal::Budget(_))
            ),
            "{refusal:?}"
        );
        assert_eq!(g.len(), len, "nothing was written");
        g.discard_region(&r).unwrap();
    }
}

/// An offered capability's id must be its program's content id: it is the provenance written on results.
#[test]
fn an_invocable_whose_id_is_not_its_programs_is_refused() {
    let mut c = caps(&["arithmetic.quotient", "arithmetic.add"]);
    c[0].id = c[1].id;
    assert!(matches!(
        c[0].check().unwrap_err(),
        DefinitionError::ContentId { .. }
    ));
    let (g, t, at, _) = setup(&[8, 0]);
    assert!(matches!(
        Counted::flat(&c, Bindings::Distinct).propose(&g, &t, &at),
        Err(TransformError::Definition(
            DefinitionError::ContentId { .. }
        ))
    ));
}

// R11a (operand reuse) and R11b (caller-declared constants).

/// `square = multiply(x, x)` and `double = add(x, x)` from one operand: unreachable with distinct bindings,
/// reachable with repetition; the Result's `derived_from` names the operand once per slot.
#[test]
fn reuse_expresses_square_and_double() {
    for (name, x, want) in [("arithmetic.multiply", 7, 49), ("arithmetic.add", 6, 12)] {
        let c = caps(&[name]);
        let (mut g, t, at, _) = setup(&[x]);
        let distinct = Counted::flat(&c, Bindings::Distinct);
        assert!(distinct.propose(&g, &t, &at).unwrap().is_empty());
        let out = Counted::flat(&c, Bindings::WithRepetition).run(&mut g, &t, &at);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].value, Value::int(want));
        let q = at.inputs[0];
        assert_eq!(out[0].operands, vec![q, q]);
        assert_eq!(cycle_support::derived_from(&g, &t, out[0].node), [q, q]);
    }
}

/// `successor = add(x, 1)` with a caller-declared constant 1: the constant is an operand (it takes no rank, so the
/// quantities' features and the state's features are unchanged), the counted binding puts it in slot 1, and the
/// Result's `derived_from` names the constant node.
#[test]
fn a_declared_constant_expresses_successor() {
    let c = caps(&["arithmetic.add"]);
    let (mut g, t, at, _) = setup(&[9]);
    let q = t.quantity;
    let (ops0, f0) = (live(&g, &q), state_features(&g, &q).unwrap());
    let one = write_constant(&mut g, &q, Value::int(1)).unwrap();
    assert!(is_constant(&g, one) && !is_constant(&g, ops0[0].node));
    let p = g.provenance(one).unwrap();
    assert_eq!(
        (p.mode, p.by, p.op.as_str()),
        (Mode::Supplied, None, "constant")
    );
    assert_eq!(state_features(&g, &q).unwrap(), f0);
    let ops = live(&g, &q);
    assert_eq!(ops[0], ops0[0]);
    assert_eq!(ops[1].node, one);
    assert_eq!(ops[1].feats, vec!["kind:constant", "constant:1"]);
    let mut b = BindTable::new(0.5).unwrap();
    for _ in 0..5 {
        b.count(0, 2, 0, &["kind:quantity".into()]).unwrap();
        b.count(0, 2, 1, &["kind:constant".into(), "constant:1".into()])
            .unwrap();
    }
    let at = start(&at.inputs, &[one]);
    let out = Counted::new(&c, vec![0.0], b).run(&mut g, &t, &at);
    assert_eq!(out[0].value, Value::int(10));
    assert_eq!(out[0].operands, vec![ops[0].node, one]);
    assert_eq!(
        cycle_support::derived_from(&g, &t, out[0].node),
        [ops[0].node, one]
    );
    // Refusals write nothing: a value that is not a number, a full budget.
    let len = g.len();
    assert!(write_constant(&mut g, &q, Value::Ref(qlm_alu::NodeId(0))).is_err());
    g.set_state_budgets(StateBudgets {
        max_nodes: len,
        max_edges: 1000,
        max_dense_values: 0,
    });
    assert!(matches!(
        write_constant(&mut g, &q, Value::int(2)),
        Err(WriteRefusal::Budget(_))
    ));
    assert_eq!(g.len(), len);
}

/// The enumeration order is lexicographic in operand indices; the distinct bindings keep their relative order, and
/// `max_bindings` refuses (never truncates) past n^k in the repetition mode, as past n!/(n-k)! in the distinct one.
#[test]
fn binding_order_and_bound() {
    let c = caps(&["arithmetic.add"]);
    let (g, t, at, _) = setup(&[1, 10, 100]);
    let x = &at.inputs;
    // A never-counted binding table and one capability: every candidate ties, so the output is the enumeration.
    let bound = |bindings, max| {
        let mut step = Counted::flat(&c, bindings);
        step.bounds.invoke.max_bindings = max;
        step.propose(&g, &t, &at).map(|all| {
            (all.iter())
                .map(|p| p.operands.iter().map(|r| at.node(r).unwrap()).collect())
                .collect::<Vec<Vec<NodeId>>>()
        })
    };
    let mut want = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            want.push(vec![x[i], x[j]]);
        }
    }
    assert_eq!(bound(Bindings::WithRepetition, 64).unwrap(), want);
    assert_eq!(bound(Bindings::WithRepetition, 9).unwrap(), want);
    assert!(matches!(
        bound(Bindings::WithRepetition, 8),
        Err(TransformError::Limit(LimitError::Bindings { limit: 8, .. }))
    ));
    want.retain(|p| p[0] != p[1]);
    assert_eq!(bound(Bindings::Distinct, 6).unwrap(), want);
}

#[test]
fn stale_results_leave_the_operand_set_and_cannot_be_resubmitted() {
    use qlm_block::cycle::selection::names::EXPIRED;
    let (mut g, t, _, _) = setup(&[]);
    let q = t.quantity;
    let mut result = || {
        let n = g.add_node(NodeKind::Result, observed()).unwrap();
        g.set_attr(n, q.value, Value::int(4)).unwrap();
        n
    };
    let (old, child, other) = (result(), result(), result());
    g.add_edge(child, q.derived_from, old, 1.0).unwrap();
    assert_eq!(live(&g, &q).len(), 3);
    let flag = g.types.id(EXPIRED);
    g.set_attr(old, flag, Value::Bool(true)).unwrap();
    let nodes: Vec<_> = live(&g, &q).iter().map(|o| o.node).collect();
    assert_eq!(nodes, vec![other]);
    assert!(state_features(&g, &q)
        .unwrap()
        .contains(&"state:results=1".to_owned()));
    let c = caps(&["arithmetic.double"]);
    let step = Counted::flat(&c, Bindings::Distinct);
    for node in [old, child] {
        assert_eq!(
            step.propose(&g, &t, &start(&[node], &[])).unwrap_err(),
            TransformError::Scorer(ScorerError::IneligibleResult { node })
        );
    }
}

fn identify(g: &mut Graph, owner: usize, targets: &[usize]) {
    use qlm_block::cycle::{apply_writes, GraphWrite, IdentityReason, Place};
    apply_writes(
        g,
        None,
        &[GraphWrite::Identity {
            mention: Place::Node(owner),
            candidates: targets
                .iter()
                .map(|&n| (Place::Node(n), 1., IdentityReason::Asserted))
                .collect(),
        }],
    )
    .unwrap();
}

#[test]
fn each_consumer_role_keeps_its_revision_and_shared_results_remain_eligible() {
    use common_results::write_result;
    use qlm_block::cycle::{
        identity::{reference, revision},
        selection::is_eligible,
    };
    let (mut g, t, _, _) = setup(&[]);
    let t = t.quantity;
    let supplied = || Provenance {
        mode: Mode::Supplied,
        by: None,
        op: "fixture".into(),
    };
    let result = |g: &mut Graph, from: &[usize]| {
        write_result(
            g,
            (t.value, t.derived_from),
            Value::int(3),
            from,
            supplied(),
        )
        .unwrap()
    };
    let first = result(&mut g, &[]);
    let peer = result(&mut g, &[]);
    let [a, b] = [0, 1].map(|_| g.add_node(NodeKind::Support, supplied()).unwrap());
    for n in [a, b] {
        identify(&mut g, n, &[first]);
    }
    let pins = [a, b].map(|n| revision(&g, n).unwrap().unwrap());
    let use_a = result(&mut g, &[a, a]);
    let use_b = result(&mut g, &[b]);
    let history = reference::uses(&g, use_a).unwrap();
    assert_eq!(history.len(), 2);
    assert_eq!(history[0], history[1]);
    let marker = g.types.id("identity.use");
    let dep = t.derived_from;
    for bad in [
        vec![(marker, a)],
        vec![(marker, a), (marker, a), (dep, pins[0])],
        vec![(marker, a), (dep, pins[1])],
        vec![(dep, b), (dep, pins[0])],
    ] {
        let mut branch = g.clone();
        for (kind, dst) in bad {
            branch.add_edge(use_a, kind, dst, 1.0).unwrap();
        }
        assert_eq!(
            reference::uses(&branch, use_a),
            Err(reference::Refusal::InvalidReference(use_a))
        );
    }
    let two_roles = result(&mut g, &[]);
    for _ in 0..2 {
        g.add_edge(two_roles, marker, a, 1.0).unwrap();
        g.add_edge(two_roles, dep, pins[0], 1.0).unwrap();
    }
    assert_eq!(reference::uses(&g, two_roles).unwrap(), history);
    assert_ne!(pins[0], pins[1]);
    for r in pins {
        assert_eq!(reference::target(&g, r), Ok(first));
    }
    for replacement in [first, peer] {
        let mut branch = g.clone();
        identify(&mut branch, a, &[replacement]);
        assert!(reference::target(&branch, pins[0]).is_err());
        assert_eq!(reference::target(&branch, pins[1]), Ok(first));
        assert_eq!(reference::uses(&branch, use_a).unwrap(), history);
        assert!(!is_eligible(&branch, use_a).unwrap());
        assert!(is_eligible(&branch, use_b).unwrap());
        assert_eq!(
            reference::target(&branch, revision(&branch, a).unwrap().unwrap()),
            Ok(replacement)
        );
    }
}

#[test]
fn reference_ambiguity_and_unpinned_literals_do_not_create_uses() {
    use qlm_block::cycle::identity::{reference, revision};
    let (mut g, _, _, goal) = setup(&[]);
    g.add(0);
    g.add(0);
    let endpoints = g.token_nodes().to_vec();
    identify(&mut g, goal, &endpoints);
    let rev = revision(&g, goal).unwrap().unwrap();
    assert!(matches!(
        reference::target(&g, rev),
        Err(reference::Refusal::Unresolved(_))
    ));
    assert!(reference::target(&g, endpoints[0]).is_err());
    assert!(reference::target(&g, g.len()).is_err());
}

#[test]
fn reference_pin_and_dependency_exhaustion_are_atomic() {
    use qlm_block::cycle::{apply_writes, selection::names::DERIVED_FROM, GraphWrite, Place};
    let (mut g, _, _, goal) = setup(&[]);
    g.add(0);
    let node = g.token_nodes()[0];
    identify(&mut g, goal, &[node]);
    let mut limits = g.state_budgets().unwrap();
    limits.max_edges = 1;
    g.set_state_budgets(limits);
    let before = g.clone();
    let edge = GraphWrite::Edge {
        from: Place::New(0),
        relation: DERIVED_FROM.into(),
        to: Place::Node(goal),
        weight: 1.,
    };
    let create = GraphWrite::Node {
        kind: NodeKind::Result,
        provenance: Provenance {
            mode: Mode::Supplied,
            by: None,
            op: "test".into(),
        },
    };
    assert!(apply_writes(&mut g, None, &[create, edge]).is_err());
    assert_eq!(g.first_difference(&before, &|_| false), None);
}

/// Supplied demand over a pinned result. The program and operand reader are
/// the ordinary ones. No producer or choice is inferred from this fixture.
#[test]
fn changing_a_pin_changes_the_acquired_double_and_excludes_the_old_use() {
    use common_results::write_result;
    use qlm_block::cycle::{
        identity::{reference, revision},
        selection::is_eligible,
    };
    let (mut g, types, _, _) = setup(&[]);
    let t = types.quantity;
    let by = || Provenance {
        mode: Mode::Supplied,
        by: None,
        op: "fixture".into(),
    };
    let owner = g.add_node(NodeKind::Support, by()).unwrap();
    let c = caps(&["arithmetic.double"]);
    let targets = [3, 5].map(|x| {
        write_result(&mut g, (t.value, t.derived_from), Value::int(x), &[], by()).unwrap()
    });
    let mut past = vec![];
    for (i, want) in [(0, 6), (1, 10), (0, 6)] {
        identify(&mut g, owner, &[targets[i]]);
        let pin = revision(&g, owner).unwrap().unwrap();
        let selected = reference::target(&g, pin).unwrap();
        assert_eq!(selected, targets[i]);
        let value = g.attr(selected, t.value).unwrap().clone();
        let input = write_result(
            &mut g,
            (t.value, t.derived_from),
            value,
            &[owner, selected],
            by(),
        )
        .unwrap();
        let uses = reference::uses(&g, input).unwrap();
        assert_eq!(uses.len(), 1);
        assert_eq!((uses[0].owner, uses[0].revision), (owner, pin));
        let available = live(&g, &t);
        for &(old, product) in &past {
            for node in [old, product] {
                assert!(!is_eligible(&g, node).unwrap());
                assert!(available.iter().all(|o| o.node != node));
                assert!(g.attr(node, t.value).is_some());
            }
        }
        assert!(available.iter().any(|o| o.node == input));
        let step = Counted::flat(&c, Bindings::Distinct);
        let out = step.run(&mut g, &types, &start(&[input], &[]));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].operands, vec![input]);
        assert_eq!(out[0].value, Value::int(want));
        let product = out[0].node;
        assert_eq!(g.attr(product, t.value), Some(&Value::int(want)));
        assert!(is_eligible(&g, product).unwrap());
        past.push((input, product));
    }
}
