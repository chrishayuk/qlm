//! Invoking acquired capabilities over the working graph: address by counted keys, filter by
//! arity/domain/definedness, bind, execute, write; a later step consumes an earlier result node.
//! Capabilities: MID-CURRICULUM-001's frozen library (qlm-synth fixture).

use qlm_alu::{Alu, Limits, Value};
use qlm_block::invoke::*;
use qlm_block::quantity::graph::QuantityTypes;
use qlm_block::Domain;
use qlm_synth::import::library_from_export;
use qlm_wgraph::{Graph, Mode, ModelRef, NodeKind, Predict, Provenance, StateBudgets};

fn caps(names: &[&str]) -> Vec<Invocable> {
    let v: serde_json::Value = serde_json::from_str(include_str!(
        "../../qlm-synth/tests/fixtures/curriculum001-library.json"
    ))
    .unwrap();
    let (lib, imported, _) = library_from_export(&v).unwrap();
    names
        .iter()
        .map(|n| {
            let c = imported.iter().find(|c| c.name == *n).unwrap();
            Invocable {
                id: c.id,
                name: c.name.clone(),
                op: lib.get(c.id).unwrap(),
                domain: Domain::NonNegativeIntegers,
                work: 1 << 16,
                store_bits: 1 << 16,
                contract: None,
            }
        })
        .collect()
}

fn alu() -> Alu {
    Alu::new(Limits::bounded(4096, 8192))
}

fn setup(vals: &[i64]) -> (Graph, QuantityTypes, usize) {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 1000,
        max_edges: 1000,
        max_dense_values: 0,
    });
    let t = QuantityTypes::intern(&mut g);
    let obs = |op: &str| Provenance {
        mode: Mode::Observed,
        by: None,
        op: op.into(),
    };
    for &v in vals {
        let n = g.add_node(NodeKind::Quantity, obs("record")).unwrap();
        g.set_attr(n, t.value, Value::int(v)).unwrap();
    }
    let goal = g.add_node(NodeKind::Goal, obs("question")).unwrap();
    (g, t, goal)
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

fn cfg(write: bool, require: Option<usize>) -> InvokeConfig {
    InvokeConfig {
        top_caps: 3,
        max_operands: 8,
        max_bindings: 64,
        bindings: Bindings::Distinct,
        require,
        write,
    }
}

#[test]
fn addresses_binds_executes_and_writes() {
    let c = caps(&["arithmetic.add", "arithmetic.double", "arithmetic.subtract"]);
    let (mut g, t, goal) = setup(&[9, 4]);
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    let out = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &keys().log_posterior(&w("minus")),
        &binds(),
        &ops,
        &cfg(true, None),
        &alu(),
    )
    .unwrap();
    let best = &out[0];
    assert_eq!(c[best.cap].name, "arithmetic.subtract");
    assert_eq!(best.value, Value::int(5)); // 9 - 4 by the counted binding, not 4 - 9
    let n = best.node.unwrap();
    assert_eq!(g.kind(n), Some(NodeKind::Result));
    let p = g.provenance(n).unwrap();
    assert_eq!(
        (p.mode, p.by),
        (Mode::Acquired, Some(ModelRef(c[2].id.bytes())))
    );
    let from: Vec<usize> = g.edges(n, t.derived_from).iter().map(|e| e.dst).collect();
    assert_eq!(from, best.operands);
    let total: f64 = out.iter().map(|x| x.prob).sum();
    assert!((total - 1.0).abs() < 1e-12);
    let linked: f64 = g.edges(goal, t.candidate).iter().map(|e| e.weight).sum();
    assert!((linked - 1.0).abs() < 1e-12);
}

#[test]
fn a_later_step_consumes_the_written_result() {
    let c = caps(&["arithmetic.add", "arithmetic.double", "arithmetic.subtract"]);
    let (mut g, t, goal) = setup(&[3, 4]);
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    let s1 = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &keys().log_posterior(&w("sum of")),
        &binds(),
        &ops,
        &cfg(true, None),
        &alu(),
    )
    .unwrap();
    assert_eq!(s1[0].value, Value::int(7));
    let r = s1[0].node.unwrap();
    // Re-address: the result is an operand now; the chain requires it.
    let ops2 = operands(&g, &t, &|_| vec![]).unwrap();
    assert!(ops2
        .iter()
        .any(|o| o.node == r && o.feats.contains(&"kind:result".to_string())));
    let s2 = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &keys().log_posterior(&w("twice")),
        &binds(),
        &ops2,
        &cfg(true, Some(r)),
        &alu(),
    )
    .unwrap();
    assert_eq!(c[s2[0].cap].name, "arithmetic.double");
    assert_eq!(s2[0].value, Value::int(14));
    let n = s2[0].node.unwrap();
    assert_eq!(g.edges(n, t.derived_from)[0].dst, r);
}

#[test]
fn writes_disabled_leave_the_graph_unchanged() {
    let c = caps(&["arithmetic.add", "arithmetic.double", "arithmetic.subtract"]);
    let (mut g, t, goal) = setup(&[3, 4]);
    let before = g.nodes_of(NodeKind::Result).len();
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    let out = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &keys().log_posterior(&w("sum of")),
        &binds(),
        &ops,
        &cfg(false, None),
        &alu(),
    )
    .unwrap();
    assert!(out.iter().all(|x| x.node.is_none()));
    assert_eq!(g.nodes_of(NodeKind::Result).len(), before);
    assert!(g.edges(goal, t.candidate).is_empty());
}

#[test]
fn the_state_filters_arity_domain_and_definedness() {
    let c = caps(&["arithmetic.add", "arithmetic.double", "arithmetic.subtract"]);
    // One operand: binary capabilities are not proposed, whatever the address says.
    let (mut g, t, goal) = setup(&[6]);
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    let out = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &keys().log_posterior(&w("sum of minus")),
        &binds(),
        &ops,
        &cfg(false, None),
        &alu(),
    )
    .unwrap();
    assert!(out.iter().all(|x| c[x.cap].name == "arithmetic.double"));
    assert_eq!(out[0].value, Value::int(12));
    // Outside the declared domain: refused, not guessed.
    let (mut g, t, goal) = setup(&[-6]);
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    let out = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &keys().log_posterior(&w("twice")),
        &binds(),
        &ops,
        &cfg(false, None),
        &alu(),
    )
    .unwrap();
    assert!(out.is_empty());
    // A work bound too small to finish: no candidate.
    let mut tight = c.clone();
    for x in &mut tight {
        x.work = 0;
    }
    let (mut g, t, goal) = setup(&[2, 3]);
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    let out = invoke_step(
        &mut g,
        &t,
        goal,
        &tight,
        &keys().log_posterior(&w("sum")),
        &binds(),
        &ops,
        &cfg(false, None),
        &alu(),
    )
    .unwrap();
    assert!(out.is_empty());
}

#[test]
fn bounds_and_errors_are_named() {
    let c = caps(&["arithmetic.add", "arithmetic.double", "arithmetic.subtract"]);
    let (mut g, t, goal) = setup(&[1, 2, 3, 4, 5]);
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    let mut small = cfg(false, None);
    small.max_operands = 4;
    let e = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &keys().log_posterior(&[]),
        &binds(),
        &ops,
        &small,
        &alu(),
    );
    assert!(e.unwrap_err().contains("at most 4"));
    let mut few = cfg(false, None);
    few.max_bindings = 3;
    let e = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &keys().log_posterior(&[]),
        &binds(),
        &ops,
        &few,
        &alu(),
    );
    assert!(e.unwrap_err().contains("bindings"));
    let k2 = CountedKeys::new(2, 0.5).unwrap();
    let e = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &k2.log_posterior(&[]),
        &binds(),
        &ops,
        &cfg(false, None),
        &alu(),
    );
    assert!(e.unwrap_err().contains("address scores"));
    let nan = [f64::NAN, 0.0, 0.0];
    let e = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &nan,
        &binds(),
        &ops,
        &cfg(false, None),
        &alu(),
    );
    assert!(e.unwrap_err().contains("NaN"));
    assert!(CountedKeys::new(0, 1.0).is_err());
    assert!(CountedKeys::new(2, 0.0).is_err());
    let mut k = CountedKeys::new(2, 1.0).unwrap();
    assert!(k.count(2, &[]).is_err());
    let mut b = BindTable::new(1.0).unwrap();
    b.count(0, 2, 0, &[]).unwrap();
    assert!(b.count(0, 3, 0, &[]).is_err());
    // Writes beyond the graph's budget are refused.
    let (mut g, t, goal) = setup(&[2, 3]);
    g.set_state_budgets(StateBudgets {
        max_nodes: 3,
        max_edges: 1000,
        max_dense_values: 0,
    });
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    let e = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &keys().log_posterior(&w("sum")),
        &binds(),
        &ops,
        &cfg(true, None),
        &alu(),
    );
    assert!(e.is_err());
    // A refusal writes nothing: the budget, an unknown goal.
    assert!(g.nodes_of(NodeKind::Result).is_empty());
    assert!(g.edges(goal, t.candidate).is_empty());
    let (mut g, t, goal) = setup(&[2, 3]);
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    let e = invoke_step(
        &mut g,
        &t,
        999,
        &c,
        &keys().log_posterior(&w("sum")),
        &binds(),
        &ops,
        &cfg(true, None),
        &alu(),
    );
    assert!(e.unwrap_err().contains("goal"));
    assert!(g.nodes_of(NodeKind::Result).is_empty());
    assert_eq!(operands(&g, &t, &|_| vec![]).unwrap().len(), 2);
    let _ = goal;
}

/// An address score of -inf masks a capability: it is not proposed, and the rest are written.
#[test]
fn a_masked_capability_is_not_proposed() {
    let c = caps(&["arithmetic.add", "arithmetic.double", "arithmetic.subtract"]);
    let (mut g, t, goal) = setup(&[9, 4]);
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    let mut lp = keys().log_posterior(&w("minus"));
    let best = (0..lp.len())
        .max_by(|&a, &b| lp[a].total_cmp(&lp[b]))
        .unwrap();
    lp[best] = f64::NEG_INFINITY;
    let out = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &lp,
        &binds(),
        &ops,
        &cfg(true, None),
        &alu(),
    )
    .unwrap();
    assert!(!out.is_empty());
    assert!(out.iter().all(|x| x.cap != best && x.prob.is_finite()));
    assert!((out.iter().map(|x| x.prob).sum::<f64>() - 1.0).abs() < 1e-12);
    assert_eq!(g.nodes_of(NodeKind::Result).len(), out.len());
    let all_masked = vec![f64::NEG_INFINITY; c.len()];
    let none = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &all_masked,
        &binds(),
        &ops,
        &cfg(true, None),
        &alu(),
    )
    .unwrap();
    assert!(none.is_empty());
}

#[test]
fn deterministic_and_counting_is_a_posterior() {
    let k = keys();
    let lp = k.log_posterior(&w("twice"));
    let z: f64 = lp.iter().map(|x| x.exp()).sum();
    assert!((z - 1.0).abs() < 1e-12);
    assert!(lp[1] > lp[0] && lp[1] > lp[2]);
    assert_eq!(k.log_posterior(&w("unseen words")), k.log_posterior(&[]));
    let c = caps(&["arithmetic.add", "arithmetic.double", "arithmetic.subtract"]);
    let run = || {
        let (mut g, t, goal) = setup(&[9, 4, 2]);
        let ops = operands(&g, &t, &|_| vec![]).unwrap();
        invoke_step(
            &mut g,
            &t,
            goal,
            &c,
            &keys().log_posterior(&w("minus")),
            &binds(),
            &ops,
            &cfg(true, None),
            &alu(),
        )
        .unwrap()
    };
    assert_eq!(run(), run());
}

/// Inside a region, a step's writes are checked against the region's budgets before the first: a Result node
/// that needs more edges than the region allows is refused with nothing written.
#[test]
fn a_step_in_a_region_is_checked_against_the_regions_budgets() {
    let c = caps(&["arithmetic.quotient"]);
    let (mut g, t, _) = setup(&[8, 0]); // 0 / 8 is the only defined binding
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    let r = g
        .open_region(StateBudgets {
            max_nodes: 8,
            max_edges: 1,
            max_dense_values: 0,
        })
        .unwrap();
    let goal = g
        .add_node(
            NodeKind::Goal,
            Provenance {
                mode: Mode::Observed,
                by: None,
                op: "q".into(),
            },
        )
        .unwrap();
    let len = g.len();
    let out = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &[0.0],
        &binds(),
        &ops,
        &cfg(true, None),
        &alu(),
    );
    assert!(out.unwrap_err().contains("at most 1 edges"));
    assert_eq!(g.len(), len, "nothing was written");
    g.discard_region(&r).unwrap();
}

/// An offered capability's id must be its program's content id: it is the provenance written on results.
#[test]
fn an_invocable_whose_id_is_not_its_programs_is_refused() {
    let mut c = caps(&["arithmetic.quotient", "arithmetic.add"]);
    c[0].id = c[1].id;
    assert!(matches!(
        c[0].check().unwrap_err(),
        qlm_block::cycle::DefinitionError::ContentId {
            of: qlm_block::cycle::Defined::Program,
            ..
        }
    ));
    let (mut g, t, goal) = setup(&[8, 0]);
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    let len = g.len();
    let out = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &[0.0, 0.0],
        &binds(),
        &ops,
        &cfg(true, None),
        &alu(),
    );
    assert!(out.is_err());
    assert_eq!(g.len(), len);
}

// R11a (operand reuse) and R11b (caller-declared constants).

fn reuse(write: bool) -> InvokeConfig {
    InvokeConfig {
        bindings: Bindings::WithRepetition,
        ..cfg(write, None)
    }
}

fn step(
    g: &mut Graph,
    t: &QuantityTypes,
    goal: usize,
    c: &[Invocable],
    ops: &[Operand],
    cfg: &InvokeConfig,
) -> Result<Vec<StepCandidate>, String> {
    let flat = vec![0.0; c.len()];
    let none = BindTable::new(0.5).unwrap();
    invoke_step(g, t, goal, c, &flat, &none, ops, cfg, &alu())
}

/// `square = multiply(x, x)` and `double = add(x, x)` from one operand: unreachable with distinct bindings,
/// reachable with repetition; the Result's `derived_from` names the operand once per slot.
#[test]
fn reuse_expresses_square_and_double() {
    for (name, x, want) in [("arithmetic.multiply", 7, 49), ("arithmetic.add", 6, 12)] {
        let c = caps(&[name]);
        let (mut g, t, goal) = setup(&[x]);
        let ops = operands(&g, &t, &|_| vec![]).unwrap();
        assert!(step(&mut g, &t, goal, &c, &ops, &cfg(true, None))
            .unwrap()
            .is_empty());
        let out = step(&mut g, &t, goal, &c, &ops, &reuse(true)).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].value, Value::int(want));
        let q = ops[0].node;
        assert_eq!(out[0].operands, vec![q, q]);
        let n = out[0].node.unwrap();
        let from: Vec<usize> = g.edges(n, t.derived_from).iter().map(|e| e.dst).collect();
        assert_eq!(from, vec![q, q]);
    }
}

/// `successor = add(x, 1)` with a caller-declared constant 1: the constant is an operand (it takes no rank, so the
/// quantities' features and the state's features are unchanged), the counted binding puts it in slot 1, and the
/// Result's `derived_from` names the constant node.
#[test]
fn a_declared_constant_expresses_successor() {
    let c = caps(&["arithmetic.add"]);
    let (mut g, t, goal) = setup(&[9]);
    let (ops0, f0) = (
        operands(&g, &t, &|_| vec![]).unwrap(),
        state_features(&g, &t).unwrap(),
    );
    let one = write_constant(&mut g, &t, Value::int(1)).unwrap();
    assert!(is_constant(&g, one) && !is_constant(&g, ops0[0].node));
    let p = g.provenance(one).unwrap();
    assert_eq!(
        (p.mode, p.by, p.op.as_str()),
        (Mode::Supplied, None, "constant")
    );
    assert_eq!(state_features(&g, &t).unwrap(), f0);
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    assert_eq!(ops[0], ops0[0]);
    assert_eq!(ops[1].node, one);
    assert_eq!(ops[1].feats, vec!["kind:constant", "constant:1"]);
    let mut b = BindTable::new(0.5).unwrap();
    for _ in 0..5 {
        b.count(0, 2, 0, &["kind:quantity".into()]).unwrap();
        b.count(0, 2, 1, &["kind:constant".into(), "constant:1".into()])
            .unwrap();
    }
    let out = invoke_step(
        &mut g,
        &t,
        goal,
        &c,
        &[0.0],
        &b,
        &ops,
        &cfg(true, None),
        &alu(),
    )
    .unwrap();
    assert_eq!(out[0].value, Value::int(10));
    assert_eq!(out[0].operands, vec![ops[0].node, one]);
    let n = out[0].node.unwrap();
    let from: Vec<usize> = g.edges(n, t.derived_from).iter().map(|e| e.dst).collect();
    assert_eq!(from, vec![ops[0].node, one]);
    // Refusals write nothing: a value that is not a number, a full budget.
    let len = g.len();
    assert!(write_constant(&mut g, &t, Value::Ref(qlm_alu::NodeId(0))).is_err());
    g.set_state_budgets(StateBudgets {
        max_nodes: len,
        max_edges: 1000,
        max_dense_values: 0,
    });
    assert!(matches!(
        write_constant(&mut g, &t, Value::int(2)),
        Err(qlm_block::cycle::WriteRefusal::Budget(_))
    ));
    assert_eq!(g.len(), len);
}

/// The enumeration order is lexicographic in operand indices; the distinct bindings keep their relative order, and
/// `max_bindings` refuses (never truncates) past n^k in the repetition mode, as past n!/(n-k)! in the distinct one.
#[test]
fn binding_order_and_bound() {
    let c = caps(&["arithmetic.add"]);
    let (mut g, t, goal) = setup(&[1, 10, 100]);
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    let x: Vec<usize> = ops.iter().map(|o| o.node).collect();
    // A never-counted binding table and one capability: every candidate ties, so the output is the enumeration.
    let all = step(&mut g, &t, goal, &c, &ops, &reuse(false)).unwrap();
    let got: Vec<Vec<usize>> = all.iter().map(|o| o.operands.clone()).collect();
    let mut want = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            want.push(vec![x[i], x[j]]);
        }
    }
    assert_eq!(got, want);
    let distinct = step(&mut g, &t, goal, &c, &ops, &cfg(false, None)).unwrap();
    let d: Vec<Vec<usize>> = distinct.iter().map(|o| o.operands.clone()).collect();
    let filtered: Vec<Vec<usize>> = want.into_iter().filter(|p| p[0] != p[1]).collect();
    assert_eq!(d, filtered);
    assert_eq!(
        all,
        step(&mut g, &t, goal, &c, &ops, &reuse(false)).unwrap()
    );
    let mut at = reuse(false);
    at.max_bindings = 9;
    assert_eq!(step(&mut g, &t, goal, &c, &ops, &at).unwrap().len(), 9);
    at.max_bindings = 8;
    let e = step(&mut g, &t, goal, &c, &ops, &at).unwrap_err();
    assert!(e.contains("more than 8 bindings"), "{e}");
    let mut d6 = cfg(false, None);
    d6.max_bindings = 6;
    assert_eq!(step(&mut g, &t, goal, &c, &ops, &d6).unwrap().len(), 6);
    // `require` holds with repetition: every binding uses the required node.
    let mut req = reuse(false);
    req.require = Some(x[2]);
    let r = step(&mut g, &t, goal, &c, &ops, &req).unwrap();
    assert_eq!(r.len(), 5);
    assert!(r.iter().all(|o| o.operands.contains(&x[2])));
}

/// With repetition, a refusal inside a region (a Result needing more edges than the region allows) writes nothing.
#[test]
fn a_reuse_step_refused_in_a_region_writes_nothing() {
    let c = caps(&["arithmetic.multiply"]);
    let (mut g, t, _) = setup(&[5]);
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    let r = g
        .open_region(StateBudgets {
            max_nodes: 8,
            max_edges: 1,
            max_dense_values: 0,
        })
        .unwrap();
    let goal = g
        .add_node(
            NodeKind::Goal,
            Provenance {
                mode: Mode::Observed,
                by: None,
                op: "q".into(),
            },
        )
        .unwrap();
    let len = g.len();
    let e = step(&mut g, &t, goal, &c, &ops, &reuse(true)).unwrap_err();
    assert!(e.contains("at most 1 edges"), "{e}");
    assert_eq!(g.len(), len, "nothing was written");
    g.discard_region(&r).unwrap();
}

#[test]
fn stale_results_leave_the_operand_set_and_cannot_be_resubmitted() {
    use qlm_block::cycle::selection::names::EXPIRED;
    let (mut g, t, goal) = setup(&[]);
    let mut result = || {
        let n = g
            .add_node(
                NodeKind::Result,
                Provenance {
                    mode: Mode::Observed,
                    by: None,
                    op: "fixture".into(),
                },
            )
            .unwrap();
        g.set_attr(n, t.value, Value::int(4)).unwrap();
        n
    };
    let (old, child, other) = (result(), result(), result());
    g.add_edge(child, t.derived_from, old, 1.0).unwrap();
    let cached = operands(&g, &t, &|_| vec![]).unwrap();
    assert_eq!(cached.len(), 3);
    let flag = g.types.id(EXPIRED);
    g.set_attr(old, flag, Value::Bool(true)).unwrap();
    let live = operands(&g, &t, &|_| vec![]).unwrap();
    assert_eq!(live.iter().map(|o| o.node).collect::<Vec<_>>(), vec![other]);
    assert!(state_features(&g, &t)
        .unwrap()
        .contains(&"state:results=1".to_owned()));
    let c = caps(&["arithmetic.double"]);
    let before = g.len();
    for op in &cached[..2] {
        let err = invoke_step(
            &mut g,
            &t,
            goal,
            &c,
            &[0.0],
            &binds(),
            std::slice::from_ref(op),
            &cfg(true, None),
            &alu(),
        )
        .unwrap_err();
        assert!(err.contains("ineligible"), "{err}");
        assert_eq!(g.len(), before);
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
fn reference_handoff_keeps_equal_occurrences_separate_through_an_acquired_consumer() {
    use qlm_block::cycle::{
        identity::reference::{bind, materialise, target, Refusal},
        selection::is_eligible,
    };
    let consumer = caps(&["arithmetic.double"]);
    let (mut g, t, goal) = setup(&[]);
    let observed = || Provenance {
        mode: Mode::Observed,
        by: None,
        op: "test observation".into(),
    };
    // Supply the two identity decisions as graph state, never as arguments
    // to the reference producer or the acquired program.
    for _ in 0..3 {
        g.add(1);
    }
    let tokens = g.token_nodes().to_vec();
    let owners = [0, 1].map(|i| {
        let n = g.add_node(NodeKind::Support, observed()).unwrap();
        identify(&mut g, n, &[tokens[i]]);
        n
    });
    let uses = owners.map(|n| bind(&mut g, n).unwrap());
    let handle = g
        .types
        .get(qlm_block::cycle::identity::reference::REFERENCE)
        .unwrap();
    assert_ne!(g.attr(uses[0], handle), g.attr(uses[1], handle));
    assert!(operands(&g, &t, &|_| vec![]).unwrap().is_empty());
    for i in 0..2 {
        assert_eq!(target(&g, uses[i]), Ok(tokens[i]));
        let prior = g.len();
        assert_eq!(
            materialise(&mut g, uses[i]),
            Err(Refusal::NoPayload(tokens[i]))
        );
        assert_eq!(g.len(), prior);
    }
    for (n, x) in tokens.iter().zip([3, 3, 5]) {
        g.set_attr(*n, t.value, Value::int(x)).unwrap();
    }
    let run = |g: &mut Graph, r| {
        let payload = materialise(g, r).unwrap();
        let ops = operands(g, &t, &|_| vec![]).unwrap();
        let out = invoke_step(
            g,
            &t,
            goal,
            &consumer,
            &[0.],
            &binds(),
            &ops,
            &cfg(true, Some(payload)),
            &alu(),
        )
        .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].operands, vec![payload]);
        let result = out[0].node.unwrap();
        assert_eq!(g.provenance(result).unwrap().mode, Mode::Acquired);
        assert_eq!(g.edges(result, t.derived_from)[0].dst, payload);
        assert_eq!(
            g.edges(payload, t.derived_from)
                .iter()
                .map(|e| e.dst)
                .collect::<Vec<_>>(),
            vec![r, target(g, r).unwrap()]
        );
        result
    };
    let first = uses.map(|r| run(&mut g, r));
    assert_ne!(first[0], first[1]);
    for n in first {
        assert_eq!(g.attr(n, t.value), Some(&Value::int(6)));
    }
    for i in 0..2 {
        for x in [3, 5] {
            let mut branch = g.clone();
            branch.set_attr(tokens[i], t.value, Value::int(x)).unwrap();
            assert_eq!(target(&branch, uses[i]), Ok(tokens[i]));
            assert!(!is_eligible(&branch, first[i]).unwrap());
            assert!(is_eligible(&branch, first[1 - i]).unwrap());
            let fresh = run(&mut branch, uses[i]);
            assert_eq!(branch.attr(fresh, t.value), Some(&Value::int(2 * x)));
        }
    }
    for i in 0..2 {
        let mut branch = g.clone();
        identify(&mut branch, owners[i], &[tokens[2]]);
        assert!(!is_eligible(&branch, first[i]).unwrap());
        assert!(is_eligible(&branch, first[1 - i]).unwrap());
        assert_eq!(
            materialise(&mut branch, uses[i]),
            Err(Refusal::Ineligible(uses[i]))
        );
        let fresh = bind(&mut branch, owners[i]).unwrap();
        let new = run(&mut branch, fresh);
        assert_eq!(branch.attr(new, t.value), Some(&Value::int(10)));
        assert_eq!(branch.attr(first[i], t.value), Some(&Value::int(6)));
        assert_eq!(target(&branch, uses[1 - i]), Ok(tokens[1 - i]));
    }
}

#[test]
fn reference_ambiguity_and_unpinned_literals_do_not_create_uses() {
    use qlm_block::cycle::identity::{
        reference::{bind, target, Refusal},
        Resolution,
    };
    let (mut g, t, goal) = setup(&[]);
    for _ in 0..2 {
        g.add(1);
    }
    let tokens = g.token_nodes().to_vec();
    assert_eq!(
        bind(&mut g, goal),
        Err(Refusal::Unresolved(Resolution::Unexamined))
    );
    identify(&mut g, goal, &tokens);
    let prior = g.len();
    assert!(
        matches!(bind(&mut g,goal),Err(Refusal::Unresolved(Resolution::Identified(c))) if c.len()==2)
    );
    assert_eq!(g.len(), prior);
    let r = g.node_ref(tokens[0]).unwrap();
    g.set_attr(goal, t.value, Value::Ref(r)).unwrap();
    assert_eq!(target(&g, goal), Err(Refusal::InvalidReference(goal)));
}

#[test]
fn reference_pin_and_dependency_exhaustion_are_atomic() {
    use qlm_block::cycle::identity::reference::{bind, materialise, Refusal};
    let (mut g, t, goal) = setup(&[]);
    g.add(1);
    let n = g.token_nodes()[0];
    g.set_attr(n, t.value, Value::int(7)).unwrap();
    identify(&mut g, goal, &[n]);
    let generous = g.scope_budgets().unwrap();
    let tight = StateBudgets {
        max_edges: 1,
        ..generous
    };
    g.set_state_budgets(tight);
    let before = (g.len(), g.mutation_revision());
    assert!(matches!(bind(&mut g, goal), Err(Refusal::Write(_))));
    assert_eq!(before, (g.len(), g.mutation_revision()));
    g.set_state_budgets(generous);
    let handle = bind(&mut g, goal).unwrap();
    g.set_state_budgets(tight);
    let before = (g.len(), g.mutation_revision());
    assert!(matches!(
        materialise(&mut g, handle),
        Err(Refusal::Write(_))
    ));
    assert_eq!(before, (g.len(), g.mutation_revision()));
}
