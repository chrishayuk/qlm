//! Quantity state, derivations and capabilities on the working graph (graph-native convergence,
//! window 2): the graph read of the answer equals the derivation set's, results are addressable
//! nodes that later derivations consume, and acquired capabilities are transformations whose results
//! carry their identity.

mod common;

use common::quantity::*;
use qlm_alu::{AluOp, Value};
use qlm_block::cycle::{apply_writes, Place};
use qlm_block::invoke::Invocable;
use qlm_block::quantity::graph::{
    answer_values, derive_on_graph, reject_result, result_status, said_writes, write_records,
    QuantityTypes,
};
use qlm_block::{derive, Derivation, DerivationPolicy, Domain, Operand, QuantityState, Transform};
use qlm_program::capability::Library;
use qlm_wgraph::{
    Address, Back, Graph, HasValue, Mode, ModelRef, NodeKind, Predict, Provenance, StateBudgets,
};
use std::ops::Range;

struct ByLevel;

impl DerivationPolicy for ByLevel {
    fn identity(&self) -> qlm_block::PolicyIdentity {
        qlm_block::PolicyIdentity::Caller
    }
    fn score(
        &mut self,
        _: &QuantityState,
        items: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, qlm_block::PolicyError> {
        Ok(new
            .map(|i| -(items[i].level as f64) + i as f64 * 1e-3)
            .collect())
    }
}

fn graph() -> Graph {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 100_000,
        max_edges: 100_000,
        max_dense_values: 0,
    });
    g
}

fn goal(g: &mut Graph) -> usize {
    g.add_node(
        NodeKind::Goal,
        Provenance {
            mode: Mode::Observed,
            by: None,
            op: "question".into(),
        },
    )
    .unwrap()
}

fn toks(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

#[test]
fn the_graph_read_equals_the_derivation_set() {
    let f = fixture();
    let lex = lexicon(&f);
    let mut cases = 0;
    for c in f["derive"].as_array().unwrap() {
        let st =
            qlm_block::transitional::quantity_state(&strs(&c["tokens"]), &lex, &alu()).unwrap();
        let mut g = graph();
        let t = QuantityTypes::intern(&mut g);
        let recs = write_records(&st, &mut g, &t).unwrap();
        let q = goal(&mut g);
        let (d, nodes) = derive_on_graph(
            &st,
            &mut ByLevel,
            &config(4, 2),
            &alu(),
            &mut g,
            &t,
            &recs,
            q,
        )
        .unwrap();
        assert_eq!(answer_values(&g, q, &t), d.values(), "{}", c["text"]);
        assert_eq!(nodes.len(), d.items.len());
        // Every derived item is a Result node whose value and operands are on the graph.
        for (item, &n) in d.items.iter().zip(&nodes) {
            assert_eq!(g.attr(n, t.value), Some(&item.value));
            if item.op.is_some() {
                assert_eq!(g.kind(n), Some(NodeKind::Result));
                assert_eq!(g.provenance(n).unwrap().mode, Mode::Supplied);
                let src: Vec<usize> = g.edges(n, t.derived_from).iter().map(|e| e.dst).collect();
                let want: Vec<usize> = (item.operands.iter())
                    .map(|o| match *o {
                        Operand::Record(i) => recs[i],
                        Operand::Derived(i) => nodes[i],
                    })
                    .collect();
                assert_eq!(src, want);
            }
        }
        cases += 1;
    }
    assert!(cases > 0);
}

#[test]
fn a_later_derivation_consumes_an_earlier_result_node() {
    let lex = lexicon(&fixture());
    let st =
        qlm_block::transitional::quantity_state(&toks("2 and 3 and 4 ."), &lex, &alu()).unwrap();
    let mut g = graph();
    let t = QuantityTypes::intern(&mut g);
    let recs = write_records(&st, &mut g, &t).unwrap();
    let q = goal(&mut g);
    let (d, nodes) = derive_on_graph(
        &st,
        &mut ByLevel,
        &config(100, 2),
        &alu(),
        &mut g,
        &t,
        &recs,
        q,
    )
    .unwrap();
    // (2 + 3) * 4: the level-2 Result node reads the level-1 Result node for 5 through the graph.
    let top = (d.items.iter().position(|x| {
        x.level == 2
            && x.value == Value::int(20)
            && x.op.as_ref().and_then(Transform::alu) == Some(AluOp::Mul)
            && matches!(x.operands[0], Operand::Derived(_))
    }))
    .expect("(2 + 3) * 4 is derived");
    let Operand::Derived(inner) = d.items[top].operands[0] else {
        unreachable!()
    };
    assert_eq!(g.attr(nodes[inner], t.value), Some(&Value::int(5)));
    assert_eq!(g.kind(nodes[inner]), Some(NodeKind::Result));
    assert!(Back {
        rel: t.derived_from
    }
    .address(&mut g, nodes[inner])
    .unwrap()
    .iter()
    .any(|&(n, _)| n == nodes[top]));
    // Results are addressable by their exact value.
    let fives = HasValue {
        k: t.value,
        value: Value::int(5),
    }
    .address(&mut g, q)
    .unwrap();
    assert!(fives.iter().any(|&(n, _)| n == nodes[inner]));
}

/// MID-CURRICULUM-001's acquired arithmetic.add, as promoted (the library export's form).
fn acquired_add() -> qlm_program::graph::Operation {
    let v = serde_json::json!({"frame": {"data": 4, "constants": [0, 1]},
        "nodes": [["ADD", 0, 1, 2, 4, 4, [1, 1, 1]]], "operations": [],
        "interface": {"inputs": [1, 2], "output": 0, "memory": "none",
                      "steps": {"base": 6, "per_unit": 4, "max": 16384}}});
    qlm_synth::json::operation_from_json(&v).unwrap()
}

fn add_capability() -> Invocable {
    let mut lib = Library::new();
    let id = lib.insert(&acquired_add()).unwrap();
    Invocable {
        id,
        name: "arithmetic.add".into(),
        op: lib.get(id).unwrap(),
        domain: Domain::NonNegativeIntegers,
        work: 100_000,
        store_bits: 1 << 16,
        contract: None,
    }
}

#[test]
fn an_acquired_capability_is_a_transformation_with_its_identity() {
    let lex = lexicon(&fixture());
    let st = qlm_block::transitional::quantity_state(&toks("7 and 12 ."), &lex, &alu()).unwrap();
    let cap = add_capability();
    let mut only_alu = config(4, 1);
    only_alu.ops = vec![AluOp::Add];
    let mut only_cap = config(4, 1);
    only_cap.ops = Vec::new();
    only_cap.capabilities = vec![cap.clone()];
    let a = derive(&st, &mut ByLevel, &only_alu, &alu()).unwrap();
    let c = derive(&st, &mut ByLevel, &only_cap, &alu()).unwrap();
    // The acquired add derives what the supplied add derives, item for item.
    let vals =
        |d: &qlm_block::Derivations| d.items.iter().map(|x| x.value.clone()).collect::<Vec<_>>();
    assert_eq!(vals(&a), vals(&c));
    assert_eq!(a.values(), c.values());
    let mut g = graph();
    let t = QuantityTypes::intern(&mut g);
    let recs = write_records(&st, &mut g, &t).unwrap();
    let q = goal(&mut g);
    let (on_graph, nodes) =
        derive_on_graph(&st, &mut ByLevel, &only_cap, &alu(), &mut g, &t, &recs, q).unwrap();
    assert_eq!(on_graph, c, "the on-graph derivation is the derivation");
    let derived: Vec<usize> = (0..c.items.len())
        .filter(|&i| c.items[i].op.is_some())
        .collect();
    assert_eq!(derived.len(), 2);
    for i in derived {
        let p = g.provenance(nodes[i]).unwrap();
        assert_eq!(p.mode, Mode::Acquired);
        assert_eq!(p.by, Some(ModelRef(cap.id.bytes())));
        assert_eq!(p.op, "arithmetic.add");
        assert_eq!(g.attr(nodes[i], t.value), Some(&Value::int(19)));
    }
    // Both orders, and ALU then capability when both are offered (enumeration order).
    let mut both = config(4, 1);
    both.ops = vec![AluOp::Add];
    both.capabilities = vec![cap];
    let b = derive(&st, &mut ByLevel, &both, &alu()).unwrap();
    let names: Vec<String> = (b
        .items
        .iter()
        .filter_map(|x| x.op.as_ref().map(Transform::name)))
    .collect();
    assert_eq!(names, ["ADD", "arithmetic.add", "ADD", "arithmetic.add"]);
}

#[test]
fn a_capability_is_refused_outside_its_domain() {
    let cap = add_capability();
    let alu = alu();
    assert_eq!(
        cap.apply(&[Value::int(3), Value::int(4)], &alu).0,
        Some(Value::int(7))
    );
    assert_eq!(cap.apply(&[Value::int(-3), Value::int(4)], &alu).0, None);
    assert_eq!(
        cap.apply(&[Value::ratio(1, 2).unwrap(), Value::int(4)], &alu)
            .0,
        None
    );
    // A work bound too small to finish is a refusal for a bound, not a value.
    let mut tight = cap.clone();
    tight.work = 0;
    assert_eq!(
        tight.apply(&[Value::int(3), Value::int(4)], &alu),
        (None, true)
    );
    // A capability that is not binary is refused by the configuration check.
    let mut cfg = config(4, 1);
    let mut unary = cap;
    unary.op.inputs.pop();
    cfg.capabilities = vec![unary];
    assert!(cfg.check().is_err());
}

#[test]
fn typed_writes_respect_the_budgets() {
    let lex = lexicon(&fixture());
    let st =
        qlm_block::transitional::quantity_state(&toks("2 and 3 and 4 ."), &lex, &alu()).unwrap();
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    let t = QuantityTypes::intern(&mut g);
    assert!(write_records(&st, &mut g, &t).is_err()); // no budgets set
    g.set_state_budgets(StateBudgets {
        max_nodes: 2,
        max_edges: 4,
        max_dense_values: 0,
    });
    let before = g.len();
    // three records, two nodes allowed: the one list is refused whole, so not even the first is written
    assert_eq!(
        write_records(&st, &mut g, &t),
        Err(qlm_block::cycle::WriteRefusal::Budget("max_nodes"))
    );
    assert_eq!(g.len(), before, "a refused list writes nothing");
}

#[test]
fn derivation_on_a_callers_graph_equals_derive_on_its_own_graph() {
    let f = fixture();
    let lex = lexicon(&f);
    for c in f["derive"].as_array().unwrap() {
        let st =
            qlm_block::transitional::quantity_state(&strs(&c["tokens"]), &lex, &alu()).unwrap();
        let want = derive(&st, &mut ByLevel, &config(4, 2), &alu()).unwrap();
        let mut g = graph();
        let t = QuantityTypes::intern(&mut g);
        let recs = write_records(&st, &mut g, &t).unwrap();
        let q = goal(&mut g);
        let (got, nodes) = derive_on_graph(
            &st,
            &mut ByLevel,
            &config(4, 2),
            &alu(),
            &mut g,
            &t,
            &recs,
            q,
        )
        .unwrap();
        assert_eq!(got, want, "{}", c["text"]);
        assert_eq!(nodes.len(), want.items.len());
        assert_eq!(answer_values(&g, q, &t), want.values());
    }
}

/// The graph is the substrate: a quantity corrected on the graph (here 3 → 30, as a later
/// transformation or a binding might) is what every transformation consumes, at every level.
#[test]
fn transformations_consume_the_graph_state() {
    let lex = lexicon(&fixture());
    let st =
        qlm_block::transitional::quantity_state(&toks("2 and 3 and 4 ."), &lex, &alu()).unwrap();
    let mut g = graph();
    let t = QuantityTypes::intern(&mut g);
    let recs = write_records(&st, &mut g, &t).unwrap();
    g.set_attr(recs[1], t.value, Value::int(30)).unwrap();
    let q = goal(&mut g);
    let mut cfg = config(100, 2);
    cfg.ops = vec![AluOp::Add];
    let (d, nodes) =
        derive_on_graph(&st, &mut ByLevel, &cfg, &alu(), &mut g, &t, &recs, q).unwrap();
    let vals: Vec<Value> = d.items.iter().map(|x| x.value.clone()).collect();
    assert!(vals.contains(&Value::int(32))); // 2 + 30, level 1
    assert!(vals.contains(&Value::int(36))); // (2 + 30) + 4, level 2 from the level-1 node
    assert!(!vals.contains(&Value::int(5))); // the parsed 3 is not used
    let from_the_state = derive(&st, &mut ByLevel, &cfg, &alu()).unwrap();
    assert!(from_the_state
        .items
        .iter()
        .any(|x| x.value == Value::int(5)));
    // Every derived value on the graph is the node's attribute.
    for (x, &n) in d.items.iter().zip(&nodes) {
        assert_eq!(g.attr(n, t.value), Some(&x.value));
    }
}

/// Expression and commitment are independent. A said Token can express a Result of any status (committed,
/// candidate, rejected) and its status does not move: saying promotes nothing and demotes nothing. With no
/// supporting Result, the saying still records what was said and the Goal it responds to. Commitment is the
/// selector's alone, and reaches the Results a committed one was derived from.
#[test]
fn expression_and_commitment_are_independent() {
    let mut g = graph();
    let t = QuantityTypes::intern(&mut g);
    let goal = goal(&mut g);
    let result = |g: &mut Graph| {
        let prov = Provenance {
            mode: Mode::Verified,
            by: None,
            op: "add".into(),
        };
        g.add_node(NodeKind::Result, prov).unwrap()
    };
    let (operand, chosen, candidate, rejected) = (
        result(&mut g),
        result(&mut g),
        result(&mut g),
        result(&mut g),
    );
    g.add_edge(chosen, t.derived_from, operand, 1.0).unwrap();
    let commit = qlm_block::cycle::selection::commit(&g, goal, chosen);
    apply_writes(&mut g, None, &commit).unwrap();
    reject_result(&mut g, rejected, &t).unwrap();
    let status =
        |g: &Graph| [operand, chosen, candidate, rejected].map(|n| result_status(g, n, &t));
    let before = status(&g);
    assert_eq!(
        before,
        [(true, false), (true, false), (false, false), (false, true)]
    );
    for _ in 0..3 {
        g.add(7);
    }
    let said = g.token_nodes().to_vec();
    let v = Value::Int(7.into());
    // one saying supported by three Results of three statuses: each is linked with its own weight, none moves
    let support = [(chosen, 0.5), (candidate, 0.25), (rejected, 0.125)];
    // a saying is a list of writes, applied by the one routine
    let say = |g: &mut Graph, at: usize, support: &[(usize, f64)]| -> Result<(), String> {
        let list = said_writes(g, Place::Node(at), 1, v.clone(), goal, support)
            .map_err(|e| format!("{e:?}"))?;
        apply_writes(g, None, &list)
            .map(|_| ())
            .map_err(|e| e.to_string())
    };
    say(&mut g, said[0], &support).unwrap();
    assert_eq!(status(&g), before);
    let out = g.edges(said[0], t.expresses);
    assert_eq!(
        out.iter().map(|e| (e.dst, e.weight)).collect::<Vec<_>>(),
        support
    );
    assert_eq!(g.edges(said[0], t.responds_to)[0].dst, goal);
    // no supporting Result: what was said and what it responds to are recorded, and nothing is invented
    let results = g.nodes_of(NodeKind::Result).len();
    say(&mut g, said[1], &[]).unwrap();
    assert_eq!(g.attr(said[1], t.said_value), Some(&v));
    assert!(g.edges(said[1], t.expresses).is_empty());
    assert_eq!(g.edges(said[1], t.responds_to).len(), 1);
    assert_eq!(g.nodes_of(NodeKind::Result).len(), results);
    assert_eq!(status(&g), before);
    // a saying expresses Results only, and runs from a Token to a Goal: refused with nothing written
    assert!(say(&mut g, said[2], &[(goal, 1.0)]).is_err());
    assert!(say(&mut g, chosen, &[]).is_err());
    assert_eq!(g.attr(said[2], t.said_value), None);
}

#[test]
fn acquired_offer_changes_follow_the_search_and_the_reported_transform() {
    let lex = lexicon(&fixture());
    let st = qlm_block::transitional::quantity_state(&toks("7 and 12 ."), &lex, &alu()).unwrap();
    let mut cfg = config(4, 1);
    cfg.ops.clear();
    let cap = add_capability();
    cfg.capabilities = vec![cap.clone()];
    let evaluate = |cfg: &_| derive(&st, &mut ByLevel, cfg, &alu()).unwrap();
    let reference = evaluate(&cfg);
    let mut altered = cap.clone();
    altered.name = "renamed".into();
    for variant in ["store", "work", "name", "domain", "layout"] {
        let mut c = cap.clone();
        match variant {
            "name" => c = altered.clone(),
            "work" => c.work = 0,
            "store" => c.store_bits = 1,
            "domain" => c.domain = Domain::Any,
            "layout" => c.op.constants.push(Value::int(1)),
            _ => unreachable!(),
        }
        c.check().unwrap();
        cfg.capabilities = vec![c];
        let changed = evaluate(&cfg);
        if matches!(variant, "work" | "store") {
            assert!(changed.items.len() < reference.items.len());
        }
        assert_ne!(reference.search, changed.search, "{variant}");
    }
    cfg.capabilities = vec![cap.clone(), altered];
    let forward = evaluate(&cfg);
    let names = |d: &qlm_block::Derivations| {
        d.items
            .iter()
            .filter_map(|i| i.op.as_ref().map(Transform::name))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        names(&forward),
        ["arithmetic.add", "renamed", "arithmetic.add", "renamed"]
    );
    cfg.capabilities.reverse();
    let reverse = evaluate(&cfg);
    assert_ne!(forward.search, reverse.search);
    assert_eq!(
        names(&reverse),
        ["renamed", "arithmetic.add", "renamed", "arithmetic.add"]
    );
    cfg.capabilities = vec![cap];
    assert_eq!(reference, evaluate(&cfg));
}

#[test]
fn direct_invocation_cannot_append_another_distribution_to_a_numeric_read() {
    use qlm_block::invoke::{invoke_step, operands, BindTable, Bindings, InvokeConfig};
    let st =
        qlm_block::transitional::quantity_state(&toks("7 and 12 ."), &lexicon(&fixture()), &alu())
            .unwrap();
    let mut g = graph();
    let t = QuantityTypes::intern(&mut g);
    let recs = write_records(&st, &mut g, &t).unwrap();
    let ops = operands(&g, &t, &|_| vec![]).unwrap();
    let q = goal(&mut g);
    let mut cfg = config(4, 1);
    cfg.ops.clear();
    cfg.capabilities = vec![add_capability()];
    let (d, _) = derive_on_graph(&st, &mut ByLevel, &cfg, &alu(), &mut g, &t, &recs, q).unwrap();
    let invoke = |g: &mut Graph, node, write| {
        let call = InvokeConfig {
            top_caps: 1,
            max_operands: 16,
            max_bindings: 256,
            bindings: Bindings::Distinct,
            require: None,
            write,
        };
        invoke_step(
            g,
            &t,
            node,
            &cfg.capabilities,
            &[0.],
            &BindTable::new(0.5).unwrap(),
            &ops,
            &call,
            &alu(),
        )
    };
    let before = (g.len(), g.edges(q, t.candidate).len());
    assert_eq!(invoke(&mut g, q, false).unwrap().len(), 2);
    assert!(invoke(&mut g, q, true).is_err());
    assert_eq!((g.len(), g.edges(q, t.candidate).len()), before);
    assert_eq!(answer_values(&g, q, &t), d.values());
    let direct = goal(&mut g);
    assert_eq!(invoke(&mut g, direct, true).unwrap().len(), 2);
    assert!(derive_on_graph(&st, &mut ByLevel, &cfg, &alu(), &mut g, &t, &recs, direct).is_err());
}
