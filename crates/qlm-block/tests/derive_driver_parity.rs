//! T1.2c-a parity: the numeric read's derivations on the one cycle driver (quantity::graph::derive_on_graph) against
//! the Builder (derive_on_graph_builder), both present for this commit only. Over a grid of depths, beams, operation
//! lists (supplied, an acquired capability, both), result bounds and ALU limits (bit-limit refusals included), on
//! fresh graphs: the same items in the same order, scores and probabilities bit for bit, the same refused count, the
//! same calls to the policy, and the same graph (each node's kind, provenance, value, level, operand edges, and the
//! goal's candidate weights bit for bit).

mod common;

use common::quantity::*;
use qlm_alu::{Alu, AluOp, Limits, Value};
use qlm_block::invoke::Invocable;
use qlm_block::quantity::graph::{
    derive_on_graph, derive_on_graph_builder, write_records, QuantityOp, QuantityTypes,
};
use qlm_block::{Derivation, DerivationPolicy, Derivations, DeriveConfig, Domain, QuantityState};
use qlm_program::capability::Library;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind, Predict, StateBudgets};
use std::ops::Range;

/// A policy that sees every field of every item it scores and logs each call: two paths that call it differently, or
/// give it different items, score differently.
#[derive(Default)]
struct Probe {
    calls: Vec<(usize, Range<usize>)>,
}

impl DerivationPolicy for Probe {
    fn score(
        &mut self,
        _: &QuantityState,
        items: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, String> {
        self.calls.push((items.len(), new.clone()));
        Ok(new
            .map(|i| {
                let d = &items[i];
                let v = f64_of(&d.value);
                let op = d.op.as_ref().map_or(0, |o| o.name().len());
                let ops: usize = (d.operands.iter())
                    .map(|o| match o {
                        qlm_block::Operand::Record(r) => 1 + r,
                        qlm_block::Operand::Derived(j) => 100 + j,
                    })
                    .sum();
                // coarse on purpose: ties exercise the stable order of the beam
                ((v.abs() % 7.0).floor() * 0.1 + d.level as f64 * 0.3 - d.used.len() as f64 * 0.05
                    + op as f64 * 0.01
                    + d.last_sentence as f64 * 0.02
                    + (ops % 3) as f64 * 0.001)
                    .max(-50.0)
            })
            .collect())
    }
}

fn acquired_add() -> Invocable {
    let v = serde_json::json!({"frame": {"data": 4, "constants": [0, 1]},
        "nodes": [["ADD", 0, 1, 2, 4, 4, [1, 1, 1]]], "operations": [],
        "interface": {"inputs": [1, 2], "output": 0, "memory": "none",
                      "steps": {"base": 6, "per_unit": 4, "max": 16384}}});
    let op = qlm_synth::json::operation_from_json(&v).unwrap();
    let mut lib = Library::new();
    let id = lib.insert(&op).unwrap();
    Invocable {
        id,
        name: "arithmetic.add".into(),
        op: lib.get(id).unwrap(),
        // negatives are outside its domain: refusals that are not counted
        domain: Domain::NonNegativeIntegers,
        work: 100_000,
        store_bits: 1 << 16,
        contract: None,
    }
}

fn toks(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

type Run = (
    Derivations,
    Vec<NodeId>,
    Graph,
    Vec<(usize, Range<usize>)>,
    QuantityTypes,
);

fn run(st: &QuantityState, cfg: &DeriveConfig, alu: &Alu, builder: bool) -> Result<Run, String> {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: usize::MAX,
        max_edges: usize::MAX,
        max_dense_values: 0,
    });
    let t = QuantityTypes::intern(&mut g);
    let records = write_records(st, &mut g, &t).map_err(|e| format!("{e:?}"))?;
    let goal = (g.add_node(NodeKind::Goal, QuantityOp::Question.observed()))
        .map_err(|e| format!("{e:?}"))?;
    let mut p = Probe::default();
    let (d, nodes) = match builder {
        true => derive_on_graph_builder(st, &mut p, cfg, alu, &mut g, &t, &records, goal)?,
        false => derive_on_graph(st, &mut p, cfg, alu, &mut g, &t, &records, goal)?,
    };
    Ok((d, nodes, g, p.calls, t))
}

/// Everything a node carries that the read writes, as comparable text (weights as bits).
fn describe(g: &Graph, t: &QuantityTypes, n: NodeId) -> String {
    let edges = |rel| {
        (g.edges(n, rel).iter())
            .map(|e| format!("{}:{:x}", e.dst, e.weight.to_bits()))
            .collect::<Vec<_>>()
            .join(",")
    };
    format!(
        "{n} {:?} {:?} v={:?} l={:?} from=[{}] cand=[{}]",
        g.kind(n),
        g.provenance(n),
        g.attr(n, t.value),
        g.attr(n, t.level),
        edges(t.derived_from),
        edges(t.candidate),
    )
}

fn check(text: &str, cfg: &DeriveConfig, alu: &Alu, what: &str) -> usize {
    let lex = lexicon(&fixture());
    let st = QuantityState::read(&toks(text), &lex, alu).unwrap();
    let b = run(&st, cfg, alu, true);
    let c = run(&st, cfg, alu, false);
    let (b, c) = match (b, c) {
        (Ok(b), Ok(c)) => (b, c),
        (Err(x), Err(y)) => {
            assert_eq!(x, y, "{what}: both refused, alike");
            return 0;
        }
        (b, c) => panic!("{what}: builder {:?} driver {:?}", b.err(), c.err()),
    };
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(b.0.items, c.0.items, "{what}: items");
    assert_eq!(bits(&b.0.scores), bits(&c.0.scores), "{what}: scores");
    assert_eq!(bits(&b.0.probs), bits(&c.0.probs), "{what}: probabilities");
    // One refusal rule (T1.2c-a): an application a caller's bound refused counts, the ALU's result or work bits
    // included, for supplied and acquired operations alike. The Builder counted an acquired capability's refusal only
    // when its step bound stopped it, so with acquired capabilities the driver may count more, never fewer.
    match cfg.capabilities.is_empty() {
        true => assert_eq!(b.0.refused, c.0.refused, "{what}: refused"),
        false => assert!(c.0.refused >= b.0.refused, "{what}: refused {} < {}", c.0.refused, b.0.refused),
    }
    assert_eq!(b.1, c.1, "{what}: item nodes");
    assert_eq!(b.3, c.3, "{what}: policy calls");
    assert_eq!(b.2.len(), c.2.len(), "{what}: graph size");
    for n in 0..b.2.len() {
        assert_eq!(
            describe(&b.2, &b.4, n),
            describe(&c.2, &c.4, n),
            "{what}: node {n}"
        );
    }
    b.0.items.len()
}

#[test]
fn the_driver_derives_what_the_builder_derived() {
    let texts = [
        "7 apples and 12 pears . she buys 3 more and gives 2 away . how many now ?",
        "a box holds 40 . there are 5 boxes and 9 left . 6 are eaten . how many ?",
        "he had 1000000 and 999999 and 3 .",
    ];
    let normal = alu();
    let tight = Alu::new(Limits::bounded(12, 40));
    let cap = acquired_add();
    let mut total = 0;
    for text in texts {
        for depth in 0..=3 {
            for beam in 0..=3 {
                for (ops, caps) in [
                    (vec![AluOp::Add, AluOp::Sub, AluOp::Mul, AluOp::Div], vec![]),
                    (vec![], vec![cap.clone()]),
                    (vec![AluOp::Sub, AluOp::Mul], vec![cap.clone()]),
                ] {
                    for max_abs in [Some(Value::int(1_000_000_000)), Some(Value::int(50)), None] {
                        for (an, a) in [("normal", &normal), ("tight", &tight)] {
                            let mut cfg = config(beam, depth);
                            cfg.ops = ops.clone();
                            cfg.capabilities = caps.clone();
                            cfg.max_abs = max_abs.clone();
                            let what = format!(
                                "{text:?} depth {depth} beam {beam} ops {} caps {} bound {max_abs:?} alu {an}",
                                ops.len(),
                                caps.len()
                            );
                            total += check(text, &cfg, a, &what);
                        }
                    }
                }
            }
        }
    }
    assert!(total > 10_000, "the grid derives something ({total} items)");
}
