//! Offer, executable and retained execution are different identities.
mod cycle_support;
use cycle_support::*;
use qlm_alu::Value;
use qlm_block::state::{Graph, NodeKind};
use qlm_block::{
    cycle::*,
    invoke::{invoke_step, operands, BindTable, Bindings, Invocable, InvokeConfig},
    Domain,
};
use qlm_program::contract::{Contract, Contracts, Input, Limits, Plan, Type};
use std::sync::Arc;

fn accept(_: &Graph, _: &CycleTypes, _: &[usize], _: &Partial) -> Verdict {
    Verdict::Accept
}
struct All;
impl Scorer for All {
    fn when(&self) -> StepScore {
        StepScore::Executed
    }
    fn score(&self, _: &Graph, _: &CycleTypes, w: Scored<'_>) -> Result<Vec<f64>, ScorerError> {
        let Scored::Executed { children } = w else {
            panic!("expected results")
        };
        Ok(vec![0.; children.len()])
    }
    fn identity(&self) -> qlm_block::PolicyIdentity {
        qlm_block::PolicyIdentity::Caller
    }
}
fn search(g: &mut Graph, t: &CycleTypes, inputs: &[usize], offers: &[Invocable]) -> CycleOutcome {
    let mut cfg = config(1, 32, Bindings::Distinct);
    cfg.search = Search::EXHAUSTIVE;
    cfg.max_rejected_nodes = 0;
    let tr = InvokeTransform {
        caps: offers,
        alu: &alu(),
        binding: Binding::Exhaustive {
            bound: None,
            scorer: &All,
        },
    };
    run_cycle(g, t, None, inputs, &[], &[&tr], &accept, &cfg, None).unwrap()
}
fn commit(g: &mut Graph, out: &CycleOutcome) -> Vec<usize> {
    let flag = g.types.id(selection::names::COMMITTED);
    out.chains
        .iter()
        .map(|ch| {
            let n = last(ch);
            g.set_attr(n, flag, Value::Bool(true)).unwrap();
            n
        })
        .collect()
}
#[test]
fn counted_carries_the_addressed_offer_through_application() {
    for variant in ["name", "work", "domain", "store", "frame", "identical"] {
        for reverse in [false, true] {
            let (mut g, t) = graph();
            let inputs = [quantity(&mut g, &t, -2), quantity(&mut g, &t, 7)];
            let mut offers = caps(&["arithmetic.add", "arithmetic.add"]);
            for c in &mut offers {
                c.name = "selected".into();
                c.domain = Domain::Any;
            }
            match variant {
                "name" => offers[0].name = "masked".into(),
                "domain" => offers[0].domain = Domain::NonNegativeIntegers,
                "work" => offers[0].work = 0,
                "store" => offers[0].store_bits = 1,
                "frame" => {
                    offers[0]
                        .op
                        .constants
                        .extend(vec![Value::int(987654321); 200]);
                    for c in &mut offers {
                        c.store_bits = 4096;
                        c.check().unwrap();
                    }
                    let args = [Value::int(-2), Value::int(7)];
                    assert!(offers[0].apply_counted(&args, &alu()).0.is_none());
                    assert!(offers[1].apply_counted(&args, &alu()).0.is_some());
                }
                "identical" => (),
                _ => unreachable!(),
            }
            let mut scores = vec![f64::NEG_INFINITY, 0.];
            if reverse {
                offers.reverse();
                scores.reverse();
            }
            let bind = BindTable::new(0.5).unwrap();
            let mut other = g.clone();
            let args = operands(&g, &t.quantity, &|_| vec![]).unwrap();
            let goal = other.add_node(NodeKind::Goal, observed()).unwrap();
            let cfg = InvokeConfig {
                top_caps: 8,
                max_operands: 16,
                max_bindings: 256,
                bindings: Bindings::Distinct,
                require: None,
                write: true,
            };
            let writer = invoke_step(
                &mut other,
                &t.quantity,
                goal,
                &offers,
                &scores,
                &bind,
                &args,
                &cfg,
                &alu(),
            )
            .unwrap();
            let address = by_depth(vec![scores]);
            let tr = InvokeTransform {
                caps: &offers,
                alu: &alu(),
                binding: Binding::Counted {
                    address: &address,
                    bind: &bind,
                    extra: None,
                },
            };
            let run = run_cycle(
                &mut g,
                &t,
                None,
                &inputs,
                &[],
                &[&tr],
                &accept,
                &config(1, 32, Bindings::Distinct),
                None,
            )
            .unwrap();
            assert_eq!(
                (run.chains.len(), writer.len()),
                (2, 2),
                "{variant}/{reverse}"
            );
            for ch in &run.chains {
                let n = last(ch);
                let w = writer
                    .iter()
                    .find(|w| w.operands == derived_from(&g, &t, n))
                    .unwrap();
                assert_eq!(g.provenance(n), other.provenance(w.node.unwrap()));
                assert_eq!(g.provenance(n).unwrap().op, "selected");
                assert_eq!(g.attr(n, t.quantity.value), Some(&w.value));
                assert_eq!(value(&g, &t, n), Some(5));
            }
        }
    }
}

#[test]
fn exhaustive_considers_each_domain_and_rechecks_held_arguments() {
    let mut cs = caps(&["arithmetic.add", "arithmetic.add"]);
    cs[1].domain = Domain::Any;
    for _ in 0..2 {
        let (mut g, t) = graph();
        let ins = [quantity(&mut g, &t, -2), quantity(&mut g, &t, 7)];
        let accepted = search(&mut g, &t, &ins, &cs);
        assert_eq!(accepted.chains.len(), 2);
        assert_eq!(accepted.refused_by_kind, [2, 0, 0]);
        commit(&mut g, &accepted);
        let before = fingerprint(&g);
        let strict = cs
            .iter()
            .find(|c| c.domain == Domain::NonNegativeIntegers)
            .unwrap();
        let next = search(&mut g, &t, &ins, std::slice::from_ref(strict));
        assert!(next.chains.is_empty());
        assert_eq!(next.refused_by_kind, [2, 0, 0]);
        assert_eq!(fingerprint(&g), before);
        cs.reverse()
    }
}

fn checked_multiply() -> Invocable {
    let mut c = caps(&["arithmetic.multiply"]).pop().unwrap();
    let records: serde_json::Value = serde_json::from_str(include_str!(
        "../../qlm-program/tests/fixtures/execution-contracts-v1.json"
    ))
    .unwrap();
    let entry = records["records"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["name"] == "multiply")
        .unwrap();
    let mut contracts = Contracts::new();
    let id = contracts
        .insert(qlm_program::contract::json::contract(&entry["contract"], 256).unwrap())
        .unwrap();
    c.contract = Some(Arc::new(Plan::new(&contracts, id, &c.op).unwrap()));
    c
}
#[test]
fn checked_multiply_reuses_only_its_own_valid_executions() {
    let checked = checked_multiply();
    let mut raw = checked.clone();
    raw.contract = None;
    for x in [200, 201] {
        let (mut g, t) = graph();
        let inputs = [quantity(&mut g, &t, x), quantity(&mut g, &t, 2)];
        let prior = search(&mut g, &t, &inputs, std::slice::from_ref(&raw));
        let old = commit(&mut g, &prior);
        assert_eq!(old.len(), 2);
        let checked = std::slice::from_ref(&checked);
        let out = search(&mut g, &t, &inputs, checked);
        if x == 201 {
            assert_eq!(out.refused_by_kind, [2, 0, 0]);
            assert!(out.chains.is_empty());
        } else {
            assert!(out.work_by_kind[0] > 0);
            let current = commit(&mut g, &out);
            assert_eq!(current.len(), 2);
            assert!(current.iter().all(|n| !old.contains(n)));
            let reused = search(&mut g, &t, &inputs, checked);
            assert_eq!(reused.work_by_kind, [0; 3]);
            assert_eq!(reused.chains.iter().map(last).collect::<Vec<_>>(), current);
            g.set_attr(inputs[0], t.quantity.value, Value::int(199))
                .unwrap();
            let edited = search(&mut g, &t, &inputs, checked);
            assert_eq!(edited.chains.len(), 2);
            assert!(edited
                .chains
                .iter()
                .all(|ch| value(&g, &t, last(ch)) == Some(398)));
        }
        for n in old {
            assert_eq!(value(&g, &t, n), Some(2 * x));
        }
    }
}
fn nested(limit: i64) -> Invocable {
    let mut c = caps(&["program.josephus"]).pop().unwrap();
    let contract = |op: &qlm_program::graph::Operation, hi: i64| Contract {
        program: qlm_program::capability::id(op).unwrap(),
        inputs: vec![
            Input {
                kind: Type::Integer,
                min: 0.into(),
                max: hi.into()
            };
            op.inputs.len()
        ],
        outputs: vec![Type::Integer; op.outputs.len()],
        limits: Limits {
            total_steps: 65536,
            result_bits: 4096,
            work_bits: 8192,
            store_bits: 65536,
        },
        calls: Default::default(),
    };
    let mut all = Contracts::new();
    let mut top = contract(&c.op, 200);
    for op in &c.op.graph.operations {
        let child = contract(op, limit);
        top.calls.insert(child.program, all.insert(child).unwrap());
    }
    let id = all.insert(top).unwrap();
    c.contract = Some(Arc::new(Plan::new(&all, id, &c.op).unwrap()));
    c
}
#[test]
fn nested_admission_cannot_be_bypassed_by_retention_or_a_forged_plan() {
    let loose = nested(200);
    let strict = nested(0);
    let (mut g, t) = graph();
    let inputs = [quantity(&mut g, &t, 5), quantity(&mut g, &t, 3)];
    let prior = search(&mut g, &t, &inputs, std::slice::from_ref(&loose));
    assert_eq!(commit(&mut g, &prior).len(), 2);
    let changed = search(&mut g, &t, &inputs, std::slice::from_ref(&strict));
    assert!(changed.chains.is_empty());
    assert_eq!(changed.refused_by_kind, [2, 0, 0]);
    let mut forged = strict.clone();
    Arc::make_mut(forged.contract.as_mut().unwrap()).nested =
        loose.contract.unwrap().nested.clone();
    assert!(matches!(
        forged.check(),
        Err(DefinitionError::ForeignContract { .. })
    ));
    let mut altered = strict;
    Arc::make_mut(altered.contract.as_mut().unwrap()).nested[0]
        .contract
        .inputs[0]
        .max = 200.into();
    assert!(matches!(
        altered.check(),
        Err(DefinitionError::ForeignContract { .. })
    ));
}

#[test]
fn definitions_are_checked_before_scoring_and_application() {
    let mut cs = caps(&["arithmetic.add", "arithmetic.multiply", "graph.successor"]);
    let a = alu();
    let (mut g, t) = graph();
    let at = Partial {
        inputs: vec![quantity(&mut g, &t, 2), quantity(&mut g, &t, 7)],
        constants: vec![],
        initial: vec![None; 2],
        steps: vec![],
        log_score: 0.,
    };
    let b = config(1, 8, Bindings::Distinct).step;
    let snapshot = fingerprint(&g);
    let tr = InvokeTransform {
        caps: &cs[..1],
        binding: Binding::Exhaustive {
            bound: None,
            scorer: &All,
        },
        alu: &a,
    };
    let proposal = tr
        .propose(&g, &t, &at, &b, 100)
        .unwrap()
        .proposals
        .remove(0);
    let address = |_: &Graph, _: &Partial| -> Result<Vec<f64>, String> {
        panic!("malformed offer reached scoring")
    };
    let bind = BindTable::new(0.5).unwrap();
    let wrong = cs[1].id;
    let mut other = cs[0].clone();
    other.op = cs[1].op.clone(); // same reported id and metadata, different body
    cs[0].id = wrong;
    for op in [&cs[0], &cs[2], &other] {
        let expected = op.check().unwrap_err();
        for binding in [
            Binding::Counted {
                address: &address,
                bind: &bind,
                extra: None,
            },
            Binding::Exhaustive {
                bound: None,
                scorer: &All,
            },
        ] {
            let tr = InvokeTransform {
                caps: std::slice::from_ref(op),
                binding,
                alu: &a,
            };
            assert_eq!(
                tr.propose(&g, &t, &at, &b, 100).unwrap_err(),
                TransformError::Definition(expected.clone())
            );
            assert_eq!(
                tr.apply(&mut g, &t, &at, &proposal, &b, 100)
                    .unwrap_err()
                    .work,
                0
            );
            assert_eq!(fingerprint(&g), snapshot);
        }
    }
    let mut changed = caps(&["arithmetic.add"]);
    changed[0].work += 1;
    let tr = InvokeTransform {
        caps: &changed,
        binding: Binding::Exhaustive {
            bound: None,
            scorer: &All,
        },
        alu: &a,
    };
    assert_eq!(
        tr.apply(&mut g, &t, &at, &proposal, &b, 100)
            .unwrap_err()
            .work,
        0
    );
    assert_eq!(fingerprint(&g), snapshot);
}

#[path = "cases/invoke_witness.rs"]
mod witness;
