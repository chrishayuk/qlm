//! The driver's exhaustive search (Search::EXHAUSTIVE) with exhaustive binding (Binding::Exhaustive): what it
//! enumerates, how the after-execution scorer is called, the beam cut over parents, the result bound, the ALU's
//! bounds as counted refusals, and the configurations the driver refuses.

mod cycle_support;

use cycle_support::*;
use qlm_alu::{AluOp, Limits};
use qlm_block::cycle::*;
use qlm_block::invoke::Invocable;
use qlm_block::quantity::supplied;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;
use std::cell::RefCell;

/// Scores each child by its value and records, per call, the children's values.
#[derive(Default)]
struct ByValue {
    calls: Vec<Vec<i64>>,
}

impl AppliedScorer for ByValue {
    fn score(
        &mut self,
        g: &Graph,
        t: &CycleTypes,
        children: &[&Partial],
    ) -> Result<Vec<f64>, String> {
        let vals: Vec<i64> = (children.iter())
            .map(|c| value(g, t, c.steps.last().unwrap().results[0]).unwrap())
            .collect();
        self.calls.push(vals.clone());
        Ok(vals.into_iter().map(|v| v as f64).collect())
    }
}

/// A scorer that always fails: its error is the cycle's.
struct Failing;

impl AppliedScorer for Failing {
    fn score(&mut self, _: &Graph, _: &CycleTypes, _: &[&Partial]) -> Result<Vec<f64>, String> {
        Err("the policy refused".into())
    }
}

fn ops(list: &[AluOp]) -> Vec<Invocable> {
    let s = supplied::set().unwrap();
    list.iter().map(|&op| s.get(op).unwrap().clone()).collect()
}

fn exhaustive(depth: usize, beam: usize) -> CycleConfig {
    let mut c = config(depth, beam, qlm_block::invoke::Bindings::Distinct);
    c.search = Search::EXHAUSTIVE;
    c.max_rejected_nodes = 0;
    c
}

fn until(depth: usize) -> impl Fn(&Graph, &CycleTypes, &[NodeId], &Partial) -> Verdict {
    move |_: &Graph, _: &CycleTypes, _: &[NodeId], at: &Partial| match at.depth() < depth {
        true => Verdict::Continue,
        false => Verdict::Accept,
    }
}

struct Run {
    out: Result<CycleOutcome, String>,
    calls: Vec<Vec<i64>>,
}

fn run(
    values: &[i64],
    caps: &[Invocable],
    bound: Option<ResultBound>,
    alu: &qlm_alu::Alu,
    cfg: &CycleConfig,
) -> Run {
    let (mut g, t) = graph();
    let inputs: Vec<NodeId> = values.iter().map(|&v| quantity(&mut g, &t, v)).collect();
    let scorer = RefCell::new(ByValue::default());
    let tr = InvokeTransform {
        caps,
        binding: Binding::Exhaustive {
            bound,
            scorer: &scorer,
        },
        alu,
    };
    let test = until(cfg.max_steps);
    let out = run_cycle(&mut g, &t, None, &inputs, &[], &[&tr], &test, cfg, None);
    Run {
        out,
        calls: scorer.into_inner().calls,
    }
}

#[test]
fn every_ordered_pair_and_operation_is_applied_and_scored_in_one_call() {
    let r = run(
        &[2, 3, 5],
        &ops(&[AluOp::Add, AluOp::Mul]),
        None,
        &alu(),
        &exhaustive(1, 1),
    );
    let out = r.out.unwrap();
    // 3 inputs: 6 ordered pairs of distinct inputs, × 2 operations, all applied (no beam over applications)
    assert_eq!(r.calls.len(), 1);
    let mut got = r.calls[0].clone();
    got.sort_unstable();
    assert_eq!(got, vec![5, 5, 6, 6, 7, 7, 8, 8, 10, 10, 15, 15]);
    assert_eq!(out.refused_by_kind, [0; 3]);
    assert_eq!(out.bound_refused_by_kind, [0; 3]);
}

#[test]
fn the_best_children_are_the_parents_and_each_is_extended_by_every_unused_input_both_ways() {
    let r = run(
        &[2, 3, 5],
        &ops(&[AluOp::Add, AluOp::Mul]),
        None,
        &alu(),
        &exhaustive(2, 2),
    );
    r.out.unwrap();
    assert_eq!(r.calls.len(), 2);
    // the two best are 3·5 and 5·3 (15); the one unused input is 2: 15+2, 2+15, 15·2, 2·15, for each parent
    let mut second = r.calls[1].clone();
    second.sort_unstable();
    assert_eq!(second, vec![17, 17, 17, 17, 30, 30, 30, 30]);
}

#[test]
fn a_beam_of_zero_applies_the_first_step_and_extends_nothing() {
    let r = run(
        &[2, 3, 5],
        &ops(&[AluOp::Add]),
        None,
        &alu(),
        &exhaustive(3, 0),
    );
    r.out.unwrap();
    assert_eq!(r.calls.len(), 1, "no parent, so no later step");
    assert_eq!(r.calls[0].len(), 6);
}

#[test]
fn a_result_bound_refuses_from_its_depth_only() {
    let bound = |from_depth| {
        Some(ResultBound {
            max_abs: qlm_alu::Value::int(10),
            from_depth,
        })
    };
    let caps = ops(&[AluOp::Add, AluOp::Mul]);
    // from depth 1 (the first step): the two 15s are refused, and the bound is not the ALU's (not counted as Bound)
    let r = run(&[2, 3, 5], &caps, bound(1), &alu(), &exhaustive(1, 1));
    let out = r.out.unwrap();
    assert_eq!(r.calls[0].len(), 10);
    assert!(r.calls[0].iter().all(|&v| v <= 10));
    assert_eq!(out.refused_by_kind[Kind::Invoke.index()], 2);
    assert_eq!(out.bound_refused_by_kind, [0; 3]);
    // from depth 2: the first step is not bounded
    let r = run(&[2, 3, 5], &caps, bound(2), &alu(), &exhaustive(1, 1));
    assert_eq!(r.calls[0].len(), 12);
}

#[test]
fn the_alu_s_bounds_are_counted_refusals() {
    let tight = qlm_alu::Alu::new(Limits::bounded(3, 1 << 16));
    let r = run(
        &[2, 3, 5],
        &ops(&[AluOp::Add, AluOp::Mul]),
        None,
        &tight,
        &exhaustive(1, 1),
    );
    let out = r.out.unwrap();
    let applied = r.calls[0].len() as u64;
    let bound = out.bound_refused_by_kind[Kind::Invoke.index()];
    assert!(bound > 0, "some results exceed 3 bits");
    assert_eq!(
        applied + bound,
        12,
        "every application is scored or refused"
    );
    assert_eq!(out.refused_by_kind[Kind::Invoke.index()], bound);
}

#[test]
fn the_scorer_s_error_is_the_cycle_s() {
    let (mut g, t) = graph();
    let inputs: Vec<NodeId> = [2, 3].iter().map(|&v| quantity(&mut g, &t, v)).collect();
    let scorer = RefCell::new(Failing);
    let caps = ops(&[AluOp::Add]);
    let a = alu();
    let tr = InvokeTransform {
        caps: &caps,
        binding: Binding::Exhaustive {
            bound: None,
            scorer: &scorer,
        },
        alu: &a,
    };
    let test = until(1);
    let e = run_cycle(
        &mut g,
        &t,
        None,
        &inputs,
        &[],
        &[&tr],
        &test,
        &exhaustive(1, 1),
        None,
    );
    assert!(e.unwrap_err().contains("the policy refused"));
}

#[test]
fn the_driver_refuses_configurations_it_cannot_honour() {
    let caps = ops(&[AluOp::Add]);
    // a beam of 0 that cuts applications would apply nothing
    let mut c = exhaustive(1, 0);
    c.search = Search::PROPOSAL;
    assert!(run(&[2, 3], &caps, None, &alu(), &c).out.is_err());
    // after-execution scoring needs exactly one transform
    let (mut g, t) = graph();
    let inputs: Vec<NodeId> = [2, 3].iter().map(|&v| quantity(&mut g, &t, v)).collect();
    let (s1, s2) = (
        RefCell::new(ByValue::default()),
        RefCell::new(ByValue::default()),
    );
    let a = alu();
    let t1 = InvokeTransform {
        caps: &caps,
        binding: Binding::Exhaustive {
            bound: None,
            scorer: &s1,
        },
        alu: &a,
    };
    let t2 = InvokeTransform {
        caps: &caps,
        binding: Binding::Exhaustive {
            bound: None,
            scorer: &s2,
        },
        alu: &a,
    };
    let test = until(1);
    let two = run_cycle(
        &mut g,
        &t,
        None,
        &inputs,
        &[],
        &[&t1, &t2],
        &test,
        &exhaustive(1, 1),
        None,
    );
    assert!(two.is_err());
    let none = run_cycle(
        &mut g,
        &t,
        None,
        &inputs,
        &[],
        &[],
        &test,
        &exhaustive(1, 1),
        None,
    );
    assert!(none.is_err());
}
