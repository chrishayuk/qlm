//! The driver's exhaustive search (Search::EXHAUSTIVE) with exhaustive binding (Binding::Exhaustive): what it
//! enumerates, how the after-execution scorer is called, the beam cut over parents, the result bound, the ALU's
//! bounds as counted refusals, and the configurations the driver refuses.

mod cycle_support;

use cycle_support::*;
use qlm_alu::{AluOp, Limits};
use qlm_block::cycle::*;
use qlm_block::invoke::Invocable;
use qlm_block::quantity::supplied;
use qlm_block::state::Graph;
use qlm_block::state::NodeId;
use std::cell::RefCell;

/// Scores each child by its value and records, per call, the children's values.
#[derive(Default)]
struct ByValue {
    calls: RefCell<Vec<Vec<i64>>>,
}

/// The children an after-execution scorer is asked to score.
fn children<'a>(what: Scored<'a>) -> &'a [&'a Partial] {
    match what {
        Scored::Executed { children } => children,
        Scored::Proposal { .. } => panic!("an after-execution scorer asked at proposal"),
    }
}

impl Scorer for ByValue {
    fn when(&self) -> StepScore {
        StepScore::Executed
    }
    fn score(&self, g: &Graph, t: &CycleTypes, what: Scored<'_>) -> Result<Vec<f64>, ScorerError> {
        let vals: Vec<i64> = (children(what).iter())
            .map(|c| value(g, t, c.steps.last().unwrap().results[0]).unwrap())
            .collect();
        self.calls.borrow_mut().push(vals.clone());
        Ok(vals.into_iter().map(|v| v as f64).collect())
    }
    fn identity(&self) -> qlm_block::PolicyIdentity {
        qlm_block::PolicyIdentity::Caller
    }
}

/// A scorer that always fails: its error is the cycle's.
struct Failing;

impl Scorer for Failing {
    fn when(&self) -> StepScore {
        StepScore::Executed
    }
    fn score(&self, _: &Graph, _: &CycleTypes, _: Scored<'_>) -> Result<Vec<f64>, ScorerError> {
        Err(ScorerError::Caller {
            message: "the policy refused".into(),
        })
    }
    fn identity(&self) -> qlm_block::PolicyIdentity {
        qlm_block::PolicyIdentity::Caller
    }
}

fn caps_named(names: &[&str]) -> Vec<Invocable> {
    cycle_support::caps(names)
}

/// A unary acquired program: x + x.
fn doubling() -> Invocable {
    let v = serde_json::json!({"frame": {"data": 4, "constants": [0, 1]},
        "nodes": [["ADD", 0, 1, 1, 4, 4, [1, 1, 1]]], "operations": [],
        "interface": {"inputs": [1], "output": 0, "memory": "none",
                      "steps": {"base": 6, "per_unit": 4, "max": 16384}}});
    let op = qlm_synth::json::operation_from_json(&v).unwrap();
    let mut lib = qlm_program::capability::Library::new();
    let id = lib.insert(&op).unwrap();
    Invocable {
        id,
        name: "double".into(),
        op: lib.get(id).unwrap(),
        domain: qlm_block::Domain::NonNegativeIntegers,
        work: 1 << 16,
        store_bits: 1 << 16,
        contract: None,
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
    out: Result<CycleOutcome, CycleError>,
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
    let scorer = ByValue::default();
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
        calls: scorer.calls.into_inner(),
    }
}

#[test]
fn every_ordered_pair_and_operation_is_applied_in_enumeration_order_and_scored_in_one_call() {
    let r = run(
        &[2, 3, 5],
        &ops(&[AluOp::Add, AluOp::Mul]),
        None,
        &alu(),
        &exhaustive(1, 1),
    );
    let out = r.out.unwrap();
    // 3 inputs: the ordered pairs of distinct inputs (first operand outer), each with every operation in the list's
    // order, all applied (no beam over applications): (2,3) (2,5) (3,2) (3,5) (5,2) (5,3) × (+, ·)
    assert_eq!(r.calls, vec![vec![5, 6, 7, 10, 5, 6, 8, 15, 7, 10, 8, 15]]);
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
    // the two best are 3·5 and then 5·3 (15; ties keep application order); the one unused input is 2. Each parent,
    // best first: each operation in order, the Result first and then the input first: 15+2, 2+15, 15·2, 2·15
    assert_eq!(r.calls[1], vec![17, 17, 30, 30, 17, 17, 30, 30]);
}

/// The golden order on one fixed text, three depths: pins the enumeration the Builder's reference order defined
/// (tests/quantity.rs checks the same order against the q-lm-arch reference's labels).
#[test]
fn the_enumeration_order_is_pinned_over_three_depths() {
    let r = run(
        &[1, 2, 4],
        &ops(&[AluOp::Sub]),
        None,
        &alu(),
        &exhaustive(3, 1),
    );
    r.out.unwrap();
    // depth 1: (1,2) (1,4) (2,1) (2,4) (4,1) (4,2) under −
    assert_eq!(r.calls[0], vec![-1, -3, 1, -2, 3, 2]);
    // best: 4−1 = 3 (inputs 4 and 1); unused 2: 3−2, 2−3
    assert_eq!(r.calls[1], vec![1, -1]);
    // best: 3−2 = 1; no unused input left: nothing to extend
    assert_eq!(r.calls.len(), 2);
}

/// The golden order with more than one operation, a beam of two, an acquired capability and refusals: pins which
/// children are applied, in what order, and what is refused, over two depths.
#[test]
fn the_enumeration_order_is_pinned_with_two_operations_a_capability_and_refusals() {
    // supplied − and ·, then acquired + (its domain is the non-negative integers: it refuses a negative operand, which
    // − makes)
    let mut caps = ops(&[AluOp::Sub, AluOp::Mul]);
    caps.extend(caps_named(&["arithmetic.add"]));
    let r = run(&[1, -2, 4], &caps, None, &alu(), &exhaustive(2, 2));
    let out = r.out.unwrap();
    // depth 1, pairs first-operand outer ((1,−2) (1,4) (−2,1) (−2,4) (4,1) (4,−2)), each × (−, ·, +); the acquired +
    // refuses every pair with −2 (4 refusals: not applied, so not scored)
    assert_eq!(
        r.calls[0],
        vec![3, -2, -3, 4, 5, -3, -2, -6, -8, 3, 4, 5, 6, -8]
    );
    // the beam keeps 4−(−2) = 6 (unused: 1), then 1+4 = 5 (unused: −2; the first of the two 5s in application order).
    // Each parent: each operation in order, the Result first and then the input: 6−1, 1−6, 6·1, 1·6, 6+1, 1+6; then
    // 5−(−2), (−2)−5, 5·(−2), (−2)·5, and + refused twice
    assert_eq!(r.calls[1], vec![5, -5, 6, 6, 7, 7, 7, -7, -10, -10]);
    // refusals are the invoke kind's, by the one refusal rule (Invalid: a domain refusal); none are ALU bounds
    assert_eq!(out.refused_by_kind, [6, 0, 0]);
    assert_eq!(out.bound_refused_by_kind, [0; 3]);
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
    let scorer = Failing;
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
    assert!(e.unwrap_err().to_string().contains("the policy refused"));
}

#[test]
fn the_driver_refuses_configurations_it_cannot_honour() {
    let caps = ops(&[AluOp::Add]);
    // a beam of 0 that cuts applications would apply nothing
    let mut c = exhaustive(1, 0);
    c.search = Search::PROPOSAL;
    assert_eq!(
        run(&[2, 3], &caps, None, &alu(), &c).out.unwrap_err(),
        CycleError::from(SearchError::BeamZero)
    );
    // after-execution scoring needs exactly one transform
    let (mut g, t) = graph();
    let inputs: Vec<NodeId> = [2, 3].iter().map(|&v| quantity(&mut g, &t, v)).collect();
    let (s1, s2) = (ByValue::default(), ByValue::default());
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

/// Scores every child with one fixed value (or the wrong number of scores).
struct Fixed {
    score: f64,
    short: bool,
}

impl Scorer for Fixed {
    fn when(&self) -> StepScore {
        StepScore::Executed
    }
    fn score(&self, _: &Graph, _: &CycleTypes, what: Scored<'_>) -> Result<Vec<f64>, ScorerError> {
        Ok(vec![
            self.score;
            children(what).len() - usize::from(self.short)
        ])
    }
    fn identity(&self) -> qlm_block::PolicyIdentity {
        qlm_block::PolicyIdentity::Caller
    }
}

fn with_scorer(s: Fixed, cfg: &CycleConfig) -> Result<CycleOutcome, CycleError> {
    let (mut g, t) = graph();
    let inputs: Vec<NodeId> = [2, 3].iter().map(|&v| quantity(&mut g, &t, v)).collect();
    let caps = ops(&[AluOp::Add]);
    let a = alu();
    let scorer = s;
    let tr = InvokeTransform {
        caps: &caps,
        binding: Binding::Exhaustive {
            bound: None,
            scorer: &scorer,
        },
        alu: &a,
    };
    run_cycle(&mut g, &t, None, &inputs, &[], &[&tr], &until(1), cfg, None)
}

#[test]
fn a_scorer_that_scores_at_another_time_than_the_search_is_refused_before_anything_runs() {
    // an Executed scorer under the proposal search
    let mut cfg = exhaustive(1, 1);
    cfg.search = Search::PROPOSAL;
    let e = with_scorer(
        Fixed {
            score: 0.0,
            short: false,
        },
        &cfg,
    )
    .unwrap_err();
    assert_eq!(
        e,
        CycleError::from(SearchError::ScorerWhen {
            kind: Kind::Invoke.name(),
            scores: StepScore::Executed,
            search: StepScore::Proposal,
        })
    );
}

#[test]
fn a_proposal_scorer_under_the_exhaustive_search_is_refused_before_anything_runs() {
    let (mut g, t) = graph();
    let inputs: Vec<NodeId> = [2, 3].iter().map(|&v| quantity(&mut g, &t, v)).collect();
    let caps = ops(&[AluOp::Add]);
    let a = alu();
    let closure = |_: &Graph, _: &Partial| -> Result<Vec<f64>, String> { Ok(vec![0.0]) };
    let tr = InvokeTransform {
        caps: &caps,
        binding: Binding::Exhaustive {
            bound: None,
            scorer: &closure,
        },
        alu: &a,
    };
    let before = g.len();
    let e = run_cycle(
        &mut g,
        &t,
        None,
        &inputs,
        &[],
        &[&tr],
        &until(1),
        &exhaustive(1, 1),
        None,
    )
    .unwrap_err();
    assert_eq!(
        e,
        CycleError::from(SearchError::ScorerWhen {
            kind: Kind::Invoke.name(),
            scores: StepScore::Proposal,
            search: StepScore::Executed,
        })
    );
    assert_eq!(g.len(), before, "nothing ran");
}

#[test]
fn proposal_scores_are_checked_for_count_and_for_nan_or_plus_infinity() {
    let (g, t) = graph();
    let at = Partial {
        inputs: Vec::new(),
        constants: Vec::new(),
        initial: Vec::new(),
        steps: Vec::new(),
        log_score: 0.0,
    };
    let gives =
        |v: Vec<f64>| move |_: &Graph, _: &Partial| -> Result<Vec<f64>, String> { Ok(v.clone()) };
    let ask = Scored::Proposal { at: &at, ops: 2 };
    assert_eq!(
        score_checked(&gives(vec![0.0]), &g, &t, ask),
        Err(ScorerError::Count {
            got: 1,
            want: 2,
            when: StepScore::Proposal
        })
    );
    let nan = score_checked(&gives(vec![0.0, f64::NAN]), &g, &t, ask).unwrap_err();
    assert!(matches!(
        nan,
        ScorerError::NotFinite {
            at: 1,
            when: StepScore::Proposal,
            ..
        }
    ));
    assert_eq!(
        nan.to_string(),
        "the scorer gave op 1 the score NaN, which is NaN or +inf"
    );
    assert!(score_checked(&gives(vec![f64::INFINITY, 0.0]), &g, &t, ask).is_err());
    // −∞ masks an op at proposal: allowed
    assert_eq!(
        score_checked(&gives(vec![f64::NEG_INFINITY, -1.0]), &g, &t, ask),
        Ok(vec![f64::NEG_INFINITY, -1.0])
    );
}

#[test]
fn a_scorer_called_at_a_time_it_does_not_score_at_is_refused_typed() {
    let (g, t) = graph();
    let fixed = Fixed {
        score: 0.0,
        short: false,
    };
    let at = Partial {
        inputs: Vec::new(),
        constants: Vec::new(),
        initial: Vec::new(),
        steps: Vec::new(),
        log_score: 0.0,
    };
    // an Executed scorer asked at proposal
    assert_eq!(
        score_checked(&fixed, &g, &t, Scored::Proposal { at: &at, ops: 1 }),
        Err(ScorerError::WrongCall {
            scores: StepScore::Executed,
            called: StepScore::Proposal,
        })
    );
    // a caller's closure (a proposal-time scorer) asked after execution
    let closure = |_: &Graph, _: &Partial| -> Result<Vec<f64>, String> { Ok(vec![0.0]) };
    let e = score_checked(&closure, &g, &t, Scored::Executed { children: &[] }).unwrap_err();
    assert_eq!(
        e,
        ScorerError::WrongCall {
            scores: StepScore::Proposal,
            called: StepScore::Executed,
        }
    );
    assert_eq!(
        e.to_string(),
        "a scorer that scores at proposal was called after execution"
    );
    // and its own refusal is its message, carried typed
    let refusing = |_: &Graph, _: &Partial| -> Result<Vec<f64>, String> { Err("no".into()) };
    assert_eq!(
        score_checked(&refusing, &g, &t, Scored::Proposal { at: &at, ops: 1 }),
        Err(ScorerError::Caller {
            message: "no".into()
        })
    );
}

#[test]
fn a_score_that_is_not_finite_or_a_wrong_count_is_refused_typed() {
    let cfg = exhaustive(1, 1);
    let nan = with_scorer(
        Fixed {
            score: f64::NAN,
            short: false,
        },
        &cfg,
    )
    .unwrap_err();
    assert!(
        matches!(
            nan,
            CycleError::Search(SearchError::Scorer(ScorerError::NotFinite { at: 0, .. }))
        ),
        "{nan}"
    );
    let inf = with_scorer(
        Fixed {
            score: f64::INFINITY,
            short: false,
        },
        &cfg,
    )
    .unwrap_err();
    assert!(
        matches!(
            inf,
            CycleError::Search(SearchError::Scorer(ScorerError::NotFinite { .. }))
        ),
        "{inf}"
    );
    let short = with_scorer(
        Fixed {
            score: 0.0,
            short: true,
        },
        &cfg,
    )
    .unwrap_err();
    assert_eq!(
        short,
        CycleError::from(SearchError::Scorer(ScorerError::Count {
            got: 1,
            want: 2,
            when: StepScore::Executed
        }))
    );
    assert!(with_scorer(
        Fixed {
            score: -3.0,
            short: false
        },
        &cfg
    )
    .is_ok());
}

#[test]
fn an_input_without_a_value_or_an_operation_that_is_not_binary_is_refused() {
    let (mut g, t) = graph();
    let mut inputs: Vec<NodeId> = [2, 3].iter().map(|&v| quantity(&mut g, &t, v)).collect();
    inputs.push(
        g.add_node(qlm_block::state::NodeKind::Quantity, observed())
            .unwrap(),
    );
    let caps = ops(&[AluOp::Add]);
    let a = alu();
    let scorer = ByValue::default();
    let tr = InvokeTransform {
        caps: &caps,
        binding: Binding::Exhaustive {
            bound: None,
            scorer: &scorer,
        },
        alu: &a,
    };
    let e = run_cycle(
        &mut g,
        &t,
        None,
        &inputs,
        &[],
        &[&tr],
        &until(1),
        &exhaustive(1, 1),
        None,
    );
    assert!(e.unwrap_err().to_string().ends_with("has no value"));
    // a unary capability (x + x) under exhaustive binding
    let unary = vec![doubling()];
    assert_eq!(unary[0].arity(), 1);
    let (mut g, t) = graph();
    let inputs: Vec<NodeId> = [2, 3].iter().map(|&v| quantity(&mut g, &t, v)).collect();
    let tr = InvokeTransform {
        caps: &unary,
        binding: Binding::Exhaustive {
            bound: None,
            scorer: &scorer,
        },
        alu: &a,
    };
    let e = run_cycle(
        &mut g,
        &t,
        None,
        &inputs,
        &[],
        &[&tr],
        &until(1),
        &exhaustive(1, 1),
        None,
    );
    assert!(e
        .unwrap_err()
        .to_string()
        .ends_with("exhaustive binding takes binary operations"));
}

#[test]
fn a_result_names_its_operation_supplied_or_acquired_by_its_entry_id() {
    let supplied_add = ops(&[AluOp::Add]);
    let (mut g, t) = graph();
    let inputs: Vec<NodeId> = [2, 3].iter().map(|&v| quantity(&mut g, &t, v)).collect();
    let a = alu();
    let scorer = ByValue::default();
    let tr = InvokeTransform {
        caps: &supplied_add,
        binding: Binding::Exhaustive {
            bound: None,
            scorer: &scorer,
        },
        alu: &a,
    };
    let out = run_cycle(
        &mut g,
        &t,
        None,
        &inputs,
        &[],
        &[&tr],
        &until(1),
        &exhaustive(1, 1),
        None,
    )
    .unwrap();
    let n = out.chains[0].results[0][0];
    let p = g.provenance(n).unwrap();
    assert_eq!(p.mode, qlm_block::state::Mode::Supplied);
    assert_eq!(p.op, "ADD");
    assert_eq!(p.by.as_ref().unwrap().0, supplied_add[0].id.bytes());
    assert_eq!(g.attr(n, t.quantity.level), Some(&qlm_alu::Value::int(1)));
    // an acquired capability: Acquired, under its own name and id
    let acquired = caps_named(&["arithmetic.add"]);
    let (mut g, t) = graph();
    let inputs: Vec<NodeId> = [2, 3].iter().map(|&v| quantity(&mut g, &t, v)).collect();
    let tr = InvokeTransform {
        caps: &acquired,
        binding: Binding::Exhaustive {
            bound: None,
            scorer: &scorer,
        },
        alu: &a,
    };
    let out = run_cycle(
        &mut g,
        &t,
        None,
        &inputs,
        &[],
        &[&tr],
        &until(1),
        &exhaustive(1, 1),
        None,
    )
    .unwrap();
    let p = g.provenance(out.chains[0].results[0][0]).unwrap();
    assert_eq!(p.mode, qlm_block::state::Mode::Acquired);
    assert_eq!(p.op, "arithmetic.add");
    assert_eq!(p.by.as_ref().unwrap().0, acquired[0].id.bytes());
}

#[test]
fn a_failed_graph_write_fails_the_exhaustive_search_and_is_refused_under_proposal() {
    let (mut g, t) = graph();
    let inputs: Vec<NodeId> = [2, 3].iter().map(|&v| quantity(&mut g, &t, v)).collect();
    let caps = ops(&[AluOp::Add]);
    let a = alu();
    let scorer = ByValue::default();
    let tr = InvokeTransform {
        caps: &caps,
        binding: Binding::Exhaustive {
            bound: None,
            scorer: &scorer,
        },
        alu: &a,
    };
    // a step region that admits no node: the Result cannot be written
    let mut cfg = exhaustive(1, 1);
    cfg.step.region.max_nodes = 0;
    let e = run_cycle(
        &mut g,
        &t,
        None,
        &inputs,
        &[],
        &[&tr],
        &until(1),
        &cfg,
        None,
    )
    .unwrap_err();
    assert!(
        matches!(e, CycleError::Search(SearchError::StateWrite(_))),
        "{e}"
    );
}

#[test]
fn each_named_search_has_its_own_stable_content_id() {
    let (p, x) = (
        Search::PROPOSAL.content_id(),
        Search::EXHAUSTIVE.content_id(),
    );
    assert_ne!(p, x);
    assert_eq!(p, Search::PROPOSAL.content_id());
    assert_eq!(Search::EXHAUSTIVE.cut(), Cut::Parents);
    assert_eq!(Search::EXHAUSTIVE.on_state_refusal(), OnStateRefusal::Fail);
    assert_eq!(Search::PROPOSAL.on_state_refusal(), OnStateRefusal::Refuse);
}

/// The cycle reports whether its search was complete, and every bound that removed something with how much (E7):
/// a commitment may rest only on a complete search.
#[test]
fn completeness_names_every_bound_that_removed_something() {
    let ok = |values: &[i64], caps: &[Invocable], alu: &qlm_alu::Alu, cfg: &CycleConfig| {
        run(values, caps, None, alu, cfg).out.unwrap()
    };
    // two inputs, one operation, a wide beam, never accepted: every derivation is extended until none is left
    let out = ok(&[2, 3], &ops(&[AluOp::Sub]), &alu(), &exhaustive(3, 100));
    assert_eq!(
        (out.status, out.completeness),
        (Status::Exhausted, Completeness::Complete)
    );
    // a beam of one over parents: five of depth 1's six children and one of depth 2's two are dropped
    let out = ok(&[1, 2, 4], &ops(&[AluOp::Sub]), &alu(), &exhaustive(3, 1));
    assert_eq!(
        out.completeness,
        Completeness::Cut(vec![CutBy::Parents { dropped: 6 }])
    );
    // accepted at depth 1: the deeper levels are unexplored, reported as stopped
    let both = ops(&[AluOp::Add, AluOp::Mul]);
    let out = ok(&[2, 3, 5], &both, &alu(), &exhaustive(1, 1));
    assert_eq!(out.status, Status::Reached);
    assert_eq!(
        out.completeness,
        Completeness::Cut(vec![CutBy::Stopped { depth: 1 }])
    );
    // the ALU's bound refuses six applications: they were cut, not evaluated
    let tight = qlm_alu::Alu::new(Limits::bounded(3, 1 << 16));
    let out = ok(&[2, 3, 5], &both, &tight, &exhaustive(1, 1));
    assert_eq!(
        out.completeness,
        Completeness::Cut(vec![
            CutBy::Bound { refused: 6 },
            CutBy::Stopped { depth: 1 }
        ])
    );
    // a run is reproduced exactly, its completeness included
    let again = ok(&[2, 3, 5], &both, &tight, &exhaustive(1, 1));
    assert_eq!(again.completeness, out.completeness);
}

#[test]
fn a_cut_is_reported_once_in_declaration_order() {
    let mut c = Completeness::Complete;
    assert!(c.is_complete());
    c.add(CutBy::Full);
    c.add(CutBy::Beam { not_applied: 2 });
    c.add(CutBy::Full);
    assert_eq!(
        c,
        Completeness::Cut(vec![CutBy::Beam { not_applied: 2 }, CutBy::Full])
    );
    assert!(!c.is_complete());
    assert_eq!(Completeness::from_cuts(vec![]), Completeness::Complete);
    assert_eq!(
        (
            CutBy::Keep { released: 3 }.name(),
            CutBy::Keep { released: 3 }.count()
        ),
        ("keep", 3)
    );
    assert_eq!((CutBy::Spent.name(), CutBy::Spent.count()), ("spent", 0));
    // the name Python's cycle outcome reports (qlm-python cycle.rs maps every cut through name and count)
    assert_eq!(
        (
            CutBy::Undecided { refused: 2 }.name(),
            CutBy::Undecided { refused: 2 }.count()
        ),
        ("undecided", 2)
    );
}

/// A transform that proposes one step on each input and refuses input `i`'s with `reasons[i]`: the driver's
/// accounting of each refusal reason, cut or evaluation, with nothing else in the run.
struct Refusing {
    reasons: Vec<RefusalReason>,
    op: qlm_program::capability::Id,
    scorer: fn(&Graph, &Partial) -> Result<Vec<f64>, String>,
}

impl Transform for Refusing {
    fn kind(&self) -> Kind {
        Kind::Invoke
    }
    fn propose(
        &self,
        _: &Graph,
        _: &CycleTypes,
        at: &Partial,
        _: &StepBounds,
        _: u64,
    ) -> Result<Proposed, TransformError> {
        let n = self.reasons.len();
        Ok(Proposed::free(match at.depth() {
            0 => (0..n)
                .map(|i| Proposal {
                    offer: None,
                    kind: Kind::Invoke,
                    op: self.op,
                    operands: vec![Ref::Input(i)],
                    log_prob: -(n as f64).ln(),
                })
                .collect(),
            _ => vec![],
        }))
    }
    fn apply(
        &self,
        _: &mut Graph,
        _: &CycleTypes,
        _: &Partial,
        p: &Proposal,
        _: &StepBounds,
        _: u64,
    ) -> Result<Applied, StepRefusal> {
        let Ref::Input(i) = p.operands[0] else {
            unreachable!("Refusing proposes inputs only")
        };
        Err(StepRefusal::new(self.reasons[i].clone()))
    }
    fn scorer(&self) -> &dyn Scorer {
        &self.scorer
    }
}

fn refused_with(reasons: Vec<RefusalReason>) -> CycleOutcome {
    let (mut g, t) = graph();
    let inputs: Vec<NodeId> = (0..reasons.len())
        .map(|i| quantity(&mut g, &t, i as i64 + 2))
        .collect();
    let tr = Refusing {
        reasons,
        op: ops(&[AluOp::Add])[0].id,
        scorer: |_, _| Ok(vec![]),
    };
    let cfg = config(1, 16, qlm_block::invoke::Bindings::Distinct);
    assert_eq!(cfg.search.on_state_refusal(), OnStateRefusal::Refuse);
    run_cycle(
        &mut g,
        &t,
        None,
        &inputs,
        &[],
        &[&tr],
        &until(1),
        &cfg,
        None,
    )
    .unwrap()
}

/// Guardian, 14937c04: only `RefusalReason::Bound` fed a cut, so a search a result bound, a budget or a range had
/// cut read `Complete`. Every refusal is classified (`RefusalReason::class`, exhaustive): an evaluation (undefined,
/// malformed, refused for what it is) is part of a complete search; a bound's is a cut, counted by kind. Each case
/// beside its control.
#[test]
fn every_refusal_is_an_evaluation_or_a_counted_cut() {
    use qlm_block::effects::Refusal as E;
    use qlm_block::state::StateError;
    let domain = || RefusalReason::Invalid("undefined on its operands".into());
    // control: evaluated refusals, a domain refusal and a non-integer, leave the search complete
    let out = refused_with(vec![
        domain(),
        RefusalReason::Effect(E::NotInteger { role: None }),
    ]);
    assert_eq!(out.refused_by_kind[Kind::Invoke.index()], 2);
    assert_eq!(out.completeness, Completeness::Complete);
    let cases = [
        (
            RefusalReason::ResultBound,
            CutBy::ResultBound { refused: 1 },
        ),
        (
            RefusalReason::State(StateError::Budget("max_versions")),
            CutBy::Budget { refused: 1 },
        ),
        (
            RefusalReason::Write(WriteRefusal::Budget("max_nodes")),
            CutBy::Budget { refused: 1 },
        ),
        (
            RefusalReason::Effect(E::Versions { role: 0 }),
            CutBy::Budget { refused: 1 },
        ),
        (
            RefusalReason::Effect(E::Range { role: None }),
            CutBy::Range { refused: 1 },
        ),
        (
            RefusalReason::Undecided(Undecided::Ambiguous {
                first: 0,
                second: 1,
            }),
            CutBy::Undecided { refused: 1 },
        ),
    ];
    for (reason, cut) in cases {
        let out = refused_with(vec![reason.clone(), domain()]);
        assert_eq!(out.refused_by_kind[Kind::Invoke.index()], 2, "{reason:?}");
        assert_eq!(out.completeness, Completeness::Cut(vec![cut]), "{reason:?}");
        // the execution bound's own count is unchanged by the new cuts
        assert_eq!(out.bound_refused_by_kind, [0; 3], "{reason:?}");
    }
    // an evaluated state error is not a budget
    let out = refused_with(vec![RefusalReason::State(StateError::Malformed("a chain"))]);
    assert_eq!(out.completeness, Completeness::Complete);
}

/// Guardian, 14937c04, reproduced: the result bound refused both products and the report read `Complete`.
#[test]
fn a_result_bound_is_a_cut() {
    let bound = ResultBound {
        max_abs: qlm_alu::Value::int(5),
        from_depth: 1,
    };
    let r = run(
        &[2, 3],
        &ops(&[AluOp::Mul]),
        Some(bound),
        &alu(),
        &exhaustive(3, 100),
    );
    let out = r.out.unwrap();
    assert_eq!(out.status, Status::Exhausted);
    assert_eq!(out.refused_by_kind, [2, 0, 0]);
    assert_eq!(
        out.completeness,
        Completeness::Cut(vec![CutBy::ResultBound { refused: 2 }])
    );
    // control: a bound no product reaches cuts nothing
    let wide = ResultBound {
        max_abs: qlm_alu::Value::int(100),
        from_depth: 1,
    };
    let r = run(
        &[2, 3],
        &ops(&[AluOp::Mul]),
        Some(wide),
        &alu(),
        &exhaustive(3, 100),
    );
    assert_eq!(r.out.unwrap().completeness, Completeness::Complete);
}

/// Guardian, 14937c04: `top_caps` pruned by score inside the transform and nothing reported it. The eligible
/// capabilities past it are counted (`Proposed::unexamined`, `CutBy::TopK`); a top-k covering every capability, and
/// a capability masked at -inf (a declared exclusion), are not cuts.
#[test]
fn a_transform_s_top_k_is_a_counted_cut() {
    let top = |top_caps: usize, address: Vec<f64>| -> Completeness {
        let (mut g, t) = graph();
        let inputs: Vec<NodeId> = [2, 3].iter().map(|&v| quantity(&mut g, &t, v)).collect();
        let caps = ops(&[AluOp::Add, AluOp::Mul, AluOp::Sub]);
        let a = alu();
        let bind = qlm_block::invoke::BindTable::new(0.5).unwrap();
        let score = move |_: &Graph, _: &Partial| Ok(address.clone());
        let tr = InvokeTransform {
            caps: &caps,
            binding: Binding::Counted {
                address: &score,
                bind: &bind,
                extra: None,
            },
            alu: &a,
        };
        let mut cfg = config(1, 64, qlm_block::invoke::Bindings::Distinct);
        cfg.step.invoke.top_caps = top_caps;
        let out = run_cycle(
            &mut g,
            &t,
            None,
            &inputs,
            &[],
            &[&tr],
            &until(1),
            &cfg,
            None,
        )
        .unwrap();
        out.completeness
    };
    let has_top_k = |c: &Completeness| match c {
        Completeness::Cut(cuts) => cuts
            .iter()
            .find(|c| matches!(c, CutBy::TopK { .. }))
            .cloned(),
        Completeness::Complete => None,
    };
    assert_eq!(
        has_top_k(&top(1, vec![0.0, -1.0, -2.0])),
        Some(CutBy::TopK { unexamined: 2 })
    );
    // controls: every capability examined; the two past the bound masked
    assert_eq!(has_top_k(&top(3, vec![0.0, -1.0, -2.0])), None);
    assert_eq!(
        has_top_k(&top(1, vec![0.0, f64::NEG_INFINITY, f64::NEG_INFINITY])),
        None
    );
}

/// Commits Result `r`: retained work, which a later equivalent application is (rule 4).
fn commit(g: &mut Graph, r: NodeId) {
    let c = g.types.id(qlm_block::cycle::selection::names::COMMITTED);
    g.set_attr(r, c, qlm_alu::Value::Bool(true)).unwrap();
}

/// Guardian, 15:11 on #225: a reused Result skipped this read's result bound, so the same search reported a
/// different completeness depending on what the graph held. A held Result is held to the read's bounds on the value
/// (the result bound, the ALU's result bits), exactly as a fresh one; nothing executes, so the execution's own
/// limits (steps, work bits) do not apply.
#[test]
fn a_reused_result_is_held_to_the_reads_result_bound_as_a_fresh_one_is() {
    let mul = ops(&[AluOp::Mul]);
    let held = |g: &mut Graph, t: &CycleTypes, a: NodeId, b: NodeId| {
        let types = (t.quantity.value, t.quantity.derived_from);
        let prov = supplied::provenance(&mul[0]).unwrap();
        let r = qlm_block::quantity::graph::write_result(
            g,
            types,
            qlm_alu::Value::int(6),
            &[a, b],
            prov,
        )
        .unwrap();
        g.set_attr(r, t.quantity.level, qlm_alu::Value::int(1))
            .unwrap();
        commit(g, r);
        r
    };
    let search = |max: i64| {
        let (mut g, t) = graph();
        let (a, b) = (quantity(&mut g, &t, 2), quantity(&mut g, &t, 3));
        let r = held(&mut g, &t, a, b);
        let results = g.nodes_of(qlm_block::state::NodeKind::Result).len();
        let scorer = ByValue::default();
        let bound = ResultBound {
            max_abs: qlm_alu::Value::int(max),
            from_depth: 1,
        };
        let tr = InvokeTransform {
            caps: &mul,
            binding: Binding::Exhaustive {
                bound: Some(bound),
                scorer: &scorer,
            },
            alu: &alu(),
        };
        let out = run_cycle(
            &mut g,
            &t,
            None,
            &[a, b],
            &[],
            &[&tr],
            &until(1),
            &exhaustive(1, 100),
            None,
        )
        .unwrap();
        let added = g.nodes_of(qlm_block::state::NodeKind::Result).len() - results;
        (out, r, added)
    };
    // the bound refuses both products: the fresh [b, a] and the held [a, b], one cut of two, as with nothing held
    let (out, _, added) = search(5);
    assert_eq!(out.refused_by_kind, [2, 0, 0]);
    assert_eq!(
        out.completeness,
        Completeness::Cut(vec![CutBy::ResultBound { refused: 2 }])
    );
    assert_eq!(added, 0);
    // control: under a bound neither reaches, the held one is reused (nothing written for it) and [b, a] is fresh
    let (out, r, added) = search(100);
    // only the accept at depth 1 stops it (E7: `Stopped`), as without the held Result
    assert_eq!(
        out.completeness,
        Completeness::Cut(vec![CutBy::Stopped { depth: 1 }])
    );
    assert_eq!(added, 1);
    let ends: Vec<NodeId> = out.chains.iter().map(last).collect();
    assert_eq!(ends.iter().filter(|&&n| n == r).count(), 1, "{ends:?}");
}

/// Guardian, 11:10 and 15:11 on #225, through the cycle: a held x + x is the application add(x, x), reused once,
/// with no second execution, no second Result and no second candidate.
#[test]
fn a_held_result_with_a_repeated_operand_is_reused_through_the_cycle() {
    let c = caps_named(&["arithmetic.add"]);
    let (a, b) = (alu(), qlm_block::invoke::BindTable::new(0.5).unwrap());
    let address = uniform(1);
    let inv = InvokeTransform {
        caps: &c,
        binding: Binding::Counted {
            address: &address,
            bind: &b,
            extra: None,
        },
        alu: &a,
    };
    let accept = |_: &Graph, _: &CycleTypes, _: &[NodeId], _: &Partial| Verdict::Accept;
    let cfg = config(1, 100, qlm_block::invoke::Bindings::WithRepetition);
    let (mut g, t) = graph();
    let x = quantity(&mut g, &t, 3);
    let first = run_cycle(&mut g, &t, None, &[x], &[], &[&inv], &accept, &cfg, None).unwrap();
    let [chain] = &first.chains[..] else {
        panic!("one application of add to x: {:?}", first.chains)
    };
    let r = last(chain);
    assert_eq!(
        (value(&g, &t, r), derived_from(&g, &t, r)),
        (Some(6), vec![x, x])
    );
    commit(&mut g, r);
    let results = g.nodes_of(qlm_block::state::NodeKind::Result).len();
    let again = run_cycle(&mut g, &t, None, &[x], &[], &[&inv], &accept, &cfg, None).unwrap();
    // before: refused as two retained Results (the reverse index met r once per edge), failing the read
    let [chain] = &again.chains[..] else {
        panic!("one candidate: {:?}", again.chains)
    };
    assert_eq!(last(chain), r);
    assert_eq!(
        g.nodes_of(qlm_block::state::NodeKind::Result).len(),
        results
    );
    assert!(again.work_by_kind[Kind::Invoke.index()] < first.work_by_kind[Kind::Invoke.index()]);
    // reuse cuts nothing: the same report as the fresh run (only the accept at depth 1 stops it, E7)
    assert_eq!(again.completeness, first.completeness);
    assert_eq!(
        again.completeness,
        Completeness::Cut(vec![CutBy::Stopped { depth: 1 }])
    );
}
