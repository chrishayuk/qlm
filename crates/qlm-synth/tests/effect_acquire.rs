//! Effect acquisition's contract: arity 1 and 2, queries, the deterministic tie-breaks, bounds and
//! refusals, cancellation, and the JSON request path.

use qlm_alu::{AluOp, BigInt, Limits};
use qlm_program::effect::{Term, Update};
use qlm_program::graph::StepBound;
use qlm_synth::budget::{Meter, Spent};
use qlm_synth::effect::order::Hypothesis;
use qlm_synth::effect::{
    acquire, EffectError, EffectPlan, EffectStatus, Kind, Observation, RoleState, Transition,
};
use qlm_synth::json::run_request;
use serde_json::json;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn plan() -> EffectPlan {
    EffectPlan {
        ops: vec![AluOp::Add, AluOp::Sub],
        max_size: 2,
        max_terms: 1000,
        max_orientations: 2,
        steps: StepBound {
            base: 16,
            per_unit: 0,
            max: 16,
        },
        store_bits: 1 << 16,
        limits: Limits::bounded(256, 512),
    }
}

fn meter() -> Meter {
    Meter::new(1 << 30, 1 << 30)
}

fn v(c: i64) -> RoleState {
    RoleState::Value(BigInt::from(c))
}

fn upd(n: Option<i64>, before: Vec<RoleState>, after: Vec<RoleState>) -> Transition {
    Transition {
        n: n.map(BigInt::from),
        before,
        observation: Observation::After(after),
    }
}

fn ask(n: Option<i64>, before: Vec<RoleState>, answer: i64) -> Transition {
    Transition {
        n: n.map(BigInt::from),
        before,
        observation: Observation::Answer(BigInt::from(answer)),
    }
}

fn app(op: AluOp, a: Term, b: Term) -> Term {
    Term::Apply(op, Box::new(a), Box::new(b))
}

fn set(t: Term) -> Hypothesis {
    Hypothesis::Set(t)
}

#[test]
fn arity_one_gain_prefers_the_earlier_of_two_equivalent_terms() {
    // n + x and x + n both fit; n + x comes first in the policy's order
    let ex = vec![
        upd(Some(3), vec![v(4)], vec![v(7)]),
        upd(Some(5), vec![v(0)], vec![v(5)]),
    ];
    let a = acquire(&ex, &plan(), &mut meter(), None).unwrap();
    assert_eq!(a.status, EffectStatus::Found);
    assert_eq!((a.kind, a.arity, a.fitted), (Kind::Update, 1, 2));
    assert_eq!(
        a.hypotheses.unwrap(),
        vec![set(app(AluOp::Add, Term::Number, Term::Role(0)))]
    );
    assert_eq!(a.orientations, vec![Some(vec![0]), Some(vec![0])]);
    assert!(matches!(a.effect.unwrap().updates[0], Update::Set(_)));
}

#[test]
fn arity_two_transfer_finds_the_latent_order() {
    // participants are listed in order of mention; the receiver is mentioned first in the second example
    let ex = vec![
        upd(Some(2), vec![v(5), v(1)], vec![v(3), v(3)]),
        upd(Some(4), vec![v(0), v(9)], vec![v(4), v(5)]),
        upd(Some(1), vec![v(6), v(6)], vec![v(5), v(7)]),
    ];
    let a = acquire(&ex, &plan(), &mut meter(), None).unwrap();
    assert_eq!(a.status, EffectStatus::Found);
    // of the size-2 combinations, (n + x, y - n) is the first by index: role 0 receives, role 1 gives
    assert_eq!(
        a.hypotheses.unwrap(),
        vec![
            set(app(AluOp::Add, Term::Number, Term::Role(0))),
            set(app(AluOp::Sub, Term::Role(1), Term::Number)),
        ]
    );
    assert_eq!(
        a.orientations,
        vec![Some(vec![1, 0]), Some(vec![0, 1]), Some(vec![1, 0])]
    );
}

#[test]
fn keep_comes_before_a_term_and_the_first_orientation_wins_a_tie() {
    // the second participant is unchanged: Keep for it is the smallest hypothesis, so it takes role 0
    let ex = vec![upd(Some(2), vec![v(3), v(3)], vec![v(5), v(3)])];
    let a = acquire(&ex, &plan(), &mut meter(), None).unwrap();
    assert_eq!(
        a.hypotheses.unwrap(),
        vec![
            Hypothesis::Keep,
            set(app(AluOp::Add, Term::Number, Term::Role(0)))
        ]
    );
    assert_eq!(a.orientations, vec![Some(vec![1, 0])]);
    // symmetric: both participants gain n from 3, so both orientations fit and the first is chosen;
    // n + x (role 0's count) comes before n + y for role 1 too
    let ex = vec![upd(Some(2), vec![v(3), v(3)], vec![v(5), v(5)])];
    let a = acquire(&ex, &plan(), &mut meter(), None).unwrap();
    let nx = set(app(AluOp::Add, Term::Number, Term::Role(0)));
    assert_eq!(a.hypotheses.as_ref().unwrap(), &vec![nx.clone(), nx]);
    assert_eq!(a.orientations, vec![Some(vec![0, 1])]);
    // deterministic
    assert_eq!(a, acquire(&ex, &plan(), &mut meter(), None).unwrap());
}

#[test]
fn unknown_fits_only_a_state_made_unknown() {
    let ex = vec![
        upd(None, vec![RoleState::Absent], vec![RoleState::Unknown]),
        upd(None, vec![v(4)], vec![RoleState::Unknown]),
    ];
    let a = acquire(&ex, &plan(), &mut meter(), None).unwrap();
    assert_eq!(a.hypotheses.unwrap(), vec![Hypothesis::Unknown]);
    // an unknown state that stays unknown is Keep, not a change: with only that, no effect
    let ex = vec![upd(
        None,
        vec![RoleState::Unknown],
        vec![RoleState::Unknown],
    )];
    let a = acquire(&ex, &plan(), &mut meter(), None).unwrap();
    assert_eq!(a.status, EffectStatus::Exhausted);
}

#[test]
fn queries_skip_terms_that_read_a_missing_number() {
    // `n` is the first term, but these questions have no number: it is refused, and `x` is chosen
    let ex = vec![ask(None, vec![v(4)], 4), ask(None, vec![v(9)], 9)];
    let a = acquire(&ex, &plan(), &mut meter(), None).unwrap();
    assert_eq!(a.kind, Kind::Query);
    assert_eq!(a.hypotheses.unwrap(), vec![set(Term::Role(0))]);
    let e = a.effect.unwrap();
    assert!(e.query.is_some() && e.updates.iter().all(|u| *u == Update::Keep));
    // a difference: x - y, with the larger count bound to role 0 whatever the order of mention
    let ex = vec![
        ask(None, vec![v(9), v(4)], 5),
        ask(None, vec![v(2), v(10)], 8),
    ];
    let a = acquire(&ex, &plan(), &mut meter(), None).unwrap();
    assert_eq!(
        a.hypotheses.unwrap(),
        vec![set(app(AluOp::Sub, Term::Role(0), Term::Role(1)))]
    );
    assert_eq!(a.orientations, vec![Some(vec![0, 1]), Some(vec![1, 0])]);
}

#[test]
fn no_hypothesis_fits_is_exhausted_not_an_error() {
    let ex = vec![
        upd(Some(1), vec![v(3)], vec![v(7)]),
        upd(Some(1), vec![v(3)], vec![v(8)]),
    ];
    let a = acquire(&ex, &plan(), &mut meter(), None).unwrap();
    assert_eq!(a.status, EffectStatus::Exhausted);
    assert_eq!((a.effect, a.hypotheses, a.fitted), (None, None, 0));
    assert_eq!(a.orientations, vec![None, None]);
    // every hypothesis but Keep was tested: Unknown, 2 leaves (n, x), 8 of size 1, 64 of size 2
    assert_eq!(a.tested, 75);
}

#[test]
fn the_most_frequent_arity_is_fitted_ties_to_the_smallest() {
    let ex = vec![
        upd(Some(2), vec![v(1), v(1)], vec![v(3), v(1)]),
        upd(Some(2), vec![v(1)], vec![v(3)]),
    ];
    let a = acquire(&ex, &plan(), &mut meter(), None).unwrap();
    assert_eq!((a.arity, a.fitted), (1, 1));
    assert_eq!(a.orientations, vec![None, Some(vec![0])]);
}

#[test]
fn budgets_are_the_callers() {
    let ex = vec![
        upd(Some(3), vec![v(4)], vec![v(1)]),
        upd(Some(2), vec![v(9)], vec![v(7)]),
    ];
    // expansions: x - n is the 10th hypothesis tested (Unknown, n, x, 4 ADD, then SUB n n, n x, x n)
    let a = acquire(&ex, &plan(), &mut Meter::new(9, 1 << 30), None).unwrap();
    assert_eq!(a.status, EffectStatus::Spent(Spent::Expansions));
    assert_eq!(a.effect, None);
    let mut m = Meter::new(10, 1 << 30);
    let a = acquire(&ex, &plan(), &mut m, None).unwrap();
    assert_eq!(a.status, EffectStatus::Found);
    assert_eq!(
        a.hypotheses.unwrap(),
        vec![set(app(AluOp::Sub, Term::Role(0), Term::Number))]
    );
    assert_eq!(m.expansions, 10);
    let used = m.work.used;
    // steps: every program step on the account
    let a = acquire(&ex, &plan(), &mut Meter::new(1 << 30, used - 1), None).unwrap();
    assert_eq!(a.status, EffectStatus::Spent(Spent::Steps));
    // the hypothesis space and orientations
    let p = EffectPlan {
        max_terms: 10,
        ..plan()
    };
    assert_eq!(
        acquire(&ex, &p, &mut meter(), None),
        Err(EffectError::Terms)
    );
    let two = vec![upd(Some(1), vec![v(1), v(1)], vec![v(2), v(1)])];
    let p = EffectPlan {
        max_orientations: 1,
        ..plan()
    };
    assert_eq!(
        acquire(&two, &p, &mut meter(), None),
        Err(EffectError::Orientations)
    );
    // a smaller term bound
    let p = EffectPlan {
        max_size: 0,
        ..plan()
    };
    assert_eq!(
        acquire(&ex, &p, &mut meter(), None).unwrap().status,
        EffectStatus::Exhausted
    );
    // a program allowance too small for its terms is the plan's error, not a spent account
    let p = EffectPlan {
        steps: StepBound {
            base: 1,
            per_unit: 0,
            max: 1,
        },
        ..plan()
    };
    assert!(matches!(
        acquire(&ex, &p, &mut meter(), None),
        Err(EffectError::Program(_))
    ));
}

/// A number too large for the ALU, in a candidate tried before the one that fits, means that the
/// candidate does not fit that example, as a full store does; the search goes on (review F3).
#[test]
fn a_candidate_too_large_for_the_alu_does_not_fit_and_the_search_goes_on() {
    let big = 1i64 << 20;
    let ex = |x: i64| Transition {
        n: Some(BigInt::from(big)),
        before: vec![v(x)],
        observation: Observation::After(vec![v(x + big)]),
    };
    let examples = vec![ex(1), ex(2), ex(3)];
    let p = |ops: Vec<AluOp>| EffectPlan {
        ops,
        max_size: 1,
        limits: Limits::bounded(30, 4096),
        ..plan()
    };
    let add = acquire(&examples, &p(vec![AluOp::Add]), &mut meter(), None).unwrap();
    assert_eq!(add.status, EffectStatus::Found);
    // MUL(n, n) = 2^40 is beyond 30 bits: refused on every example, then ADD fits
    let both = acquire(
        &examples,
        &p(vec![AluOp::Mul, AluOp::Add]),
        &mut meter(),
        None,
    )
    .unwrap();
    assert_eq!(both.status, EffectStatus::Found);
    assert_eq!(both.effect, add.effect);
}

#[test]
fn malformed_requests_are_refused() {
    assert_eq!(
        acquire(&[], &plan(), &mut meter(), None),
        Err(EffectError::NoExamples)
    );
    let mixed = vec![
        upd(Some(1), vec![v(1)], vec![v(2)]),
        ask(Some(1), vec![v(1)], 1),
    ];
    assert_eq!(
        acquire(&mixed, &plan(), &mut meter(), None),
        Err(EffectError::MixedKinds)
    );
    let shape = vec![upd(Some(1), vec![v(1)], vec![])];
    assert_eq!(
        acquire(&shape, &plan(), &mut meter(), None),
        Err(EffectError::Shape(0))
    );
    let none = vec![upd(Some(1), vec![], vec![])];
    assert_eq!(
        acquire(&none, &plan(), &mut meter(), None),
        Err(EffectError::Arity(0))
    );
    let p = EffectPlan {
        ops: vec![AluOp::Add, AluOp::Neg],
        ..plan()
    };
    let ex = vec![upd(Some(1), vec![v(1)], vec![v(2)])];
    assert_eq!(
        acquire(&ex, &p, &mut meter(), None),
        Err(EffectError::Operator(AluOp::Neg))
    );
}

#[test]
fn a_cancelled_search_says_so() {
    let ex = vec![upd(Some(1), vec![v(3)], vec![v(7)])];
    let cancel = AtomicBool::new(true);
    let a = acquire(&ex, &plan(), &mut meter(), Some(&cancel)).unwrap();
    assert_eq!(a.status, EffectStatus::Cancelled);
}

#[test]
fn the_json_request_path_runs_the_stage() {
    let req = json!({
        "effect": {"ops": ["ADD", "SUB"], "max_size": 2, "max_terms": 1000, "max_orientations": 2,
                   "steps": {"base": 16, "per_unit": 0, "max": 16}, "store_bits": 65536,
                   "result_bits": 256, "work_bits": 512},
        "budget": {"max_expansions": 100000, "max_steps": 10000000},
        "examples": [
            {"n": 2, "before": [5, 1], "after": [3, 3]},
            {"n": 4, "before": [0, 9], "after": [4, 5]},
            {"n": null, "before": ["absent", null], "answer": 1}
        ]
    });
    // mixed kinds are refused
    assert!(run_request(&req, Arc::new(AtomicBool::new(false))).is_err());
    let mut req = req;
    req["examples"].as_array_mut().unwrap().pop();
    let out = run_request(&req, Arc::new(AtomicBool::new(false))).unwrap();
    assert_eq!(out["status"], "found");
    assert_eq!(out["kind"], "update");
    assert_eq!(
        out["hypotheses"],
        json!([["ADD", "n", "r0"], ["SUB", "r1", "n"]])
    );
    assert_eq!(out["orientations"], json!([[1, 0], [0, 1]]));
    assert_eq!(out["effect"]["arity"], 2);
    assert_eq!(out["capabilities"].as_object().unwrap().len(), 2);
    // an unknown field is refused
    req["effect"]["extra"] = json!(1);
    assert!(run_request(&req, Arc::new(AtomicBool::new(false))).is_err());
}

#[test]
fn terms_round_trip_through_their_json_form() {
    use qlm_synth::effect::json::{term_from_json, term_json};
    let t = app(
        AluOp::Sub,
        app(AluOp::Add, Term::Number, Term::Role(1)),
        Term::Role(0),
    );
    assert_eq!(term_json(&t), json!(["SUB", ["ADD", "n", "r1"], "r0"]));
    assert_eq!(term_from_json(&term_json(&t), 8).unwrap(), t);
    assert!(term_from_json(&term_json(&t), 1).is_err(), "depth bound");
    for bad in [
        json!("x"),
        json!("r"),
        json!("r-1"),
        json!(["NOT", "n", "n"]),
        json!(["ADD", "n"]),
        json!(3),
    ] {
        assert!(term_from_json(&bad, 8).is_err(), "{bad}");
    }
}

#[test]
fn a_bare_input_effect_has_a_json_form() {
    // "own": the state becomes n, a program that is one register copy (written as op COPY)
    let req = json!({
        "effect": {"ops": ["ADD", "SUB"], "max_size": 2, "max_terms": 1000, "max_orientations": 2,
                   "steps": {"base": 16, "per_unit": 0, "max": 16}, "store_bits": 65536,
                   "result_bits": 256, "work_bits": 512},
        "budget": {"max_expansions": 1_000_000, "max_steps": 1_000_000},
        "examples": [{"n": 4, "before": [7], "after": [4]}, {"n": 2, "before": ["absent"], "after": [2]}],
    });
    let out = run_request(&req, Arc::new(AtomicBool::new(false))).unwrap();
    assert_eq!(out["status"], "found");
    assert_eq!(out["hypotheses"], json!(["n"]));
    let library = qlm_synth::json::capabilities(&out).unwrap();
    let e = qlm_program::effect::json::effect_from_json(&out["effect"], &library).unwrap();
    let want = Term::Number.compile(1, plan().steps).unwrap();
    assert_eq!(e.updates, vec![Update::Set(want)]);
    let caps = qlm_synth::json::capabilities_json(&library).unwrap();
    assert!(caps.to_string().contains("\"COPY\""));
    assert_eq!(
        qlm_synth::json::capabilities(&json!({ "capabilities": caps }))
            .unwrap()
            .len(),
        1
    );
}
