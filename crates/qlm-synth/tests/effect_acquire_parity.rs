//! Parity of effect acquisition (`qlm_synth::effect`) with MID-SEM-001's `acquire_effect` (the Python
//! reference).
//!
//! The fixture (`fixtures/sem001_effect_acquire.json`) holds, for each of the 11 operations SEM-001
//! learns from its training packs (learners A, B, C, seed 0, n = 50), the 50 examples `acquire_effect`
//! received, stripped of all text (participants are positions in order of mention; a missing key is an
//! absent state, `null` unknown), and the reference's result: the terms, the orientation chosen per
//! example and the count fitted. The generator re-ran the reference on the stripped form and got the
//! same result. Each operation's effect must also have the id of the effect the step-1 fixture
//! (`qlm-block`'s `sem001_effects.json`) holds for it, built the same way.

use qlm_alu::{AluOp, BigInt, Limits};
use qlm_program::effect::{Effect, Term, Update};
use qlm_program::graph::StepBound;
use qlm_synth::budget::Meter;
use qlm_synth::effect::order::Hypothesis;
use qlm_synth::effect::{
    acquire, EffectPlan, EffectStatus, Kind, Observation, RoleState, Transition,
};
use serde_json::Value;

const FIXTURE: &str = include_str!("fixtures/sem001_effect_acquire.json");
const STEP1: &str = include_str!("../../qlm-block/tests/fixtures/sem001_effects.json");

const STEPS: StepBound = StepBound {
    base: 16,
    per_unit: 0,
    max: 16,
};

fn plan() -> EffectPlan {
    EffectPlan {
        ops: vec![AluOp::Add, AluOp::Sub],
        max_size: 2,
        max_terms: 1000,
        max_orientations: 2,
        steps: STEPS,
        store_bits: 1 << 16,
        limits: Limits::bounded(256, 512),
    }
}

fn term(v: &Value) -> Term {
    match v {
        Value::String(s) if s == "n" => Term::Number,
        Value::String(s) if s == "x" => Term::Role(0),
        Value::String(s) if s == "y" => Term::Role(1),
        Value::Array(a) if a.len() == 3 => Term::Apply(
            match a[0].as_str().unwrap() {
                "ADD" => AluOp::Add,
                "SUB" => AluOp::Sub,
                o => panic!("operator {o}"),
            },
            Box::new(term(&a[1])),
            Box::new(term(&a[2])),
        ),
        other => panic!("term {other}"),
    }
}

fn hypothesis(v: &Value) -> Hypothesis {
    match v.as_str() {
        Some("KEEP") => Hypothesis::Keep,
        Some("UNKNOWN") => Hypothesis::Unknown,
        _ => Hypothesis::Set(term(v)),
    }
}

/// The step-1 fixture's construction of an effect from the reference's terms.
fn effect_of(kind: &str, arity: usize, terms: &[Value]) -> Effect {
    if kind == "query" {
        return Effect {
            arity,
            updates: vec![Update::Keep; arity],
            query: Some(term(&terms[0]).compile(arity, STEPS).unwrap()),
        };
    }
    Effect {
        arity,
        updates: (terms.iter())
            .map(|h| match h.as_str() {
                Some("KEEP") => Update::Keep,
                Some("UNKNOWN") => Update::Unknown,
                _ => Update::Set(term(h).compile(arity, STEPS).unwrap()),
            })
            .collect(),
        query: None,
    }
}

fn state(v: Option<&Value>) -> RoleState {
    match v {
        None => RoleState::Absent,
        Some(Value::Null) => RoleState::Unknown,
        Some(x) => RoleState::Value(BigInt::from(x.as_i64().unwrap())),
    }
}

fn transition(v: &Value) -> Transition {
    let roles = v["roles"].as_u64().unwrap() as usize;
    let states = |m: &Value| (0..roles).map(|i| state(m.get(i.to_string()))).collect();
    Transition {
        n: v["n"].as_i64().map(BigInt::from),
        before: states(&v["before"]),
        observation: match v.get("answer") {
            Some(a) => Observation::Answer(BigInt::from(a.as_i64().unwrap())),
            None => Observation::After(states(&v["after"])),
        },
    }
}

#[test]
fn every_effect_orientation_and_count_matches_the_reference() {
    let doc: Value = serde_json::from_str(FIXTURE).unwrap();
    let step1: Value = serde_json::from_str(STEP1).unwrap();
    let ops = doc["ops"].as_array().unwrap();
    assert_eq!(ops.len(), 11);
    let (mut effects, mut orientations, mut swapped) = (0, 0, 0);
    for op in ops {
        let name = op["op"].as_str().unwrap();
        let r = &op["result"];
        let examples: Vec<Transition> = op["examples"]
            .as_array()
            .unwrap()
            .iter()
            .map(transition)
            .collect();
        assert_eq!(examples.len(), 50, "{name}");
        let mut meter = Meter::new(1 << 40, 1 << 40);
        let a = acquire(&examples, &plan(), &mut meter, None).unwrap();
        assert_eq!(a.status, EffectStatus::Found, "{name}");
        let kind = r["kind"].as_str().unwrap();
        assert_eq!(
            a.kind,
            if kind == "query" {
                Kind::Query
            } else {
                Kind::Update
            },
            "{name}"
        );
        assert_eq!(a.arity as u64, r["arity"].as_u64().unwrap(), "{name}");
        let terms = r["terms"].as_array().unwrap();
        let want: Vec<Hypothesis> = terms.iter().map(hypothesis).collect();
        assert_eq!(a.hypotheses.as_ref().unwrap(), &want, "{name}: terms");
        let want_or: Vec<Option<Vec<usize>>> =
            serde_json::from_value(r["orientations"].clone()).unwrap();
        assert_eq!(a.orientations, want_or, "{name}: orientations");
        assert_eq!(
            a.fitted as u64,
            r["fitted"].as_u64().unwrap(),
            "{name}: count"
        );
        // the effect is the one the step-1 fixture holds for this operation, built the same way
        let built = effect_of(kind, a.arity, terms);
        let effect = a.effect.as_ref().unwrap();
        assert_eq!(effect, &built, "{name}");
        let s1 = (step1["effects"].as_array().unwrap().iter())
            .find(|e| e["op"] == op["op"])
            .unwrap_or_else(|| panic!("{name} in the step-1 fixture"));
        let s1 = effect_of(
            s1["kind"].as_str().unwrap(),
            s1["arity"].as_u64().unwrap() as usize,
            s1["terms"].as_array().unwrap(),
        );
        assert_eq!(effect.id().unwrap(), s1.id().unwrap(), "{name}: id");
        effects += 1;
        orientations += a.orientations.iter().flatten().count();
        swapped += (a.orientations.iter().flatten())
            .filter(|o| o.iter().enumerate().any(|(i, p)| i != *p))
            .count();
    }
    assert_eq!((effects, orientations), (11, 550));
    // the latent assignment matters: 134 examples bind their participants in the other order
    assert_eq!(swapped, 134);
}
