//! Parity of the engine's effects with MID-SEM-001's `apply_effect` (the Python reference).
//!
//! The fixture (`fixtures/sem001_effects.json`) holds the effects SEM-001 acquires from its training packs,
//! one per operation, and seeded cases: before-states of the bound roles (a count, `null` for unknown, a
//! missing key for absent), `n`, and the reference's output (the after-states, the answer, or `null` when
//! undefined). Each case is applied on a fresh working graph and compared.

mod effects_support;

use effects_support::*;
use qlm_alu::AluOp;
use qlm_block::effects::{apply, current_state, Applied, EffectCapability, Refusal, State};
use qlm_program::effect::{Effect, Term, Update};
use qlm_program::modes::Mode as Execution;
use qlm_synth::task::{Frame, Task, Vocabulary};
use qlm_synth::term::{self as synth_term, Arena, Operator};
use serde_json::Value;

const FIXTURE: &str = include_str!("fixtures/sem001_effects.json");

fn term(v: &Value) -> Term {
    match v {
        Value::String(s) if s == "n" => Term::Number,
        Value::String(s) if s == "x" => Term::Role(0),
        Value::String(s) if s == "y" => Term::Role(1),
        Value::Array(a) if a.len() == 3 => {
            let op = match a[0].as_str().unwrap() {
                "ADD" => AluOp::Add,
                "SUB" => AluOp::Sub,
                o => panic!("operator {o}"),
            };
            app(op, term(&a[1]), term(&a[2]))
        }
        other => panic!("term {other}"),
    }
}

fn effect(v: &Value) -> Effect {
    let arity = v["arity"].as_u64().unwrap() as usize;
    let terms = v["terms"].as_array().unwrap();
    if v["kind"] == "query" {
        return Effect {
            arity,
            updates: vec![Update::Keep; arity],
            query: Some(term(&terms[0]).compile(arity, STEPS).unwrap()),
        };
    }
    let updates = terms
        .iter()
        .map(|h| match h.as_str() {
            Some("KEEP") => Update::Keep,
            Some("UNKNOWN") => Update::Unknown,
            _ => Update::Set(term(h).compile(arity, STEPS).unwrap()),
        })
        .collect();
    Effect {
        arity,
        updates,
        query: None,
    }
}

/// The term in qlm-synth's arena (arguments before what uses them), for lowering by the term stage.
fn in_arena(t: &Term, a: &mut Arena) -> u32 {
    match t {
        Term::Number => a.leaf(synth_term::Term::Input(0)),
        Term::Role(i) => a.leaf(synth_term::Term::Input(i + 1)),
        Term::Apply(op, x, y) => {
            let (x, y) = (in_arena(x, a), in_arena(y, a));
            a.apply(Operator::Alu(*op), &[x, y])
        }
    }
}

fn state(v: Option<&Value>) -> State {
    match v {
        None => State::Absent,
        Some(Value::Null) => State::Unknown,
        Some(x) => State::Value(x.as_i64().unwrap()),
    }
}

#[test]
fn programs_are_the_term_stages_lowering() {
    let doc: Value = serde_json::from_str(FIXTURE).unwrap();
    let mut checked = 0;
    for e in doc["effects"].as_array().unwrap() {
        let arity = e["arity"].as_u64().unwrap() as usize;
        let task = Task {
            frame: Frame {
                data: arity + 2,
                constants: vec![],
            },
            vocabulary: Vocabulary {
                ops: vec![AluOp::Add, AluOp::Sub],
                read: false,
            },
            output: arity + 1,
            further: vec![],
        };
        for h in e["terms"].as_array().unwrap() {
            if !h.is_array() {
                continue;
            }
            let t = term(h);
            let mut arena = Arena::default();
            let root = in_arena(&t, &mut arena);
            let lowered = synth_term::lower(&task, &arena, &[], root).unwrap();
            let op = t.compile(arity, STEPS).unwrap();
            assert_eq!(op.graph, lowered.graph, "{t:?}");
            assert_eq!(op.data, lowered.frame.data, "{t:?}");
            checked += 1;
        }
    }
    assert_eq!(checked, 9);
}

#[test]
fn sem001_apply_effect_parity() {
    let doc: Value = serde_json::from_str(FIXTURE).unwrap();
    let caps: Vec<(String, EffectCapability)> = (doc["effects"].as_array().unwrap().iter())
        .map(|e| {
            let cap = EffectCapability::new(effect(e), Execution::Acquired).unwrap();
            (e["op"].as_str().unwrap().to_string(), cap)
        })
        .collect();
    let alu = alu();
    let (mut cases, mut matched, mut updates, mut answers, mut undefined) = (0, 0, 0, 0, 0);
    let mut mismatches = Vec::new();
    for c in doc["cases"].as_array().unwrap() {
        cases += 1;
        let cap = &caps
            .iter()
            .find(|(op, _)| op == c["op"].as_str().unwrap())
            .unwrap()
            .1;
        let arity = cap.effect.arity;
        let before: Vec<State> = (0..arity)
            .map(|i| state(c["before"].get(i.to_string())))
            .collect();
        let (mut g, t) = graph();
        let ents = entities(&mut g, &t, &before);
        let print = fingerprint(&g);
        let n = c["n"].as_i64().unwrap();
        let got = apply(&mut g, &t, cap, &ents, n, bounds(&alu));
        let now: Vec<State> = ents
            .iter()
            .map(|&e| current_state(&g, &t, e).unwrap())
            .collect();
        let ok = match (&c["expected"], &got) {
            (Value::Null, Err(Refusal::Unread { .. } | Refusal::Negative { .. })) => {
                undefined += 1;
                fingerprint(&g) == print
            }
            (exp, Ok(Applied::Answer { value, .. })) if exp.get("answer").is_some() => {
                answers += 1;
                exp["answer"].as_i64() == Some(*value) && now == before
            }
            (exp, Ok(Applied::Event { .. })) if exp.get("after").is_some() => {
                updates += 1;
                let after: Vec<State> = (0..arity)
                    .map(|i| state(exp["after"].get(i.to_string())))
                    .collect();
                now == after
            }
            _ => false,
        };
        if ok {
            matched += 1;
        } else {
            mismatches.push(format!("{c} -> {got:?} {now:?}"));
        }
    }
    println!(
        "SEM-001 effect parity: {matched}/{cases} match ({updates} updates, {answers} answers, {undefined} undefined); {} effects",
        caps.len()
    );
    assert!(mismatches.is_empty(), "{mismatches:#?}");
    assert_eq!((cases, caps.len()), (440, 11));
}
