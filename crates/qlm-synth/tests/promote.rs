//! Promotion of a cycle template into an acquired capability (`qlm_synth::compose`, R12): compile, verify on the
//! caller's cases (a functional test), admit with provenance. Capabilities: MID-CURRICULUM-001's frozen library.
//! The cases' expected outputs come from the test's own reference (n(n+1)/2), on inputs the cycle never saw.

use qlm_alu::{Alu, Limits, Value};
use qlm_program::capability::{Id, Library};
use qlm_program::exec::{call, Work};
use qlm_program::modes::Mode;
use qlm_program::template::{Kind, Ref, Template, TemplateStep, Version};
use qlm_synth::budget::Meter;
use qlm_synth::compose::*;
use qlm_synth::import::library_from_export;
use qlm_synth::json::run_request;
use serde_json::json;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

#[path = "promote/uses.rs"]
mod uses;

fn library() -> (Library, Vec<(String, Id)>) {
    let v: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/curriculum001-library.json")).unwrap();
    let (lib, caps, _) = library_from_export(&v).unwrap();
    (lib, caps.into_iter().map(|c| (c.name, c.id)).collect())
}

fn cap(names: &[(String, Id)], name: &str) -> Id {
    names.iter().find(|(n, _)| n == name).unwrap().1
}

fn invoke(op: Id, operands: Vec<Ref>) -> TemplateStep {
    TemplateStep {
        kind: Kind::Invoke,
        op,
        operands,
    }
}

const S0: Ref = Ref::Step { step: 0, output: 0 };
const S1: Ref = Ref::Step { step: 1, output: 0 };

/// triangular(n) = quotient(multiply(n, add(n, 1)), 2), as the cycle reports it (constants [1, 2]).
fn triangular(names: &[(String, Id)]) -> Template {
    let (mul, add, quo) = (
        cap(names, "arithmetic.multiply"),
        cap(names, "arithmetic.add"),
        cap(names, "arithmetic.quotient"),
    );
    Template {
        steps: vec![
            invoke(add, vec![Ref::Input(0), Ref::Constant(0)]),
            invoke(mul, vec![Ref::Input(0), S0]),
            invoke(quo, vec![S1, Ref::Constant(1)]),
        ],
    }
}

fn constants() -> Vec<Value> {
    vec![Value::int(1), Value::int(2)]
}

/// Fresh inputs (the cycle test used 9) and the reference's outputs.
fn plan() -> VerifyPlan {
    VerifyPlan {
        cases: (0..40)
            .filter(|&n| n != 9)
            .map(|n: i64| Case {
                inputs: vec![Value::int(n)],
                output: Value::int(n * (n + 1) / 2),
            })
            .collect(),
        domain: "integers 0..=39 except 9".into(),
    }
}

fn alu() -> Alu {
    Alu::new(Limits::bounded(4096, 8192))
}

const BOUNDS: CallBounds = CallBounds {
    work: 1 << 16,
    store_bits: 1 << 16,
};

fn promote(t: &Template, lib: &mut Library, plan: &VerifyPlan) -> Result<Promotion, Refusal> {
    let mut meter = Meter::new(u64::MAX, 1 << 30);
    from_template(t, &constants(), lib, plan, &alu(), BOUNDS, &mut meter)
}

#[test]
fn triangular_is_promoted_and_computes_on_fresh_inputs() {
    let (mut lib, names) = library();
    let before = lib.len();
    let t = triangular(&names);
    let p = promote(&t, &mut lib, &plan()).unwrap();
    assert!(p.new);
    assert_eq!(lib.len(), before + 1);
    lib.validate().unwrap();
    // provenance: acquired, composed from the step ids, the template's id, a functional test
    assert_eq!(p.provenance.mode, Mode::Acquired);
    let ids: Vec<Id> = t.steps.iter().map(|s| s.op).collect();
    assert_eq!(p.provenance.composed_from, ids);
    assert_eq!(p.provenance.template, t.id().unwrap());
    let v = &p.provenance.verification;
    assert_eq!(v.kind.label(), "functional test (caller cases)");
    assert_eq!(
        (v.cases, v.domain.as_str()),
        (39, "integers 0..=39 except 9")
    );
    assert_eq!(v.case_set, case_set_id(&plan().cases));
    assert!(v.work > 0);
    // its dependencies are the three step capabilities, stored by id
    let stored: Vec<Id> = (lib.entries())
        .find(|(i, _)| *i == p.id)
        .unwrap()
        .1
        .dependencies
        .clone();
    let mut want = ids.clone();
    want.sort();
    let mut got = stored.clone();
    got.sort();
    assert_eq!(got, want);
    // executed through exec::call, from the library, on inputs no case used (within the step capabilities' own
    // allowances: multiply is acquired as repeated addition)
    let op = lib.get(p.id).unwrap();
    for n in [40i64, 57, 100] {
        let mut w = Work::new(1 << 20);
        let out = call(&op, &[Value::int(n)], &alu(), 1 << 16, None, &mut w).unwrap();
        assert_eq!(out, [Value::int(n * (n + 1) / 2)]);
    }
    // the id is stable across two compilations
    let a = compile(&t, &constants(), &lib).unwrap();
    let b = compile(&t, &constants(), &lib).unwrap();
    assert_eq!(a, b);
    assert_eq!(qlm_program::capability::id(&a.operation).unwrap(), p.id);
}

#[test]
fn equal_templates_give_one_program() {
    // multiply(add(x, 1), add(x, 2)): its two independent steps in either order are one template and one program
    let (mut lib, names) = library();
    let (mul, add) = (
        cap(&names, "arithmetic.multiply"),
        cap(&names, "arithmetic.add"),
    );
    let one = Template {
        steps: vec![
            invoke(add, vec![Ref::Input(0), Ref::Constant(0)]),
            invoke(add, vec![Ref::Input(0), Ref::Constant(1)]),
            invoke(mul, vec![S0, S1]),
        ],
    };
    let other = Template {
        steps: vec![
            invoke(add, vec![Ref::Input(0), Ref::Constant(1)]),
            invoke(add, vec![Ref::Input(0), Ref::Constant(0)]),
            invoke(mul, vec![S1, S0]),
        ],
    };
    assert_eq!(one.id().unwrap(), other.id().unwrap());
    let cases = |n: i64| Case {
        inputs: vec![Value::int(n)],
        output: Value::int((n + 1) * (n + 2)),
    };
    let plan = VerifyPlan {
        cases: (0..10).map(cases).collect(),
        domain: "integers 0..=9".into(),
    };
    let a = promote(&one, &mut lib, &plan).unwrap();
    let b = promote(&other, &mut lib, &plan).unwrap();
    assert_eq!(a.id, b.id);
    assert_eq!((a.new, b.new), (true, false));
    assert_eq!(a.provenance, b.provenance);
}

#[test]
fn an_identical_program_is_not_duplicated() {
    let (mut lib, names) = library();
    let t = triangular(&names);
    let a = promote(&t, &mut lib, &plan()).unwrap();
    let after = lib.clone();
    let b = promote(&t, &mut lib, &plan()).unwrap();
    assert_eq!((a.id, a.new, b.new), (b.id, true, false));
    assert_eq!(lib, after);
}

#[test]
fn promotion_is_deterministic() {
    let run = || {
        let (mut lib, names) = library();
        let p = promote(&triangular(&names), &mut lib, &plan()).unwrap();
        (p, lib)
    };
    assert_eq!(run(), run());
}

/// The refusal, and that the library is unchanged.
fn refused(t: &Template, plan: &VerifyPlan, lib: &mut Library) -> Refusal {
    let before = lib.clone();
    let r = promote(t, lib, plan).unwrap_err();
    assert_eq!(*lib, before, "{r}");
    r
}

#[test]
fn refusals_are_named_and_change_nothing() {
    let (mut lib, names) = library();
    let t = triangular(&names);
    // a mixed template: an effect step is not executable as a program yet
    let mut mixed = t.clone();
    mixed.steps[2].kind = Kind::Effect;
    let r = refused(&mixed, &plan(), &mut lib);
    assert_eq!(
        r,
        Refusal::NotExecutable {
            step: 2,
            kind: Kind::Effect
        }
    );
    assert!(r.to_string().contains("not executable as a program yet"));
    let mut dense = t.clone();
    dense.steps[0].kind = Kind::Dense;
    assert!(matches!(
        refused(&dense, &plan(), &mut lib),
        Refusal::NotExecutable { step: 0, .. }
    ));
    // bad references: a missing constant, a later step, a second output, a state
    for (r, why) in [
        (Ref::Constant(2), "constant 2 of 2"),
        (Ref::Step { step: 2, output: 0 }, "not an earlier step"),
        (Ref::Step { step: 0, output: 1 }, "one result"),
        (
            Ref::State {
                entity: 0,
                version: Version::Initial,
            },
            "state",
        ),
    ] {
        let mut bad = t.clone();
        bad.steps[1].operands[1] = r;
        let got = refused(&bad, &plan(), &mut lib);
        assert!(
            matches!(
                got,
                Refusal::BadRef {
                    step: 1,
                    operand: 1,
                    ..
                }
            ),
            "{got:?}"
        );
        assert!(got.to_string().contains(why), "{got}");
    }
    // an unknown capability id
    let mut unknown = t.clone();
    let missing: Id = "ab".repeat(32).parse().unwrap();
    unknown.steps[1].op = missing;
    assert_eq!(
        refused(&unknown, &plan(), &mut lib),
        Refusal::UnknownCapability {
            step: 1,
            id: missing
        }
    );
    // an arity mismatch
    let mut arity = t.clone();
    arity.steps[0].operands.push(Ref::Input(0));
    assert_eq!(
        refused(&arity, &plan(), &mut lib),
        Refusal::Arity {
            step: 0,
            expected: 2,
            given: 3
        }
    );
    // a dead branch, an empty template
    let mut dead = t.clone();
    dead.steps[1].operands[1] = Ref::Input(0);
    assert_eq!(refused(&dead, &plan(), &mut lib), Refusal::DeadStep(0));
    assert_eq!(
        refused(&Template::default(), &plan(), &mut lib),
        Refusal::Empty
    );
    // a failing case: nothing is inserted
    let mut wrong = plan();
    wrong.cases[5].output = Value::int(-1);
    assert!(matches!(
        refused(&t, &wrong, &mut lib),
        Refusal::Failed { case: 5, .. }
    ));
    // no case; a case of the wrong arity
    let none = VerifyPlan {
        cases: vec![],
        domain: "none".into(),
    };
    assert_eq!(refused(&t, &none, &mut lib), Refusal::NoCases);
    let mut two = plan();
    two.cases[0].inputs.push(Value::int(1));
    assert!(matches!(
        refused(&t, &two, &mut lib),
        Refusal::CaseArity { case: 0, .. }
    ));
}

#[test]
fn the_meter_bounds_verification() {
    let (mut lib, names) = library();
    let before = lib.clone();
    let mut meter = Meter::new(u64::MAX, 50);
    let r = from_template(
        &triangular(&names),
        &constants(),
        &mut lib,
        &plan(),
        &alu(),
        BOUNDS,
        &mut meter,
    )
    .unwrap_err();
    assert!(matches!(r, Refusal::Spent { .. }), "{r:?}");
    assert_eq!(lib, before);
    assert_eq!(meter.steps_left(), 0);
}

#[test]
fn the_json_request_promotes_the_same_capability() {
    let (mut lib, names) = library();
    let t = triangular(&names);
    let cases: Vec<_> = (0..40)
        .filter(|&n| n != 9)
        .map(|n: i64| json!({"inputs": [n], "output": n * (n + 1) / 2}))
        .collect();
    let req = json!({"promote": {
        "template": t.to_json(),
        "constants": [1, 2],
        "capabilities": qlm_synth::json::capabilities_json(&lib).unwrap(),
        "cases": cases,
        "domain": "integers 0..=39 except 9",
        "work": 1 << 16, "store_bits": 1 << 16, "result_bits": 4096, "work_bits": 8192, "max_steps": 1 << 30,
    }});
    let out = run_request(&req, Arc::new(AtomicBool::new(false))).unwrap();
    let p = promote(&t, &mut lib, &plan()).unwrap();
    assert_eq!(out["id"], json!(p.id.to_string()));
    assert_eq!(out["new"], json!(true));
    assert_eq!(out["provenance"], json::provenance_json(&p.provenance));
    assert_eq!(
        out["provenance"]["verification"]["kind"],
        json!("functional test (caller cases)")
    );
    let op = qlm_synth::json::operation_from_json(&out["operation"]).unwrap();
    assert_eq!(qlm_program::capability::id(&op).unwrap(), p.id);
    // refusals are errors that name the reason
    let mut bad = req.clone();
    bad["promote"]["template"][0]["kind"] = json!("effect");
    let e = run_request(&bad, Arc::new(AtomicBool::new(false))).unwrap_err();
    assert!(e.contains("not executable as a program yet"), "{e}");
    let mut extra = req.clone();
    extra["promote"]["extra"] = json!(1);
    assert!(run_request(&extra, Arc::new(AtomicBool::new(false)))
        .unwrap_err()
        .contains("unknown field `extra`"));
}

#[test]
fn a_template_id_is_relative_to_its_constants() {
    // add(x, c0) over constants [1] and over [2]: one template id, two capabilities, told apart by the constants hash
    let (mut lib, names) = library();
    let add = cap(&names, "arithmetic.add");
    let t = Template {
        steps: vec![invoke(add, vec![Ref::Input(0), Ref::Constant(0)])],
    };
    let plan = |k: i64| VerifyPlan {
        cases: (0..10)
            .map(|n: i64| Case {
                inputs: vec![Value::int(n)],
                output: Value::int(n + k),
            })
            .collect(),
        domain: "integers 0..=9".into(),
    };
    let mut run = |k: i64| {
        let mut meter = Meter::new(u64::MAX, 1 << 30);
        let constants = [Value::int(k)];
        from_template(
            &t,
            &constants,
            &mut lib,
            &plan(k),
            &alu(),
            BOUNDS,
            &mut meter,
        )
        .unwrap()
    };
    let (one, two) = (run(1), run(2));
    assert_ne!(one.id, two.id);
    assert!(one.new && two.new);
    assert_eq!(one.provenance.template, two.provenance.template);
    assert_ne!(one.provenance.constants, two.provenance.constants);
    assert_eq!(one.provenance.constants, constants_id(&[Value::int(1)]));
    assert_ne!(
        constants_id(&[Value::int(1), Value::int(2)]),
        constants_id(&[Value::int(2), Value::int(1)])
    );
    assert_eq!(
        json::provenance_json(&one.provenance)["constants"],
        json!(one.provenance.constants.to_string())
    );
}

#[test]
fn a_one_step_wrapper_is_refused_and_a_new_function_is_not() {
    let (mut lib, names) = library();
    let (add, mul) = (
        cap(&names, "arithmetic.add"),
        cap(&names, "arithmetic.multiply"),
    );
    // add(x0, x1): its callee's behaviour under a new id
    let wrapper = Template {
        steps: vec![invoke(add, vec![Ref::Input(0), Ref::Input(1)])],
    };
    let sums = VerifyPlan {
        cases: (0..5)
            .map(|n: i64| Case {
                inputs: vec![Value::int(n), Value::int(3)],
                output: Value::int(n + 3),
            })
            .collect(),
        domain: "pairs".into(),
    };
    let r = refused(&wrapper, &sums, &mut lib);
    assert_eq!(r, Refusal::Wrapper { callee: add });
    assert!(r.to_string().contains(&add.to_string()), "{r}");
    assert!(r.to_string().contains("wrapper"), "{r}");
    // multiply(x0, x0) repeats its input: a new function (squaring), promoted
    let square = Template {
        steps: vec![invoke(mul, vec![Ref::Input(0), Ref::Input(0)])],
    };
    let squares = VerifyPlan {
        cases: (0..8)
            .map(|n: i64| Case {
                inputs: vec![Value::int(n)],
                output: Value::int(n * n),
            })
            .collect(),
        domain: "integers 0..=7".into(),
    };
    assert!(promote(&square, &mut lib, &squares).unwrap().new);
    // add(x, 1): one step with a constant, a new function, promoted (constants() is [1, 2])
    let succ = Template {
        steps: vec![invoke(add, vec![Ref::Input(0), Ref::Constant(0)])],
    };
    let plus_one = VerifyPlan {
        cases: (0..8)
            .map(|n: i64| Case {
                inputs: vec![Value::int(n)],
                output: Value::int(n + 1),
            })
            .collect(),
        domain: "integers 0..=7".into(),
    };
    assert!(promote(&succ, &mut lib, &plus_one).unwrap().new);
}

#[test]
fn graphs_and_templates_share_admission() {
    let (mut lib, names) = library();
    let template = triangular(&names);
    let op = compile(&template, &constants(), &lib).unwrap().operation;
    let before = lib.clone();
    let mut source = Acquisition {
        request: Id::from_bytes([9; 32]),
        search: "term".into(),
        claim: "test inputs".into(),
        steps: 5,
        max_steps: 4,
    };
    let run = |lib: &mut Library, src: &Acquisition, p: &VerifyPlan, n| {
        from_program(&op, src, lib, p, &alu(), BOUNDS, &mut Meter::new(0, n))
    };
    assert!(matches!(
        run(&mut lib, &source, &plan(), 1 << 30),
        Err(Refusal::Acquisition)
    ));
    source.max_steps = 5;
    let mut wrong = plan();
    wrong.cases[0].output = Value::int(999);
    assert!(matches!(
        run(&mut lib, &source, &wrong, 1 << 30),
        Err(Refusal::Failed { case: 0, .. })
    ));
    assert!(matches!(
        run(&mut lib, &source, &plan(), 0),
        Err(Refusal::Spent { cases_done: 0 })
    ));
    assert_eq!(lib, before);
    let graph = run(&mut lib, &source, &plan(), 1 << 30).unwrap();
    assert!(graph.new);
    let other = promote(&template, &mut lib, &plan()).unwrap();
    assert!(!other.new);
    assert_eq!(other.id, graph.id);
    assert_eq!(other.operation, graph.operation);
    assert_eq!(
        graph.provenance["verification"],
        qlm_synth::compose::json::provenance_json(&other.provenance)["verification"]
    );
    source.claim = "a different restriction".into();
    let again = run(&mut lib, &source, &plan(), 1 << 30).unwrap();
    assert_eq!(again.id, graph.id);
    assert_ne!(again.provenance["record_id"], graph.provenance["record_id"]);
}
