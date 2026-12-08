use super::json::{effect_from_json, effect_json};
use super::*;
use qlm_alu::Limits;

const STEPS: StepBound = StepBound {
    base: 16,
    per_unit: 0,
    max: 16,
};

fn alu() -> Alu {
    Alu::new(Limits::bounded(256, 512))
}

fn app(op: AluOp, a: Term, b: Term) -> Term {
    Term::Apply(op, Box::new(a), Box::new(b))
}

fn set(t: &Term, arity: usize) -> Update {
    Update::Set(t.compile(arity, STEPS).unwrap())
}

/// Role 0 gains n, role 1 loses n (both from the snapshot).
fn transfer() -> Effect {
    Effect {
        arity: 2,
        updates: vec![
            set(&app(AluOp::Add, Term::Number, Term::Role(0)), 2),
            set(&app(AluOp::Sub, Term::Role(1), Term::Number), 2),
        ],
        query: None,
    }
}

fn big(v: i64) -> BigInt {
    BigInt::from(v)
}

fn eval(e: &Effect, n: i64, roles: &[Option<i64>], work: u64) -> Result<Outcome, Refusal> {
    let roles: Vec<Option<BigInt>> = roles.iter().map(|r| r.map(big)).collect();
    e.evaluate(&big(n), &roles, &alu(), 1 << 16, &mut Work::new(work))
}

#[test]
fn a_set_term_runs_through_exec() {
    let out = eval(&transfer(), 3, &[Some(5), Some(10)], 100).unwrap();
    assert_eq!(
        out,
        Outcome::Update(vec![Written::Value(big(8)), Written::Value(big(7))])
    );
}

#[test]
fn a_bare_input_compiles_to_one_write() {
    let op = Term::Number.compile(1, STEPS).unwrap();
    assert_eq!(op.graph.nodes.len(), 1);
    let e = Effect {
        arity: 1,
        updates: vec![Update::Set(op)],
        query: None,
    };
    // the role's value is not read: unknown does not matter
    let out = eval(&e, 4, &[None], 100).unwrap();
    assert_eq!(out, Outcome::Update(vec![Written::Value(big(4))]));
}

#[test]
fn a_shared_subterm_is_computed_once() {
    let s = app(AluOp::Add, Term::Number, Term::Role(0));
    let op = app(AluOp::Add, s.clone(), s).compile(1, STEPS).unwrap();
    assert_eq!(op.graph.nodes.len(), 2);
}

#[test]
fn reading_a_role_with_no_value_is_refused_by_role() {
    assert_eq!(
        eval(&transfer(), 3, &[Some(5), None], 100),
        Err(Refusal::Unread { role: 1 })
    );
    assert_eq!(
        eval(&transfer(), 3, &[None, Some(5)], 100),
        Err(Refusal::Unread { role: 0 })
    );
}

#[test]
fn a_negative_result_is_refused() {
    assert_eq!(
        eval(&transfer(), 9, &[Some(5), Some(4)], 100),
        Err(Refusal::Negative { role: Some(1) })
    );
}

#[test]
fn a_query_answers_and_refuses_below_zero() {
    let q = app(AluOp::Sub, Term::Role(0), Term::Role(1));
    let e = Effect {
        arity: 2,
        updates: vec![Update::Keep, Update::Keep],
        query: Some(q.compile(2, STEPS).unwrap()),
    };
    assert_eq!(
        eval(&e, 0, &[Some(9), Some(4)], 100),
        Ok(Outcome::Answer(big(5)))
    );
    assert_eq!(
        eval(&e, 0, &[Some(4), Some(9)], 100),
        Err(Refusal::Negative { role: None })
    );
}

#[test]
fn the_work_bound_is_the_callers() {
    // two programs of one application each: one counted step each (aggregate work counts
    // instructions; HALT is bounded by each call's own allowance)
    assert!(eval(&transfer(), 1, &[Some(1), Some(1)], 2).is_ok());
    assert!(matches!(
        eval(&transfer(), 1, &[Some(1), Some(1)], 1),
        Err(Refusal::Budget(_))
    ));
    let tight = StepBound {
        base: 1,
        per_unit: 0,
        max: 1,
    };
    let e = Effect {
        arity: 1,
        updates: vec![Update::Set(
            app(AluOp::Add, Term::Number, Term::Role(0))
                .compile(1, tight)
                .unwrap(),
        )],
        query: None,
    };
    assert!(matches!(
        eval(&e, 1, &[Some(1)], 100),
        Err(Refusal::Budget(_))
    ));
}

#[test]
fn the_order_of_updates_does_not_change_the_outcome() {
    let mut swapped = transfer();
    swapped.updates.swap(0, 1);
    // the same effect with its roles exchanged, applied to exchanged values
    let a = eval(&transfer(), 3, &[Some(5), Some(10)], 100).unwrap();
    let a = match a {
        Outcome::Update(v) => v,
        _ => unreachable!(),
    };
    let fix = |t: &Term| match t {
        Term::Apply(op, x, y) => {
            let r = |z: &Term| match z {
                Term::Role(i) => Term::Role(1 - i),
                o => o.clone(),
            };
            app(*op, r(x), r(y))
        }
        o => o.clone(),
    };
    let exchanged = Effect {
        arity: 2,
        updates: vec![
            set(&fix(&app(AluOp::Sub, Term::Role(1), Term::Number)), 2),
            set(&fix(&app(AluOp::Add, Term::Number, Term::Role(0))), 2),
        ],
        query: None,
    };
    let b = match eval(&exchanged, 3, &[Some(10), Some(5)], 100).unwrap() {
        Outcome::Update(v) => v,
        _ => unreachable!(),
    };
    assert_eq!(a, vec![b[1].clone(), b[0].clone()]);
}

#[test]
fn malformed_effects_are_refused() {
    let mut e = transfer();
    e.updates.pop();
    assert_eq!(e.check(), Err(EffectError::Updates { arity: 2, given: 1 }));
    let keep = Effect {
        arity: 1,
        updates: vec![Update::Keep],
        query: None,
    };
    assert_eq!(keep.check(), Err(EffectError::NoChange));
    let mut q = transfer();
    q.query = Some(Term::Number.compile(2, STEPS).unwrap());
    assert_eq!(q.check(), Err(EffectError::QueryUpdates));
    assert_eq!(Term::Role(1).compile(1, STEPS), Err(EffectError::Role(1)));
    let wrong = Effect {
        arity: 2,
        updates: vec![set(&Term::Number, 1), Update::Keep],
        query: None,
    };
    assert_eq!(wrong.check(), Err(EffectError::Program(Some(0))));
    assert!(matches!(
        eval(&transfer(), 1, &[Some(1)], 100),
        Err(Refusal::Malformed(_))
    ));
}

/// A constant that is not an integer is refused by `check` (review F2): an unknown constant would
/// otherwise be read as the number or a role (here "role 49" of an effect with one).
#[test]
fn a_constant_that_is_not_an_integer_is_refused() {
    // r2 := r1 + c
    let with = |c: Value| Operation {
        graph: ProgramGraph::new(vec![GraphNode {
            action: Action::Instr(Instr::Apply {
                op: AluOp::Add,
                dst: Reg(2),
                args: vec![Operand::Reg(Reg(1)), Operand::Reg(Reg(3))],
            }),
            control: Control::Always(Some(Next::Halt)),
        }]),
        data: 3,
        constants: vec![c],
        inputs: vec![Reg(0), Reg(1)],
        outputs: vec![Reg(2)],
        steps: STEPS,
        memory: Memory::None,
    };
    let effect = |c: Value| Effect {
        arity: 1,
        updates: vec![Update::Set(with(c))],
        query: None,
    };
    assert_eq!(effect(Value::Int(big(1))).check(), Ok(()));
    assert_eq!(
        eval(&effect(Value::Int(big(1))), 0, &[Some(4)], 100),
        Ok(Outcome::Update(vec![Written::Value(big(5))]))
    );
    for c in [Value::Unknown(SymbolId(50)), Value::Bool(true)] {
        let e = effect(c);
        assert_eq!(e.check(), Err(EffectError::Program(Some(0))));
        assert_eq!(
            eval(&e, 1, &[Some(4)], 100),
            Err(Refusal::Malformed(EffectError::Program(Some(0))))
        );
    }
    // a callee's constants too
    let inner = with(Value::Unknown(SymbolId(1)));
    let outer = Operation {
        graph: ProgramGraph {
            nodes: vec![GraphNode {
                action: Action::Call(crate::graph::Call::new(0, Reg(2), vec![Reg(0), Reg(1)])),
                control: Control::Always(Some(Next::Halt)),
            }],
            operations: vec![inner],
        },
        constants: vec![],
        ..with(Value::Int(big(0)))
    };
    let e = Effect {
        arity: 1,
        updates: vec![Update::Set(outer)],
        query: None,
    };
    assert_eq!(e.check(), Err(EffectError::Program(Some(0))));
}

#[test]
fn identity_is_content() {
    let a = transfer().id().unwrap();
    assert_eq!(a, transfer().id().unwrap());
    let mut b = transfer();
    b.updates[1] = Update::Unknown;
    assert_ne!(a, b.id().unwrap());
    let mut c = transfer();
    c.updates.swap(0, 1);
    assert_ne!(a, c.id().unwrap());
    // never an operation's id
    let op = app(AluOp::Add, Term::Number, Term::Role(0))
        .compile(2, STEPS)
        .unwrap();
    assert_ne!(a, capability::id(&op).unwrap());
}

#[test]
fn json_round_trips_through_the_capability_library() {
    let mut lib = Library::new();
    let e = transfer();
    let id = e.insert_into(&mut lib).unwrap();
    assert_eq!(lib.len(), 2);
    let v = effect_json(&e).unwrap();
    let back = effect_from_json(&v, &lib).unwrap();
    assert_eq!(back.id().unwrap(), id);
    assert_eq!(
        eval(&back, 3, &[Some(5), Some(10)], 100),
        eval(&e, 3, &[Some(5), Some(10)], 100)
    );
    let mut bad = v.clone();
    bad["extra"] = json!(1);
    assert!(effect_from_json(&bad, &lib).is_err());
    assert!(effect_from_json(&v, &Library::new()).is_err());
}

use serde_json::json;

#[test]
fn an_event_without_a_number_refuses_only_programs_that_read_it() {
    let roles = [Some(big(5)), Some(big(4))];
    let mut work = Work::new(100);
    assert_eq!(
        transfer().evaluate_on(None, &roles, &alu(), 1 << 16, &mut work),
        Err(Refusal::NoNumber)
    );
    let q = Effect {
        arity: 2,
        updates: vec![Update::Keep, Update::Keep],
        query: Some(
            app(AluOp::Add, Term::Role(0), Term::Role(1))
                .compile(2, STEPS)
                .unwrap(),
        ),
    };
    assert_eq!(
        q.evaluate_on(None, &roles, &alu(), 1 << 16, &mut work),
        Ok(Outcome::Answer(big(9)))
    );
    // with a number, `evaluate_on` is `evaluate`
    assert_eq!(
        transfer().evaluate_on(Some(&big(3)), &roles, &alu(), 1 << 16, &mut Work::new(100)),
        eval(&transfer(), 3, &[Some(5), Some(4)], 100)
    );
}
