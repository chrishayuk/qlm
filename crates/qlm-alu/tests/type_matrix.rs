//! Every operation applied to every combination of operand kinds (with zero and non-zero numbers),
//! checked against a specification written here independently of the implementation.

use qlm_alu::{Alu, AluError, AluOp, Limits, NodeId, SymbolId, Value, ValueKind};

/// Representative values of each kind; numbers include zero so divisor rules are exercised.
fn samples() -> Vec<Value> {
    vec![
        Value::int(0),
        Value::int(-3),
        Value::ratio(5, 2).unwrap(),
        Value::Bool(true),
        Value::Bool(false),
        Value::Ref(NodeId(1)),
        Value::Ref(NodeId(2)),
        Value::Unknown(SymbolId(0)),
    ]
}

#[derive(Debug, PartialEq)]
enum Expect {
    Ok,
    Type,
    NotInteger,
    DivZero,
    Undetermined,
}

/// The specification, stated per operation family.
fn spec(op: AluOp, args: &[Value]) -> Expect {
    use ValueKind::*;
    let kinds: Vec<ValueKind> = args.iter().map(|v| v.kind()).collect();
    let known: Vec<ValueKind> = kinds.iter().copied().filter(|&k| k != Unknown).collect();
    let numeric = |k: &ValueKind| matches!(k, Int | Rat);
    let in_domain = match op {
        AluOp::Add
        | AluOp::Sub
        | AluOp::Mul
        | AluOp::Div
        | AluOp::Neg
        | AluOp::Lt
        | AluOp::Gt
        | AluOp::Quot
        | AluOp::Mod => known.iter().all(numeric),
        AluOp::And | AluOp::Or | AluOp::Not => known.iter().all(|&k| k == Bool),
        AluOp::Eq => true,
    };
    if !in_domain {
        return Expect::Type;
    }
    if kinds.contains(&Unknown) {
        return Expect::Undetermined;
    }
    if op == AluOp::Eq {
        let same = (numeric(&kinds[0]) && numeric(&kinds[1])) || kinds[0] == kinds[1];
        return if same { Expect::Ok } else { Expect::Type };
    }
    if matches!(op, AluOp::Quot | AluOp::Mod) && kinds.contains(&Rat) {
        return Expect::NotInteger;
    }
    if matches!(op, AluOp::Div | AluOp::Quot | AluOp::Mod) && args[1] == Value::int(0) {
        return Expect::DivZero;
    }
    Expect::Ok
}

fn classify(r: &Result<Value, AluError>) -> Expect {
    match r {
        Ok(_) => Expect::Ok,
        Err(AluError::TypeMismatch { .. }) => Expect::Type,
        Err(AluError::NotInteger { .. }) => Expect::NotInteger,
        Err(AluError::DivisionByZero { .. }) => Expect::DivZero,
        Err(AluError::Undetermined { .. }) => Expect::Undetermined,
        Err(e) => panic!("unexpected error class {e:?}"),
    }
}

#[test]
fn every_op_on_every_kind_combination_follows_the_spec() {
    let alu = Alu::new(Limits::unbounded());
    let s = samples();
    let mut checked = 0;
    for op in AluOp::ALL {
        let combos: Vec<Vec<Value>> = if op.arity() == 1 {
            s.iter().map(|a| vec![a.clone()]).collect()
        } else {
            s.iter()
                .flat_map(|a| s.iter().map(move |b| vec![a.clone(), b.clone()]))
                .collect()
        };
        for args in combos {
            let got = alu.apply(op, &args);
            assert_eq!(
                classify(&got),
                spec(op, &args),
                "{op} {:?} -> {got:?}",
                args
            );
            // Successful results have the kind the operation promises.
            if let Ok(v) = got {
                let boolean = matches!(
                    op,
                    AluOp::Eq | AluOp::Lt | AluOp::Gt | AluOp::And | AluOp::Or | AluOp::Not
                );
                assert_eq!(v.kind() == ValueKind::Bool, boolean, "{op} result kind");
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 11 * 64 + 2 * 8);
}

#[test]
fn wrong_arity_is_rejected_for_every_op() {
    let alu = Alu::new(Limits::unbounded());
    for op in AluOp::ALL {
        for n in 0..4 {
            if n == op.arity() {
                continue;
            }
            let args = vec![Value::int(1); n];
            assert_eq!(
                alu.apply(op, &args),
                Err(AluError::Arity {
                    op,
                    expected: op.arity(),
                    found: n
                })
            );
        }
    }
}
