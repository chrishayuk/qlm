//! The search evaluator against the exact ALU: wherever the evaluator returns a value, the ALU
//! returns the same value; wherever it returns `None`, the ALU fails or the result leaves i64.

mod common;
use common::Gen;
use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_synth::eval::{apply, SUPPORTED};

fn edge_values() -> Vec<i64> {
    vec![
        0,
        1,
        -1,
        2,
        -2,
        7,
        -7,
        i64::MAX,
        i64::MIN,
        i64::MAX - 1,
        i64::MIN + 1,
        1 << 32,
        -(1 << 32),
    ]
}

#[test]
fn evaluator_agrees_with_alu() {
    let alu = Alu::new(Limits::unbounded());
    let mut g = Gen(17);
    let mut values = edge_values();
    values.extend((0..200).map(|_| g.next_u64() as i64));
    values.extend((0..200).map(|_| g.range(-50, 50)));
    let (mut agreed, mut refused) = (0, 0);
    for &op in &SUPPORTED {
        for &x in &values {
            for &y in &values {
                let exact = alu.apply(
                    op,
                    &[Value::Int(BigInt::from(x)), Value::Int(BigInt::from(y))],
                );
                match apply(op, x, y) {
                    Some(v) => {
                        assert_eq!(exact, Ok(Value::Int(BigInt::from(v))), "{op:?} {x} {y}");
                        agreed += 1;
                    }
                    None => {
                        let fits = matches!(&exact, Ok(Value::Int(v)) if i64::try_from(v).is_ok());
                        assert!(
                            !fits,
                            "{op:?} {x} {y}: evaluator refused an i64 result {exact:?}"
                        );
                        refused += 1;
                    }
                }
            }
        }
    }
    assert!(agreed > 500_000 && refused > 0, "{agreed} {refused}");
}

#[test]
fn unsupported_operations_are_refused() {
    for op in [AluOp::Div, AluOp::Neg, AluOp::Eq, AluOp::Lt, AluOp::And] {
        assert_eq!(apply(op, 6, 3), None, "{op:?}");
    }
}
