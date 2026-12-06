//! The search's fast `QUOT` and `MOD` (`qlm_synth::eval::apply`) are the ALU's Euclidean ones: the
//! four sign cases, a grid of every combination of signs, zero divisors, and the edges of `i64`
//! (where the fast evaluator may refuse, and never differs).

use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_synth::eval;

fn exact(op: AluOp, a: i64, b: i64) -> Option<BigInt> {
    let args = [Value::Int(BigInt::from(a)), Value::Int(BigInt::from(b))];
    match Alu::new(Limits::unbounded()).apply(op, &args) {
        Ok(Value::Int(v)) => Some(v),
        _ => None,
    }
}

#[test]
fn the_four_sign_cases() {
    for (a, b, q, r) in [(7, 3, 2, 1), (-7, 3, -3, 2), (7, -3, -2, 1), (-7, -3, 3, 2)] {
        assert_eq!(eval::apply(AluOp::Quot, a, b), Some(q), "{a} {b}");
        assert_eq!(eval::apply(AluOp::Mod, a, b), Some(r), "{a} {b}");
    }
}

#[test]
fn agrees_with_the_alu_on_a_grid_and_at_the_edges() {
    let mut values: Vec<i64> = (-40..=40).collect();
    values.extend([i64::MIN, i64::MIN + 1, i64::MAX - 1, i64::MAX]);
    let (mut same, mut refused) = (0, 0);
    for &a in &values {
        for &b in &values {
            for op in [AluOp::Quot, AluOp::Mod] {
                let (fast, slow) = (eval::apply(op, a, b), exact(op, a, b));
                match fast {
                    Some(v) => {
                        assert_eq!(Some(BigInt::from(v)), slow, "{op:?} {a} {b}");
                        same += 1;
                    }
                    // a refusal is a zero divisor, or a result outside i64 (MIN quot -1)
                    None => {
                        let outside = slow.as_ref().is_some_and(|v| i64::try_from(v).is_err());
                        assert!(b == 0 && slow.is_none() || outside, "{op:?} {a} {b}");
                        refused += 1;
                    }
                }
            }
        }
    }
    assert_eq!((same, refused), (2 * 85 * 84 - 1, 2 * 85 + 1));
}
