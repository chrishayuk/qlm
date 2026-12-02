//! The ALU against an independent reference: i128 arithmetic and a hand-written rational
//! (cross-multiplication and Euclid's gcd), on operands small enough that i128 cannot overflow.

mod common;
use common::Rng;
use qlm_alu::{Alu, AluError, AluOp, Limits, Value};

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Reference rational in lowest terms with positive denominator.
#[derive(Clone, Copy, Debug, PartialEq)]
struct R(i128, i128);

impl R {
    fn new(n: i128, d: i128) -> R {
        assert!(d != 0);
        let g = gcd(n, d).max(1);
        let s = if d < 0 { -1 } else { 1 };
        R(s * n / g, s * d / g)
    }
    fn value(self) -> Value {
        Value::ratio(self.0, self.1).unwrap()
    }
}

fn operand(rng: &mut Rng) -> R {
    // Half integers, half rationals; magnitudes that keep every reference product in i128.
    let n = rng.range(1 << 30) as i128;
    if rng.next_u64().is_multiple_of(2) {
        R::new(n, 1)
    } else {
        let d = rng.range(1 << 20) as i128;
        R::new(n, if d == 0 { 1 } else { d })
    }
}

#[test]
fn numeric_ops_match_the_reference() {
    let alu = Alu::new(Limits::unbounded());
    let mut rng = Rng::new(0x0051_7eed);
    for case in 0..20_000 {
        let (a, b) = (operand(&mut rng), operand(&mut rng));
        let (va, vb) = (a.value(), b.value());
        let expect = |r: R| Ok(r.value());
        assert_eq!(
            alu.apply(AluOp::Add, &[va.clone(), vb.clone()]),
            expect(R::new(a.0 * b.1 + b.0 * a.1, a.1 * b.1)),
            "case {case}"
        );
        assert_eq!(
            alu.apply(AluOp::Sub, &[va.clone(), vb.clone()]),
            expect(R::new(a.0 * b.1 - b.0 * a.1, a.1 * b.1)),
            "case {case}"
        );
        assert_eq!(
            alu.apply(AluOp::Mul, &[va.clone(), vb.clone()]),
            expect(R::new(a.0 * b.0, a.1 * b.1)),
            "case {case}"
        );
        assert_eq!(
            alu.apply(AluOp::Neg, std::slice::from_ref(&va)),
            expect(R::new(-a.0, a.1)),
            "case {case}"
        );
        if b.0 == 0 {
            assert_eq!(
                alu.apply(AluOp::Div, &[va.clone(), vb.clone()]),
                Err(AluError::DivisionByZero { op: AluOp::Div })
            );
        } else {
            assert_eq!(
                alu.apply(AluOp::Div, &[va.clone(), vb.clone()]),
                expect(R::new(a.0 * b.1, a.1 * b.0)),
                "case {case}"
            );
        }
        let lhs = a.0 * b.1;
        let rhs = b.0 * a.1;
        assert_eq!(
            alu.apply(AluOp::Lt, &[va.clone(), vb.clone()]),
            Ok(Value::Bool(lhs < rhs)),
            "case {case}"
        );
        assert_eq!(
            alu.apply(AluOp::Gt, &[va.clone(), vb.clone()]),
            Ok(Value::Bool(lhs > rhs)),
            "case {case}"
        );
        assert_eq!(
            alu.apply(AluOp::Eq, &[va.clone(), vb.clone()]),
            Ok(Value::Bool(lhs == rhs)),
            "case {case}"
        );
        assert_eq!(
            alu.apply(AluOp::Eq, &[va.clone(), va.clone()]),
            Ok(Value::Bool(true)),
            "case {case}"
        );
    }
}

#[test]
fn euclidean_integer_ops_match_the_reference() {
    let alu = Alu::new(Limits::unbounded());
    let mut rng = Rng::new(0x00e0_c11d);
    for case in 0..20_000 {
        let a = rng.range(i64::MAX / 2) as i128;
        let b = match case % 4 {
            0 => rng.range(9) as i128, // small divisors, including 0 and negatives
            _ => rng.range(i64::MAX / 2) as i128,
        };
        let (va, vb) = (Value::int(a), Value::int(b));
        if b == 0 {
            for op in [AluOp::Quot, AluOp::Mod] {
                assert_eq!(
                    alu.apply(op, &[va.clone(), vb.clone()]),
                    Err(AluError::DivisionByZero { op })
                );
            }
            continue;
        }
        let (q, r) = (a.div_euclid(b), a.rem_euclid(b));
        assert!(0 <= r && r < b.abs() && a == b * q + r);
        assert_eq!(
            alu.apply(AluOp::Quot, &[va.clone(), vb.clone()]),
            Ok(Value::int(q)),
            "case {case}: {a} quot {b}"
        );
        assert_eq!(
            alu.apply(AluOp::Mod, &[va, vb]),
            Ok(Value::int(r)),
            "case {case}: {a} mod {b}"
        );
    }
}

#[test]
fn boolean_ops_match_truth_tables() {
    let alu = Alu::new(Limits::unbounded());
    for a in [false, true] {
        assert_eq!(
            alu.apply(AluOp::Not, &[Value::Bool(a)]),
            Ok(Value::Bool(!a))
        );
        for b in [false, true] {
            assert_eq!(
                alu.apply(AluOp::And, &[Value::Bool(a), Value::Bool(b)]),
                Ok(Value::Bool(a && b))
            );
            assert_eq!(
                alu.apply(AluOp::Or, &[Value::Bool(a), Value::Bool(b)]),
                Ok(Value::Bool(a || b))
            );
            assert_eq!(
                alu.apply(AluOp::Eq, &[Value::Bool(a), Value::Bool(b)]),
                Ok(Value::Bool(a == b))
            );
        }
    }
}
