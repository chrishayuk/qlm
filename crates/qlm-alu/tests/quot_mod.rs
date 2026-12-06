//! `QUOT` and `MOD` are Euclidean: for `b != 0`, `a = b*q + r` with `0 <= r < |b|`, for every
//! combination of signs; a zero divisor is an error. (The standard definition for the engine and
//! its references.)

use qlm_alu::{Alu, AluError, AluOp, BigInt, Limits, Value};

fn int(v: i64) -> Value {
    Value::Int(BigInt::from(v))
}

fn quot_mod(alu: &Alu, a: &BigInt, b: &BigInt) -> (BigInt, BigInt) {
    let args = [Value::Int(a.clone()), Value::Int(b.clone())];
    match (alu.apply(AluOp::Quot, &args), alu.apply(AluOp::Mod, &args)) {
        (Ok(Value::Int(q)), Ok(Value::Int(r))) => (q, r),
        other => panic!("{a} {b}: {other:?}"),
    }
}

#[test]
fn the_four_sign_cases() {
    let alu = Alu::new(Limits::unbounded());
    for (a, b, q, r) in [(7, 3, 2, 1), (-7, 3, -3, 2), (7, -3, -2, 1), (-7, -3, 3, 2)] {
        let got = quot_mod(&alu, &BigInt::from(a), &BigInt::from(b));
        assert_eq!(got, (BigInt::from(q), BigInt::from(r)), "{a} {b}");
    }
}

#[test]
fn identity_bounds_and_uniqueness_on_a_grid() {
    let alu = Alu::new(Limits::unbounded());
    let zero = BigInt::from(0);
    let mut checked = 0;
    for a in -60i64..=60 {
        for b in (-60i64..=60).filter(|b| *b != 0) {
            let (q, r) = quot_mod(&alu, &BigInt::from(a), &BigInt::from(b));
            assert_eq!(BigInt::from(b) * &q + &r, BigInt::from(a), "{a} {b}");
            assert!(r >= zero && r < BigInt::from(b.abs()), "{a} {b}: r = {r}");
            // no other quotient leaves a remainder in range
            for other in [&q - 1, &q + 1] {
                let rest = BigInt::from(a) - BigInt::from(b) * other;
                assert!(rest < zero || rest >= BigInt::from(b.abs()), "{a} {b}");
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 121 * 120);
}

#[test]
fn large_values_of_every_sign() {
    let alu = Alu::new(Limits::unbounded());
    let big = BigInt::from(1) << 200usize;
    let zero = BigInt::from(0);
    for a in [&big + 12345, -(&big) - 12345] {
        for b in [
            BigInt::from(1_000_003),
            BigInt::from(-1_000_003),
            &big - 1,
            1 - &big,
        ] {
            let (q, r) = quot_mod(&alu, &a, &b);
            assert_eq!(&b * &q + &r, a);
            let size = if b < zero { -b.clone() } else { b.clone() };
            assert!(r >= zero && r < size);
        }
    }
}

#[test]
fn a_zero_divisor_is_undefined_for_every_dividend() {
    let alu = Alu::new(Limits::unbounded());
    for a in [-7, 0, 7] {
        for op in [AluOp::Quot, AluOp::Mod] {
            let got = alu.apply(op, &[int(a), int(0)]);
            assert_eq!(got, Err(AluError::DivisionByZero { op }), "{a}");
        }
    }
}
