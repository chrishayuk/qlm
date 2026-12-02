//! Algebraic laws on large operands (hundreds of digits), using only the ALU itself: these hold
//! for any correct exact implementation, so they test beyond the i128 reference's range.

mod common;
use common::Rng;
use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};

fn big(rng: &mut Rng, words: usize) -> Value {
    let mut x = BigInt::from(0);
    for _ in 0..words {
        x = (x << 64) + BigInt::from(rng.next_u64());
    }
    if rng.next_u64().is_multiple_of(2) {
        x = -x;
    }
    Value::Int(x)
}

fn rat(rng: &mut Rng, words: usize) -> Value {
    let (n, d) = (big(rng, words), big(rng, words));
    match (n, d) {
        (Value::Int(n), Value::Int(d)) if d != BigInt::from(0) => Value::ratio(n, d).unwrap(),
        (n, _) => n,
    }
}

#[test]
fn laws_hold_on_large_operands() {
    let alu = Alu::new(Limits::unbounded());
    let f = |op, args: &[Value]| alu.apply(op, args).unwrap();
    let mut rng = Rng::new(0x1a57);
    for _ in 0..300 {
        let (a, b, c) = (rat(&mut rng, 6), rat(&mut rng, 5), rat(&mut rng, 4));
        // Commutativity and associativity.
        assert_eq!(
            f(AluOp::Add, &[a.clone(), b.clone()]),
            f(AluOp::Add, &[b.clone(), a.clone()])
        );
        assert_eq!(
            f(AluOp::Mul, &[a.clone(), b.clone()]),
            f(AluOp::Mul, &[b.clone(), a.clone()])
        );
        let ab_c = f(
            AluOp::Add,
            &[f(AluOp::Add, &[a.clone(), b.clone()]), c.clone()],
        );
        assert_eq!(
            ab_c,
            f(
                AluOp::Add,
                &[a.clone(), f(AluOp::Add, &[b.clone(), c.clone()])]
            )
        );
        let mab_c = f(
            AluOp::Mul,
            &[f(AluOp::Mul, &[a.clone(), b.clone()]), c.clone()],
        );
        assert_eq!(
            mab_c,
            f(
                AluOp::Mul,
                &[a.clone(), f(AluOp::Mul, &[b.clone(), c.clone()])]
            )
        );
        // Distributivity.
        let lhs = f(
            AluOp::Mul,
            &[a.clone(), f(AluOp::Add, &[b.clone(), c.clone()])],
        );
        let rhs = f(
            AluOp::Add,
            &[
                f(AluOp::Mul, &[a.clone(), b.clone()]),
                f(AluOp::Mul, &[a.clone(), c.clone()]),
            ],
        );
        assert_eq!(lhs, rhs);
        // Inverses.
        assert_eq!(
            f(
                AluOp::Sub,
                &[f(AluOp::Add, &[a.clone(), b.clone()]), b.clone()]
            ),
            a
        );
        assert_eq!(
            f(
                AluOp::Add,
                &[a.clone(), f(AluOp::Neg, std::slice::from_ref(&a))]
            ),
            Value::int(0)
        );
        assert_eq!(
            f(
                AluOp::Mul,
                &[f(AluOp::Div, &[a.clone(), b.clone()]), b.clone()]
            ),
            a
        );
        // Trichotomy.
        let n = [AluOp::Lt, AluOp::Eq, AluOp::Gt]
            .iter()
            .filter(|&&op| f(op, &[a.clone(), b.clone()]) == Value::Bool(true))
            .count();
        assert_eq!(n, 1);
    }
}

#[test]
fn euclidean_identity_on_large_integers() {
    let alu = Alu::new(Limits::unbounded());
    let f = |op, args: &[Value]| alu.apply(op, args).unwrap();
    let mut rng = Rng::new(0xd15c);
    for i in 0..500 {
        let a = big(&mut rng, 8);
        let b = big(&mut rng, 1 + i % 5);
        if b == Value::int(0) {
            continue;
        }
        let (q, r) = (
            f(AluOp::Quot, &[a.clone(), b.clone()]),
            f(AluOp::Mod, &[a.clone(), b.clone()]),
        );
        assert_eq!(
            f(AluOp::Add, &[f(AluOp::Mul, &[b.clone(), q]), r.clone()]),
            a,
            "a = b*q + r"
        );
        assert_eq!(
            f(AluOp::Lt, &[r.clone(), Value::int(0)]),
            Value::Bool(false),
            "r >= 0"
        );
        let abs_b = if f(AluOp::Lt, &[b.clone(), Value::int(0)]) == Value::Bool(true) {
            f(AluOp::Neg, &[b])
        } else {
            b
        };
        assert_eq!(f(AluOp::Lt, &[r, abs_b]), Value::Bool(true), "r < |b|");
    }
}
