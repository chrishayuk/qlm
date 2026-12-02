//! Application of one operation to operand values.

use std::cmp::Ordering;

use num_traits::{Euclid, Zero};

use crate::error::AluError;
use crate::limits::Limits;
use crate::op::AluOp;
use crate::value::{Value, ValueKind};

/// The exact ALU. Stateless apart from its limits; cheap to copy.
#[derive(Clone, Copy, Debug)]
pub struct Alu {
    limits: Limits,
}

/// What an operation accepts, per operand, before any value is looked at.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Domain {
    /// Integers and rationals.
    Numeric,
    /// Integers only (a rational operand is a [`AluError::NotInteger`], not a type mismatch).
    Integer,
    /// Booleans only.
    Boolean,
    /// Any known kind; both operands must then be of compatible kinds.
    Comparable,
}

fn domain(op: AluOp) -> Domain {
    match op {
        AluOp::Add | AluOp::Sub | AluOp::Mul | AluOp::Div | AluOp::Neg | AluOp::Lt | AluOp::Gt => {
            Domain::Numeric
        }
        AluOp::Quot | AluOp::Mod => Domain::Integer,
        AluOp::And | AluOp::Or | AluOp::Not => Domain::Boolean,
        AluOp::Eq => Domain::Comparable,
    }
}

fn admits(d: Domain, k: ValueKind) -> bool {
    match d {
        Domain::Numeric | Domain::Integer => k.is_numeric(),
        Domain::Boolean => k == ValueKind::Bool,
        Domain::Comparable => true,
    }
}

impl Alu {
    pub fn new(limits: Limits) -> Alu {
        Alu { limits }
    }

    pub fn limits(&self) -> Limits {
        self.limits
    }

    /// Applies `op` to `args`. Checks, in order: arity; that every known operand's kind is in the
    /// operation's domain; unknown operands; the work bound; kind compatibility (`Eq`);
    /// integrality (`Quot`, `Mod`); zero divisors; the result bound.
    pub fn apply(&self, op: AluOp, args: &[Value]) -> Result<Value, AluError> {
        if args.len() != op.arity() {
            return Err(AluError::Arity {
                op,
                expected: op.arity(),
                found: args.len(),
            });
        }
        let kinds: Vec<ValueKind> = args.iter().map(Value::kind).collect();
        let d = domain(op);
        if kinds
            .iter()
            .any(|&k| k != ValueKind::Unknown && !admits(d, k))
        {
            return Err(AluError::TypeMismatch { op, found: kinds });
        }
        if let Some(Value::Unknown(symbol)) = args.iter().find(|v| matches!(v, Value::Unknown(_))) {
            return Err(AluError::Undetermined {
                op,
                symbol: *symbol,
            });
        }
        self.check_work(op, args)?;
        let out = match op {
            AluOp::Add | AluOp::Sub | AluOp::Mul | AluOp::Div => {
                self.arith(op, &args[0], &args[1])?
            }
            AluOp::Neg => match &args[0] {
                Value::Int(a) => Value::Int(-a),
                other => Value::from_ratio(-other.as_rational().expect("numeric by domain")),
            },
            AluOp::Quot | AluOp::Mod => {
                let (Value::Int(a), Value::Int(b)) = (&args[0], &args[1]) else {
                    return Err(AluError::NotInteger { op });
                };
                if b.is_zero() {
                    return Err(AluError::DivisionByZero { op });
                }
                Value::Int(if op == AluOp::Quot {
                    a.div_euclid(b)
                } else {
                    a.rem_euclid(b)
                })
            }
            AluOp::Lt | AluOp::Gt => {
                let ord = args[0].numeric_cmp(&args[1]).expect("numeric by domain");
                Value::Bool(
                    ord == if op == AluOp::Lt {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    },
                )
            }
            AluOp::Eq => Value::Bool(match (&args[0], &args[1]) {
                (Value::Bool(a), Value::Bool(b)) => a == b,
                (Value::Ref(a), Value::Ref(b)) => a == b,
                (a, b) if a.kind().is_numeric() && b.kind().is_numeric() => {
                    a.numeric_cmp(b) == Some(Ordering::Equal)
                }
                _ => return Err(AluError::TypeMismatch { op, found: kinds }),
            }),
            AluOp::And | AluOp::Or | AluOp::Not => {
                let b: Vec<bool> = args
                    .iter()
                    .map(|v| matches!(v, Value::Bool(true)))
                    .collect();
                Value::Bool(match op {
                    AluOp::And => b[0] && b[1],
                    AluOp::Or => b[0] || b[1],
                    _ => !b[0],
                })
            }
        };
        self.check_size(op, &out)?;
        Ok(out)
    }

    fn arith(&self, op: AluOp, a: &Value, b: &Value) -> Result<Value, AluError> {
        if let (Value::Int(x), Value::Int(y)) = (a, b) {
            match op {
                AluOp::Add => return Ok(Value::Int(x + y)),
                AluOp::Sub => return Ok(Value::Int(x - y)),
                AluOp::Mul => return Ok(Value::Int(x * y)),
                _ => {}
            }
        }
        let (x, y) = (
            a.as_rational().expect("numeric by domain"),
            b.as_rational().expect("numeric by domain"),
        );
        Ok(Value::from_ratio(match op {
            AluOp::Add => x + y,
            AluOp::Sub => x - y,
            AluOp::Mul => x * y,
            AluOp::Div => {
                if y.is_zero() {
                    return Err(AluError::DivisionByZero { op });
                }
                x / y
            }
            _ => unreachable!("arith is called only for Add, Sub, Mul, Div"),
        }))
    }

    /// Refuses an application whose intermediate quantities could exceed the work bound. The bound
    /// is computed from operand bit lengths alone (cheap), as an upper bound on the largest
    /// integer the operation forms:
    ///
    /// | operation | integers a, c | rationals a/b, c/d |
    /// |---|---|---|
    /// | ADD, SUB | max(a, c) + 1 | max(a + d, c + b) + 1, and b + d |
    /// | MUL | a + c | a + c, b + d |
    /// | DIV | (as rationals) | a + d, b + c |
    /// | LT, GT, EQ | max(a, c) | a + d, c + b (cross-multiplication) |
    /// | QUOT, MOD | max(a, c) | (integers only) |
    /// | NEG | a | max(a, b) |
    ///
    /// (lengths in bits; an integer has denominator length 1.) Boolean and reference operations do
    /// no numeric work and are never refused.
    fn check_work(&self, op: AluOp, args: &[Value]) -> Result<(), AluError> {
        let Some(limit) = self.limits.work_bits() else {
            return Ok(());
        };
        let parts = |v: &Value| -> Option<(u64, u64)> {
            match v {
                Value::Int(i) => Some((i.bits(), 1)),
                Value::Rat(r) => Some((r.get().numer().bits(), r.get().denom().bits())),
                _ => None,
            }
        };
        let need = match (op, args) {
            (AluOp::Neg, [x]) => parts(x).map(|(a, b)| a.max(b)),
            (_, [x, y]) => match (parts(x), parts(y)) {
                (Some((a, b)), Some((c, d))) => {
                    let ints = b == 1 && d == 1;
                    Some(match op {
                        AluOp::Add | AluOp::Sub if ints => a.max(c) + 1,
                        AluOp::Add | AluOp::Sub => ((a + d).max(c + b) + 1).max(b + d),
                        AluOp::Mul => (a + c).max(b + d),
                        AluOp::Div => (a + d).max(b + c),
                        AluOp::Lt | AluOp::Gt | AluOp::Eq if ints => a.max(c),
                        AluOp::Lt | AluOp::Gt | AluOp::Eq => (a + d).max(c + b),
                        _ => a.max(c),
                    })
                }
                _ => None,
            },
            _ => None,
        };
        match need {
            Some(bits) if bits > limit => Err(AluError::WorkExceeded { op, bits, limit }),
            _ => Ok(()),
        }
    }

    fn check_size(&self, op: AluOp, v: &Value) -> Result<(), AluError> {
        match self.limits.result_bits() {
            Some(limit) if v.bits() > limit => Err(AluError::ResultTooLarge {
                op,
                bits: v.bits(),
                limit,
            }),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::{NodeId, SymbolId};

    fn alu() -> Alu {
        Alu::new(Limits::unbounded())
    }
    fn i(v: i64) -> Value {
        Value::int(v)
    }
    fn q(n: i64, d: i64) -> Value {
        Value::ratio(n, d).unwrap()
    }

    #[test]
    fn arithmetic_is_exact_and_canonical() {
        let a = alu();
        assert_eq!(a.apply(AluOp::Div, &[i(7), i(2)]), Ok(q(7, 2)));
        assert_eq!(a.apply(AluOp::Div, &[i(8), i(2)]), Ok(i(4)));
        assert_eq!(a.apply(AluOp::Add, &[q(1, 2), q(1, 2)]), Ok(i(1)));
        assert_eq!(a.apply(AluOp::Mul, &[q(2, 3), i(3)]), Ok(i(2)));
        assert_eq!(a.apply(AluOp::Sub, &[q(1, 3), q(1, 2)]), Ok(q(-1, 6)));
        assert_eq!(a.apply(AluOp::Neg, &[q(1, 3)]), Ok(q(-1, 3)));
    }

    #[test]
    fn euclidean_quot_and_mod() {
        let a = alu();
        for (x, y, qq, r) in [
            (7, 2, 3, 1),
            (-7, 2, -4, 1),
            (7, -2, -3, 1),
            (-7, -2, 4, 1),
            (6, 3, 2, 0),
            (0, 5, 0, 0),
        ] {
            assert_eq!(
                a.apply(AluOp::Quot, &[i(x), i(y)]),
                Ok(i(qq)),
                "quot {x} {y}"
            );
            assert_eq!(a.apply(AluOp::Mod, &[i(x), i(y)]), Ok(i(r)), "mod {x} {y}");
        }
    }

    #[test]
    fn division_by_zero_is_an_error_for_every_divisor_op() {
        let a = alu();
        for op in [AluOp::Div, AluOp::Quot, AluOp::Mod] {
            assert_eq!(
                a.apply(op, &[i(1), i(0)]),
                Err(AluError::DivisionByZero { op })
            );
        }
        assert_eq!(
            a.apply(AluOp::Div, &[q(1, 2), i(0)]),
            Err(AluError::DivisionByZero { op: AluOp::Div })
        );
    }

    #[test]
    fn integer_ops_reject_rationals() {
        assert_eq!(
            alu().apply(AluOp::Mod, &[q(3, 2), i(1)]),
            Err(AluError::NotInteger { op: AluOp::Mod })
        );
    }

    #[test]
    fn no_implicit_coercions() {
        let a = alu();
        assert!(matches!(
            a.apply(AluOp::Add, &[Value::Bool(true), i(1)]),
            Err(AluError::TypeMismatch { .. })
        ));
        assert!(matches!(
            a.apply(AluOp::Eq, &[Value::Bool(true), i(1)]),
            Err(AluError::TypeMismatch { .. })
        ));
        assert!(matches!(
            a.apply(AluOp::Lt, &[Value::Ref(NodeId(1)), Value::Ref(NodeId(2))]),
            Err(AluError::TypeMismatch { .. })
        ));
        assert!(matches!(
            a.apply(AluOp::Not, &[i(0)]),
            Err(AluError::TypeMismatch { .. })
        ));
    }

    #[test]
    fn equality_by_kind() {
        let a = alu();
        assert_eq!(a.apply(AluOp::Eq, &[i(2), q(4, 2)]), Ok(Value::Bool(true)));
        assert_eq!(
            a.apply(AluOp::Eq, &[Value::Ref(NodeId(3)), Value::Ref(NodeId(3))]),
            Ok(Value::Bool(true))
        );
        assert_eq!(
            a.apply(AluOp::Eq, &[Value::Ref(NodeId(3)), Value::Ref(NodeId(4))]),
            Ok(Value::Bool(false))
        );
        assert_eq!(
            a.apply(AluOp::Eq, &[Value::Bool(false), Value::Bool(false)]),
            Ok(Value::Bool(true))
        );
    }

    #[test]
    fn unknowns_are_never_guessed() {
        let a = alu();
        let u = Value::Unknown(SymbolId(9));
        assert_eq!(
            a.apply(AluOp::Mul, &[i(0), u.clone()]),
            Err(AluError::Undetermined {
                op: AluOp::Mul,
                symbol: SymbolId(9)
            })
        );
        assert_eq!(
            a.apply(AluOp::Eq, &[u.clone(), u.clone()]),
            Err(AluError::Undetermined {
                op: AluOp::Eq,
                symbol: SymbolId(9)
            })
        );
        // A known operand outside the domain is a type error even next to an unknown.
        assert!(matches!(
            a.apply(AluOp::Add, &[Value::Bool(true), u]),
            Err(AluError::TypeMismatch { .. })
        ));
    }

    #[test]
    fn arity_is_checked() {
        let a = alu();
        assert_eq!(
            a.apply(AluOp::Add, &[i(1)]),
            Err(AluError::Arity {
                op: AluOp::Add,
                expected: 2,
                found: 1
            })
        );
        assert_eq!(
            a.apply(AluOp::Not, &[]),
            Err(AluError::Arity {
                op: AluOp::Not,
                expected: 1,
                found: 0
            })
        );
    }

    #[test]
    fn work_bound_refuses_before_computing() {
        let a = Alu::new(Limits::bounded(64, 64));
        let big = Value::int(num_bigint::BigInt::from(1u64) << 40);
        assert!(matches!(
            a.apply(AluOp::Mul, &[big.clone(), big.clone()]),
            Err(AluError::WorkExceeded {
                bits: 82,
                limit: 64,
                ..
            })
        ));
        assert!(a.apply(AluOp::Add, &[big.clone(), big.clone()]).is_ok());
        // An expensive intermediate is refused even when the reduced result is small: (q/p) * (p/q) = 1.
        let p = num_bigint::BigInt::from(3u64).pow(30);
        let q = num_bigint::BigInt::from(2u64).pow(50);
        let x = Value::ratio(q.clone(), p.clone()).unwrap();
        let y = Value::ratio(p, q).unwrap();
        assert!(matches!(
            a.apply(AluOp::Mul, &[x.clone(), y.clone()]),
            Err(AluError::WorkExceeded { .. })
        ));
        assert_eq!(
            Alu::new(Limits::bounded(64, 256)).apply(AluOp::Mul, &[x.clone(), y.clone()]),
            Ok(i(1))
        );
        // Comparisons of rationals cross-multiply, so they are bounded too.
        assert!(matches!(
            a.apply(AluOp::Lt, &[x.clone(), y.clone()]),
            Err(AluError::WorkExceeded { .. })
        ));
        // Boolean and reference operations do no numeric work.
        assert!(a
            .apply(AluOp::Eq, &[Value::Bool(true), Value::Bool(true)])
            .is_ok());
    }

    #[test]
    fn result_bound_is_separate_from_work_bound() {
        let a = Alu::new(Limits::bounded(8, 1024));
        assert!(matches!(
            a.apply(AluOp::Mul, &[i(1000), i(1000)]),
            Err(AluError::ResultTooLarge {
                bits: 20,
                limit: 8,
                ..
            })
        ));
        assert_eq!(a.apply(AluOp::Sub, &[i(1000), i(999)]), Ok(i(1)));
    }

    /// Regression (independent review of PR #10): comparing rationals with long continued
    /// fractions (ratios of consecutive Fibonacci numbers) recursed in num-rational and overflowed
    /// a 2 MiB thread stack at about 4.9k-bit operands. Cross-multiplication makes it one product.
    #[test]
    fn comparing_huge_rationals_neither_recurses_nor_aborts() {
        let handle = std::thread::Builder::new()
            .stack_size(2 << 20)
            .spawn(|| {
                let (mut a, mut b) = (num_bigint::BigInt::from(1u8), num_bigint::BigInt::from(1u8));
                let mut fib = vec![a.clone(), b.clone()];
                for _ in 0..30_002 {
                    let c = &a + &b;
                    a = b;
                    b = c;
                    fib.push(b.clone());
                }
                let n = 30_000;
                let x = Value::ratio(fib[n + 1].clone(), fib[n].clone()).unwrap();
                let y = Value::ratio(fib[n + 2].clone(), fib[n + 1].clone()).unwrap();
                let alu = Alu::new(Limits::bounded(1 << 20, 1 << 20));
                // Consecutive Fibonacci ratios alternate around the golden ratio.
                let lt = alu.apply(AluOp::Lt, &[x.clone(), y.clone()]).unwrap();
                let gt = alu.apply(AluOp::Gt, &[x.clone(), y.clone()]).unwrap();
                let eq = alu.apply(AluOp::Eq, &[x.clone(), y]).unwrap();
                assert_ne!(lt, gt);
                assert_eq!(eq, Value::Bool(false));
                assert_eq!(
                    alu.apply(AluOp::Eq, &[x.clone(), x]).unwrap(),
                    Value::Bool(true)
                );
            })
            .unwrap();
        handle
            .join()
            .expect("comparison must not overflow the stack");
    }

    #[test]
    fn parse_bounded_refuses_long_text_before_parsing() {
        let long = "9".repeat(1001);
        assert!(Value::parse_bounded(&long, 1000).is_err());
        assert_eq!(
            Value::parse_bounded("-7/3", 4),
            Ok(Value::ratio(-7, 3).unwrap())
        );
    }

    #[test]
    fn error_classes_separate_invalid_undetermined_and_resource() {
        use crate::error::ErrorClass;
        let a = Alu::new(Limits::bounded(8, 1024));
        assert_eq!(
            a.apply(AluOp::Div, &[i(1), i(0)]).unwrap_err().class(),
            ErrorClass::Invalid
        );
        assert_eq!(
            a.apply(AluOp::Add, &[i(1), Value::Unknown(SymbolId(0))])
                .unwrap_err()
                .class(),
            ErrorClass::Undetermined
        );
        assert_eq!(
            a.apply(AluOp::Mul, &[i(1000), i(1000)])
                .unwrap_err()
                .class(),
            ErrorClass::Resource
        );
        assert_eq!(
            a.apply(AluOp::Mul, &[i(1000), i(1000)]).unwrap_err().op(),
            AluOp::Mul
        );
    }
}
