//! One executor (RETIREMENT-PLAN T1.1): a supplied ALU operation executed as a one-node program through
//! `qlm_program::exec` gives exactly what the ALU gives (value, refusal, and whether the refusal was a caller
//! bound) over a grid of integers, rationals, zero and values at the ALU's bit limits.

use qlm_alu::{Alu, AluOp, ErrorClass, Limits, Value};
use qlm_block::quantity::supplied::{apply, supplied};

fn grid() -> Vec<Value> {
    let mut v: Vec<Value> = [-7i64, -1, 0, 1, 2, 3, 12, 1000, 65_536]
        .iter()
        .map(|&i| Value::int(i))
        .collect();
    v.extend([(1, 2), (-3, 4), (7, 3)].map(|(n, d)| Value::ratio(n, d).unwrap()));
    v.push("340282366920938463463374607431768211456".parse().unwrap()); // 2^128
    v
}

#[test]
fn a_supplied_operation_is_the_alu_through_the_program_executor() {
    let ops = [AluOp::Add, AluOp::Sub, AluOp::Mul, AluOp::Div];
    // generous limits, and tight ones that refuse large results as a resource
    for alu in [
        Alu::new(Limits::bounded(4096, 1 << 16)),
        Alu::new(Limits::bounded(96, 1 << 10)),
    ] {
        let (mut n, mut refused) = (0, 0);
        for op in ops {
            let s = supplied(op).unwrap();
            assert_eq!(s.id, supplied(op).unwrap().id, "a content id, stable");
            for a in grid() {
                for b in grid() {
                    let want = alu.apply(op, &[a.clone(), b.clone()]);
                    let got = apply(&s, &a, &b, &alu);
                    match want {
                        Ok(v) => assert_eq!(got, (Some(v), false), "{op:?} {a} {b}"),
                        Err(e) => {
                            let resource = e.class() == ErrorClass::Resource;
                            refused += usize::from(resource);
                            assert_eq!(got, (None, resource), "{op:?} {a} {b}: {e:?}");
                        }
                    }
                    n += 1;
                }
            }
        }
        assert!(n > 500);
        if alu.limits().result_bits() == Some(96) {
            assert!(
                refused > 0,
                "the tight limits refuse some results as a resource"
            );
        }
    }
}

#[test]
fn every_supplied_operation_is_a_distinct_program() {
    let ids: Vec<_> = [AluOp::Add, AluOp::Sub, AluOp::Mul, AluOp::Div]
        .map(|o| supplied(o).unwrap().id)
        .to_vec();
    for i in 0..ids.len() {
        for j in 0..i {
            assert_ne!(ids[i], ids[j]);
        }
    }
}
