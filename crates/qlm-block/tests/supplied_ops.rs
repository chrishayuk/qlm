//! One executor (RETIREMENT-PLAN T1.1): a supplied ALU operation executed as a one-node program through
//! `qlm_program::exec` gives exactly what the ALU gives (value, refusal, and whether the refusal was a caller
//! bound) over a grid of integers, rationals, zero and values at the ALU's bit limits.

use qlm_alu::{Alu, AluOp, ErrorClass, Limits, SymbolId, Value};
use qlm_block::invoke::{Classified, Invocable};
use qlm_block::quantity::supplied::supplied;
use qlm_block::DerivationPolicy;

/// One application of a supplied operation by the one refusal rule (Invocable::classify): its value, or nothing, and
/// whether a caller bound (the ALU's result or work bits) refused it, as ErrorClass::Resource does for the ALU.
fn apply(op: &Invocable, a: &Value, b: &Value, alu: &Alu) -> (Option<Value>, bool) {
    let applied = op.apply_outcome(&[a.clone(), b.clone()], alu, u64::MAX);
    match op.classify(applied, u64::MAX) {
        Classified::Value(v) => (Some(v), false),
        Classified::ExecBound => (None, true),
        _ => (None, false),
    }
}

fn grid() -> Vec<Value> {
    let mut v: Vec<Value> = [-7i64, -1, 0, 1, 2, 3, 12, 1000, 65_536]
        .iter()
        .map(|&i| Value::int(i))
        .collect();
    v.extend([(1, 2), (-3, 4), (7, 3)].map(|(n, d)| Value::ratio(n, d).unwrap()));
    v.push("340282366920938463463374607431768211456".parse().unwrap()); // 2^128
    v.extend([
        Value::Bool(true),
        Value::Bool(false),
        Value::Unknown(SymbolId(7)),
    ]);
    v
}

#[test]
fn a_supplied_operation_is_the_alu_through_the_program_executor() {
    // every binary operation of the ALU (a derivation may offer any of them)
    let ops: Vec<AluOp> = AluOp::ALL.into_iter().filter(|o| o.arity() == 2).collect();
    assert_eq!(ops.len(), 11);
    // generous limits, tight result bits, and work bits low enough to trip the work refusal
    for alu in [
        Alu::new(Limits::bounded(4096, 1 << 16)),
        Alu::new(Limits::bounded(96, 1 << 10)),
        Alu::new(Limits::bounded(4096, 64)),
    ] {
        let (mut n, mut refused) = (0, 0);
        for &op in &ops {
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
        assert!(n > 2000);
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
    let ids: Vec<_> = (AluOp::ALL.into_iter())
        .filter(|o| o.arity() == 2)
        .map(|o| supplied(o).unwrap().id)
        .collect();
    for i in 0..ids.len() {
        for j in 0..i {
            assert_ne!(ids[i], ids[j]);
        }
    }
}

// The work-bits refusal is reached and classed as a resource (it is the ALU's, through the program).
#[test]
fn a_work_bound_is_a_resource_refusal_through_the_program() {
    let alu = Alu::new(Limits::bounded(4096, 64));
    let s = supplied(AluOp::Mul).unwrap();
    let big: Value = "340282366920938463463374607431768211456".parse().unwrap();
    let e = alu
        .apply(AluOp::Mul, &[big.clone(), big.clone()])
        .unwrap_err();
    assert_eq!(e.class(), ErrorClass::Resource);
    assert_eq!(apply(&s, &big, &big, &alu), (None, true));
}

/// At the derivation level: the count of resource refusals equals the direct ALU's count over the same applications
/// (level 1, every ordered pair of distinct records, every offered operation).
#[test]
fn a_derivations_refused_count_is_the_alus() {
    use qlm_block::quantity::{
        derive, Derivation, DeriveConfig, NumeralTokens, QuantityLexicon, QuantityState,
    };
    struct Flat;
    impl DerivationPolicy for Flat {
        fn identity(&self) -> qlm_block::PolicyIdentity {
            qlm_block::PolicyIdentity::Caller
        }
        fn score(
            &mut self,
            _: &QuantityState,
            items: &[Derivation],
            r: std::ops::Range<usize>,
        ) -> Result<Vec<f64>, qlm_block::PolicyError> {
            let _ = items;
            Ok(vec![0.0; r.len()])
        }
    }
    let lex = QuantityLexicon {
        sentence_end: [".".to_string()].into(),
        max_chars: 40,
        ..Default::default()
    };
    let toks = NumeralTokens {
        prefixes: vec![],
        group_sep: None,
        group_len: 3,
        decimal_sep: None,
    }
    .split("100000 and 300000 and 7 .");
    let small = Alu::new(Limits::bounded(20, 64));
    let st = qlm_block::transitional::quantity_state(&toks, &lex, &small).unwrap();
    let ops = vec![AluOp::Add, AluOp::Sub, AluOp::Mul, AluOp::Div];
    let cfg = DeriveConfig {
        ops: ops.clone(),
        depth: 1,
        beam: 100,
        max_abs: None,
        bound_from: 2,
        capabilities: Vec::new(),
        max_expansions: 100_000,
        max_work: 1 << 40,
    };
    let d = derive(&st, &mut Flat, &cfg, &small).unwrap();
    let vals: Vec<Value> = st.records.iter().map(|r| r.value.clone()).collect();
    let mut want = 0;
    for op in &ops {
        for (i, a) in vals.iter().enumerate() {
            for (k, b) in vals.iter().enumerate() {
                if i != k {
                    let r = small.apply(*op, &[a.clone(), b.clone()]);
                    want += usize::from(r.is_err_and(|e| e.class() == ErrorClass::Resource));
                }
            }
        }
    }
    assert!(want > 0);
    assert_eq!(d.refused, want);
}
