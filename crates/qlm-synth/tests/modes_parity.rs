//! Labelled execution (`qlm_program::modes`) agrees with its Python reference (q-lm
//! `mid/exec_modes.py`) on a fixture exported by q-lm `mid/export_rust_modes.py`: four acquired
//! capabilities, a fixed list of calls served under five configurations (default order, native
//! substitution allowed, a registered proof, a wider contract, native first). Every call's mode and
//! value and each configuration's whole report must agree. The Python side executes the programs
//! with its own independent executor, so this is also a parity check of step counts.

use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_program::exec::Work;
use qlm_program::graph::StepBound;
use qlm_program::modes::{Bound, Callable, Counts, Executor, Mode, Proof, Setup};
use qlm_synth::json::capabilities;
use serde_json::Value as Json;
use std::collections::BTreeMap;

fn op(v: &Json) -> Option<AluOp> {
    let s = v.as_str()?;
    Some(
        *AluOp::ALL
            .iter()
            .find(|o| o.name() == s)
            .expect("an ALU op"),
    )
}

fn int(v: &Json) -> Option<BigInt> {
    v.as_i64().map(BigInt::from)
}

fn counts(v: &Json) -> Counts {
    let mut c = Counts::default();
    for (k, n) in v.as_object().unwrap() {
        let n = n.as_u64().unwrap();
        match Mode::from_name(k) {
            Some(m) => c.by_mode[m as usize] = n,
            None => {
                assert_eq!(k, "refused");
                c.refused = n;
            }
        }
    }
    c
}

#[test]
fn modes_agree_with_the_python_reference() {
    let doc: Json = serde_json::from_str(include_str!("fixtures/modes_parity.json")).unwrap();
    let library = capabilities(&doc).unwrap();
    let (mut checked, mut configs) = (0, 0);
    for cf in doc["configs"].as_array().unwrap() {
        let names: Vec<&str> = (cf["callables"].as_array().unwrap().iter())
            .map(|c| c["name"].as_str().unwrap())
            .collect();
        let callables = (cf["callables"].as_array().unwrap().iter())
            .map(|c| Callable {
                supplied: op(&c["supplied"]),
                acquired: c["acquired"].as_str().map(|s| s.parse().unwrap()),
                native: op(&c["native"]),
            })
            .collect();
        let proofs: BTreeMap<_, _> = (cf["proofs"].as_array().unwrap().iter())
            .map(|p| {
                let domain = (p["domain"].as_array().unwrap().iter())
                    .map(|b| Bound {
                        min: int(&b["min"]),
                        max: int(&b["max"]),
                    })
                    .collect();
                let proof = Proof {
                    native: op(&p["native"]).unwrap(),
                    domain,
                    source: p["source"].as_str().unwrap().to_string(),
                };
                (p["id"].as_str().unwrap().parse().unwrap(), proof)
            })
            .collect();
        let order: Vec<Mode> = (cf["order"].as_array().unwrap().iter())
            .map(|m| Mode::from_name(m.as_str().unwrap()).unwrap())
            .collect();
        let contract = cf["contract"].as_object().map(|c| StepBound {
            base: c["base"].as_u64().unwrap(),
            per_unit: c["per_unit"].as_u64().unwrap(),
            max: c["max"].as_u64().unwrap(),
        });
        let mut ex = Executor::new(Setup {
            library: &library,
            callables,
            proofs,
            order: &order,
            contract,
            alu: Alu::new(Limits::bounded(256, 512)),
            bits: 1 << 20,
            memory: None,
        })
        .unwrap();
        let mut work = Work::new(u64::MAX);
        for row in cf["calls"].as_array().unwrap() {
            let name = row[0].as_str().unwrap();
            let callable = names.iter().position(|n| *n == name).unwrap();
            let args: Vec<Value> = (row[1].as_array().unwrap().iter())
                .map(|a| Value::Int(int(a).unwrap()))
                .collect();
            let served = ex.call(callable, &args, &mut work).unwrap();
            let mode = served.mode.map_or("refused", Mode::name);
            assert_eq!(mode, row[2].as_str().unwrap(), "{name} {args:?} {order:?}");
            assert_eq!(
                served.value,
                int(&row[3]).map(Value::Int),
                "{name} {args:?}"
            );
            checked += 1;
        }
        let (r, want) = (ex.report(), &cf["report"]);
        assert_eq!(r.calls, counts(&want["calls"]), "{order:?}");
        assert_eq!(r.distinct, counts(&want["distinct"]), "{order:?}");
        assert_eq!(r.acquired_steps, want["acquired_steps"].as_u64().unwrap());
        assert_eq!(
            r.acquired_max_steps,
            want["acquired_max_steps"].as_u64().unwrap()
        );
        assert_eq!(
            r.distinct_beyond_own_contract,
            want["distinct_beyond_own_contract"].as_u64().unwrap()
        );
        assert_eq!(
            r.calls.total() as usize,
            cf["calls"].as_array().unwrap().len()
        );
        configs += 1;
    }
    assert_eq!((configs, checked), (5, 495));
}
