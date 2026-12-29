//! ENGINE-PARITY-002: programs ACQUIRED FROM INPUT/OUTPUT EXAMPLES ALONE in Python (q-lm
//! MID-COMPUTE-004 and MID-COMPUTE-007: no teacher traces, no algorithm template), exported as
//! rule text by q-lm's mid/export_rust_c004.py and executed by this engine on their reported test
//! problems, including the extrapolation sizes (inputs up to 10^12, values up to 2^200).
//!
//! For every problem the engine must reproduce the Python outcome (answer and action count of a
//! halted run; kind and step of a failure), every intermediate register state (FNV-1a-64 over
//! one decimal line per action, HALT included), and `verify_run` must accept the recorded run.
//! The fixture also gives the task's correct answer, so the test reports how many engine answers
//! are correct, independently of agreement with Python. Nothing is re-learned or corrected.

use qlm_alu::{Alu, BigInt, Limits, Value};
use qlm_program::rules::{run, verify_run};
use qlm_program::step::{Budget, Machine, ParseLimits, StepError};
use qlm_program::store::{Address, Capacity, Location, Reg, Store, Write};
use qlm_program::{parse_rules, Recorded, Rule, RunError};
use std::collections::BTreeMap;

const TRACE: u64 = 1 << 40;

fn fnv1a64(data: &[u8]) -> String {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    format!("{h:016x}")
}

fn ints(s: &str) -> Vec<BigInt> {
    if s == "-" {
        return vec![];
    }
    s.split(',').map(|x| x.parse().unwrap()).collect()
}

struct Program {
    rules: Vec<Rule>,
    constants: [usize; 2],
}

#[test]
fn engine_reproduces_io_acquired_programs() {
    let text = include_str!("fixtures/mid_compute_004.txt");
    let mut programs: BTreeMap<String, Program> = BTreeMap::new();
    let mut lines = text.lines();
    let (mut checked, mut halted, mut correct, mut states) = (0usize, 0usize, 0usize, 0usize);
    while let Some(line) = lines.next() {
        if line.starts_with("--") || line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split(' ').collect();
        if f[0] == "PROGRAM" {
            let mut body = String::new();
            for l in lines.by_ref() {
                if l == "END" {
                    break;
                }
                body.push_str(l);
                body.push('\n');
            }
            let rules = parse_rules(
                &body,
                ParseLimits {
                    max_literal_chars: 64,
                },
            )
            .unwrap();
            let constants = [f[3].parse().unwrap(), f[4].parse().unwrap()];
            programs.insert(f[1].to_string(), Program { rules, constants });
            continue;
        }
        assert_eq!(f[0], "PROBLEM", "{line}");
        let p = &programs[f[1]];
        let budget: u64 = f[4].parse().unwrap();
        let regs: Vec<Value> = ints(f[5]).into_iter().map(Value::Int).collect();
        let mem = ints(f[6]);
        let mut store = Store::new(
            regs,
            Capacity {
                cells: mem.len(),
                bits: 1 << 24,
            },
        )
        .unwrap();
        for r in p.constants {
            store.protect(Reg(r)).unwrap();
        }
        let writes: Vec<Write> = mem
            .iter()
            .enumerate()
            .map(|(i, v)| Write {
                to: Location::Mem(Address::Index(i.into())),
                value: Value::Int(v.clone()),
            })
            .collect();
        store.commit(&writes).unwrap();
        let initial_store = store.clone();
        let initial: Vec<Value> = store.register_values().to_vec();
        let alu = Alu::new(Limits::bounded(4096, 8192));
        let budget = Budget {
            steps: budget,
            trace_bits: TRACE,
        };
        let mut m = Machine::new(store, alu, budget);
        let mut log = Vec::new();
        let result = run(&mut m, &p.rules, "start", &mut log);
        let steps = m.steps_used();
        let got = match &result {
            Ok(_) => format!("ok {} {steps}", m.store().reg(Reg(0)).unwrap()),
            Err(RunError::Step(StepError::BudgetExhausted { .. })) => format!("budget {steps}"),
            Err(e) => panic!("{line}: unexpected failure {e:?}"),
        };
        let expect = f[10..].join(" ");
        assert_eq!(got, expect, "{line}");
        let mut regs = initial;
        let mut text = String::new();
        for rec in m.trace() {
            assert!(rec.error.is_none(), "{line}: a failed machine step");
            for w in &rec.writes {
                if let Location::Reg(r) = &w.to {
                    regs[r.0] = w.value.clone();
                }
            }
            let row: Vec<String> = regs.iter().map(|v| v.to_string()).collect();
            text.push_str(&row.join(","));
            text.push('\n');
        }
        assert_eq!(m.trace().len().to_string(), f[8], "{line}: actions");
        assert_eq!(fnv1a64(text.as_bytes()), f[7], "{line}: states differ");
        verify_run(
            initial_store,
            alu,
            budget,
            &p.rules,
            "start",
            &Recorded {
                log: &log,
                trace: m.trace(),
                result: &result,
            },
        )
        .unwrap_or_else(|e| panic!("{line}: verify_run rejected: {e}"));
        states += m.trace().len();
        checked += 1;
        if result.is_ok() {
            halted += 1;
            if m.store().reg(Reg(0)).unwrap().to_string() == f[9] {
                correct += 1;
            }
        }
    }
    eprintln!(
        "programs {}, problems {checked}, halted {halted}, correct answers {correct}, states {states}",
        programs.len()
    );
    assert_eq!((programs.len(), checked, halted), (29, 1640, 1639));
    assert_eq!(correct, 1639);
}
