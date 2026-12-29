//! ENGINE-PARITY-001: the rule sets MID-COMPUTE-001 induced in Python, executed by this engine on
//! the same 720 test problems, must reproduce every Python outcome: the answer and step count of
//! each halted run, and the failure kind and step of each failed run (including the list-maximum
//! rules' missing cells). It must also reproduce every INTERMEDIATE state: the register file after
//! each executed action, rebuilt here from the engine's trace, must hash (FNV-1a-64 over one
//! decimal line per action) to the Python run's digest, over the same number of actions. The fixture is produced by q-lm's mid/export_rust_parity.py; nothing in
//! the rules is re-learned or corrected for the port.

use qlm_alu::{Alu, BigInt, Limits, Value};
use qlm_program::rules::run;
use qlm_program::step::{Budget, Machine, ParseLimits, StepError};
use qlm_program::store::{Address, Capacity, Location, Reg, Store, Write};
use qlm_program::{parse_rules, Rule, RunError};

/// Trace budget for tests that do not exercise it.
const TRACE: u64 = 1 << 40;
const CONSTANT_REGS: [usize; 2] = [6, 7]; // the Python machine's read-only zero and one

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

#[test]
fn engine_reproduces_mid_compute_001_outcomes() {
    let text = include_str!("fixtures/mid_compute_001.txt");
    let mut rule_sets: Vec<Vec<Rule>> = Vec::new();
    let mut lines = text.lines().peekable();
    let (mut checked, mut halted, mut norule, mut states) = (0, 0, 0, 0usize);
    while let Some(line) = lines.next() {
        if line.starts_with("--") || line.is_empty() {
            continue;
        }
        if let Some(seed) = line.strip_prefix("RULES ") {
            let mut body = String::new();
            for l in lines.by_ref() {
                if l == "END" {
                    break;
                }
                body.push_str(l);
                body.push('\n');
            }
            assert_eq!(seed.parse::<usize>().unwrap(), rule_sets.len());
            rule_sets.push(
                parse_rules(
                    &body,
                    ParseLimits {
                        max_literal_chars: 64,
                    },
                )
                .unwrap(),
            );
            continue;
        }
        let f: Vec<&str> = line.split(' ').collect();
        assert_eq!(f[0], "PROBLEM", "{line}");
        let (seed, task, budget) = (
            f[1].parse::<usize>().unwrap(),
            f[2],
            f[5].parse::<u64>().unwrap(),
        );
        let regs: Vec<Value> = ints(f[6]).into_iter().map(Value::Int).collect();
        let mem = ints(f[7]);
        let mut store = Store::new(
            regs,
            Capacity {
                cells: mem.len(),
                bits: 1 << 24,
            },
        )
        .unwrap();
        for r in CONSTANT_REGS {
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
        // Bounded, as in deployment: 100! is 525 bits; 4096-bit results and 8192-bit work are ample.
        let alu = Alu::new(Limits::bounded(4096, 8192));
        let initial: Vec<Value> = store.register_values().to_vec();
        let mut m = Machine::new(
            store,
            alu,
            Budget {
                steps: budget,
                trace_bits: TRACE,
            },
        );
        let result = run(
            &mut m,
            &rule_sets[seed],
            &format!("{task}:start"),
            &mut Vec::new(),
        );
        let steps = m.steps_used();
        let got = match result {
            Ok(_) => format!("ok {} {steps}", m.store().reg(Reg(0)).unwrap()),
            Err(RunError::NoRule { .. }) => format!("norule {}", steps + 1),
            Err(RunError::Step(StepError::BudgetExhausted { .. })) => format!("budget {steps}"),
            Err(RunError::Step(
                StepError::Alu(_) | StepError::Store(_) | StepError::NotAnAddress(_),
            )) => format!("arith {steps}"),
            Err(e) => panic!("{line}: unexpected failure kind {e:?}"),
        };
        let expect = f[10..].join(" ");
        assert_eq!(got, expect, "{line}");
        // Intermediate states, rebuilt from the trace's committed writes.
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
        assert_eq!(
            m.trace().len().to_string(),
            f[9],
            "{line}: number of actions"
        );
        assert_eq!(
            fnv1a64(text.as_bytes()),
            f[8],
            "{line}: intermediate states differ"
        );
        states += m.trace().len();
        checked += 1;
        if expect.starts_with("ok") {
            halted += 1;
        } else if expect.starts_with("norule") {
            norule += 1;
        }
    }
    assert_eq!((checked, halted, norule), (720, 648, 72));
    eprintln!("intermediate register states compared: {states}");
}
