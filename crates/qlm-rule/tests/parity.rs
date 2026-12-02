//! ENGINE-PARITY-001: the rule sets MID-COMPUTE-001 induced in Python, executed by this engine on
//! the same 720 test problems, must reproduce every Python outcome: the answer and step count of
//! each halted run, and the failure kind and step of each failed run (including the list-maximum
//! rules' missing cells). The fixture is produced by q-lm's mid/export_rust_parity.py; nothing in
//! the rules is re-learned or corrected for the port.

use qlm_alu::{Alu, BigInt, Limits, Value};
use qlm_rule::{parse_rules, run, Rule, RunError};
use qlm_step::{Budget, Machine, StepError};
use qlm_store::{Address, Capacity, Location, Reg, Store, Write};

const CONSTANT_REGS: [usize; 2] = [6, 7]; // the Python machine's read-only zero and one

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
    let (mut checked, mut halted, mut norule) = (0, 0, 0);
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
            rule_sets.push(parse_rules(&body).unwrap());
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
        let alu = Alu::new(Limits::unbounded());
        let mut m = Machine::new(store, alu, Budget { steps: budget });
        let result = run(&mut m, &alu, &rule_sets[seed], &format!("{task}:start"));
        let steps = m.steps_used();
        let got = match result {
            Ok(_) => format!("ok {} {steps}", m.store().reg(Reg(0)).unwrap()),
            Err(RunError::NoRule { .. }) => format!("norule {}", steps + 1),
            Err(RunError::Step(StepError::BudgetExhausted { .. })) => format!("budget {steps}"),
            Err(RunError::Step(_)) => format!("arith {steps}"),
            Err(e) => format!("other {e}"),
        };
        let expect = f[8..].join(" ");
        assert_eq!(got, expect, "{line}");
        checked += 1;
        if expect.starts_with("ok") {
            halted += 1;
        } else if expect.starts_with("norule") {
            norule += 1;
        }
    }
    assert_eq!((checked, halted, norule), (720, 648, 72));
}
