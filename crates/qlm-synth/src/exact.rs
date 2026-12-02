//! Exact execution of a [`ProgramGraph`] on an example: arbitrary precision values, the rule
//! executor, the machine's budget. This, not the fast evaluator, decides
//! whether a program reproduces an example.

use crate::task::{Example, Frame, Task};
use qlm_alu::{Alu, BigInt, Limits, Value};
use qlm_program::graph::ProgramGraph;
use qlm_program::run;
use qlm_step::{Budget, Machine};
use qlm_store::{Address, Capacity, Location, Reg, Store, Write};

/// Trace allowance for acceptance runs (the trace is not kept; the step budget bounds the work).
const TRACE_BITS: u64 = 1 << 40;

/// The machine for `example` under `frame`: constants read-only, memory loaded, a step budget of
/// the example's instruction budget plus the halt.
fn machine(frame: &Frame, example: &Example, limits: Limits) -> Machine {
    let regs = example
        .registers(frame)
        .into_iter()
        .map(|v| Value::Int(BigInt::from(v)))
        .collect();
    let bits = 64 * (example.memory.len() as u64 + 1);
    let mut store = Store::new(
        regs,
        Capacity {
            cells: example.memory.len(),
            bits,
        },
    )
    .expect("store");
    for r in frame.data..frame.registers() {
        store.protect(Reg(r)).expect("register exists");
    }
    let writes: Vec<Write> = example
        .memory
        .iter()
        .enumerate()
        .map(|(i, &v)| Write {
            to: Location::Mem(Address::Index(i.into())),
            value: Value::Int(v.into()),
        })
        .collect();
    store.commit(&writes).expect("memory fits its capacity");
    let budget = Budget {
        steps: example.budget + 1,
        trace_bits: TRACE_BITS,
    };
    Machine::new(store, Alu::new(limits), budget)
}

/// Whether `program` halts on `example` with the correct answer, on the exact engine.
pub fn reproduces(task: &Task, program: &ProgramGraph, example: &Example, limits: Limits) -> bool {
    let Ok(rules) = program.to_rules() else {
        return false;
    };
    let mut m = machine(&task.frame, example, limits);
    match run(&mut m, &rules, "start", &mut Vec::new()) {
        Ok(_) => {
            m.store().reg(Reg(task.output)).ok() == Some(&Value::Int(BigInt::from(example.output)))
        }
        Err(_) => false,
    }
}
