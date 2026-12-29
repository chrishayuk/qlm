//! Exact execution of a [`ProgramGraph`] on an example: arbitrary precision values, the graph
//! executor (`qlm_program::exec`, calls included), the machine's budget. This, not the fast evaluator, decides
//! whether a program reproduces an example.

use crate::task::{Example, Frame, Task};
use qlm_alu::{Alu, BigInt, Limits, Value};
use qlm_program::exec::{self, ExecError, Work};
use qlm_program::graph::ProgramGraph;
use qlm_program::step::{Budget, Machine};
use qlm_program::store::{Address, Capacity, Location, Reg, Store, Write};

/// Trace allowance for acceptance runs (the trace is not kept; the step budget bounds the work).
const TRACE_BITS: u64 = 1 << 40;

/// Store allowance: no limit of its own. Each register is bounded by the ALU's `result_bits` (no
/// instruction of a candidate writes anything else) and their number by the frame; a smaller total
/// would refuse programs whose values the search holds.
const STORE_BITS: u64 = u64::MAX >> 1;

/// The machine for `example` under `frame`: constants read-only, memory loaded, a step budget of
/// the example's instruction budget plus the halt.
fn machine(frame: &Frame, example: &Example, limits: Limits) -> Machine {
    let regs = example
        .registers(frame)
        .into_iter()
        .map(|v| Value::Int(BigInt::from(v)))
        .collect();
    let mut store = Store::new(
        regs,
        Capacity {
            cells: example.memory.len(),
            bits: STORE_BITS,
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

/// The work limit was spent before the program could be judged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkSpent;

/// Whether `program` halts on `example` with the correct answer in every output register, on the
/// exact engine.
pub fn reproduces(
    task: &Task,
    program: &ProgramGraph,
    example: &Example,
    limits: Limits,
    work: &mut Work,
) -> Result<bool, WorkSpent> {
    let mut m = machine(&task.frame, example, limits);
    match exec::run(&mut m, program, work) {
        Ok(()) => {
            let holds =
                |r: usize, v: i64| m.store().reg(Reg(r)).ok() == Some(&Value::Int(BigInt::from(v)));
            Ok(holds(task.output, example.output)
                && (task.further.iter().zip(&example.further)).all(|(r, v)| holds(*r, *v)))
        }
        Err(ExecError::Work) => Err(WorkSpent),
        Err(_) => Ok(false),
    }
}
