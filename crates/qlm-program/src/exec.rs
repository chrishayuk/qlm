//! Direct exact execution of a [`ProgramGraph`], calls included.
//!
//! Node by node, on the `qlm-step` machine: an instruction is one machine step; `HALT` (a cell) is
//! the machine's `HALT`; a comparison is evaluated by the machine's ALU (`LT`, `EQ`) and costs no
//! step, exactly as in the rule executor (for a graph without calls the two give the same trace;
//! tested). An empty cell is [`ExecError::NoRule`], never a guess.
//!
//! A [`Call`] is one step of the caller: the operation's own graph runs on a fresh machine (its
//! frame, the arguments in its input registers, the caller's ALU limits and store size, a read-only
//! view of the caller's memory if the operation declares it and otherwise no memory,
//! the operation's step allowance for these arguments), and its result is written to `dst` by one `WRITE`. What happens
//! inside the call is not in the caller's trace; the call is exact and deterministic, so it can be
//! re-executed from the arguments the trace shows.

use crate::graph::{Action, Call, Control, Memory, Next, Operation, ProgramGraph};
use qlm_alu::{Alu, AluOp, BigInt, Value};
use qlm_step::{Budget, Instr, Machine, Operand, StepError, Target};
use qlm_store::{Capacity, Reg, Store, StoreError};

/// Steps executed, those inside calls at every depth included, against a limit. A call's own
/// allowance bounds that call alone; this bounds the whole computation, whatever is nested in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Work {
    pub used: u64,
    pub limit: u64,
}

impl Work {
    pub fn new(limit: u64) -> Work {
        Work { used: 0, limit }
    }

    /// Counts one step; false when the limit was already spent.
    pub fn step(&mut self) -> bool {
        if self.used >= self.limit {
            return false;
        }
        self.used += 1;
        true
    }
}

/// Why execution stopped without halting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecError {
    /// The graph is malformed.
    Graph(crate::graph::GraphError),
    /// An empty cell (or a node with no successor) was reached at this node.
    NoRule { node: usize },
    /// A comparison could not be evaluated.
    Compare { node: usize },
    /// A register could not be read.
    Read(StoreError),
    /// An instruction failed (including a spent step budget).
    Step(StepError),
    /// The operation reads memory and there is no caller whose memory it could read.
    NoMemory,
    /// The operation is malformed (see [`Operation::is_valid`]).
    Operation,
    /// The aggregate work limit is spent (see [`Work`]).
    Work,
    /// The wrong number of arguments.
    Arity { expected: usize, given: usize },
    /// A called operation did not halt with a result (its own error inside).
    Call { node: usize, error: Box<ExecError> },
}

fn compare(m: &Machine, op: AluOp, a: &Value, b: &Value) -> Option<bool> {
    match m.alu().apply(op, &[a.clone(), b.clone()]) {
        Ok(Value::Bool(x)) => Some(x),
        _ => None,
    }
}

/// The successor cell for the current state: 0 `<`, 1 `=`, 2 `>` (0 for `Always`).
fn cell(m: &Machine, control: &Control, node: usize) -> Result<usize, ExecError> {
    let Control::Compare { a, b, .. } = control else {
        return Ok(0);
    };
    let x = m.store().reg(*a).map_err(ExecError::Read)?.clone();
    let y = m.store().reg(*b).map_err(ExecError::Read)?.clone();
    if compare(m, AluOp::Lt, &x, &y).ok_or(ExecError::Compare { node })? {
        Ok(0)
    } else if compare(m, AluOp::Eq, &x, &y).ok_or(ExecError::Compare { node })? {
        Ok(1)
    } else {
        Ok(2)
    }
}

/// The step allowance of a call on `args`.
pub fn allowance(op: &Operation, args: &[Value]) -> u64 {
    let units = args.iter().fold(0u64, |acc, v| {
        let m = match v {
            Value::Int(i) => u64::try_from(i.magnitude()).unwrap_or(u64::MAX),
            _ => 0,
        };
        acc.saturating_add(m)
    });
    op.steps.allowance(units)
}

/// Executes `op` on `args` exactly, under `alu` and a store of at most `bits` bits, with the
/// memory of `caller` if the operation declares that it reads it (an error if there is no caller);
/// its result, or why there is none. The operation and the number of arguments are checked.
pub fn call(
    op: &Operation,
    args: &[Value],
    alu: &Alu,
    bits: u64,
    caller: Option<&Store>,
    work: &mut Work,
) -> Result<Value, ExecError> {
    if !op.is_valid() {
        return Err(ExecError::Operation);
    }
    if args.len() != op.inputs.len() {
        return Err(ExecError::Arity {
            expected: op.inputs.len(),
            given: args.len(),
        });
    }
    call_valid(op, args, alu, bits, caller, work)
}

/// [`call`], for an operation and argument count already checked (a validated graph's calls).
fn call_valid(
    op: &Operation,
    args: &[Value],
    alu: &Alu,
    bits: u64,
    caller: Option<&Store>,
    work: &mut Work,
) -> Result<Value, ExecError> {
    let mut regs = vec![Value::Int(BigInt::from(0)); op.data];
    regs.extend(op.constants.iter().cloned());
    for (r, v) in op.inputs.iter().zip(args) {
        regs[r.0] = v.clone();
    }
    let mut store = match (op.memory, caller) {
        (Memory::None, _) => Store::new(regs, Capacity { cells: 0, bits }),
        (Memory::ReadOnly, Some(owner)) => Store::viewing(owner, regs, bits),
        (Memory::ReadOnly, None) => return Err(ExecError::NoMemory),
    }
    .map_err(ExecError::Read)?;
    for r in op.data..op.data + op.constants.len() {
        store.protect(Reg(r)).map_err(ExecError::Read)?;
    }
    let budget = Budget {
        steps: allowance(op, args),
        trace_bits: u64::MAX,
    };
    let mut m = Machine::new(store, *alu, budget);
    run_valid(&mut m, &op.graph, work)?;
    m.store().reg(op.output).cloned().map_err(ExecError::Read)
}

fn perform(
    m: &mut Machine,
    g: &ProgramGraph,
    node: usize,
    work: &mut Work,
) -> Result<(), ExecError> {
    // a spent allowance refuses the step before it is counted as work, and before a call runs
    let allowed = m.budget().steps;
    if m.steps_used() >= allowed {
        return Err(ExecError::Step(StepError::BudgetExhausted {
            steps: allowed,
        }));
    }
    if !work.step() {
        return Err(ExecError::Work);
    }
    match &g.nodes[node].action {
        Action::Instr(i) => m.step(i).map_err(ExecError::Step),
        Action::Call(Call {
            operation,
            dst,
            args,
        }) => {
            let values = args
                .iter()
                .map(|r| m.store().reg(*r).cloned().map_err(ExecError::Read))
                .collect::<Result<Vec<_>, _>>()?;
            let bits = m.store().capacity().bits;
            let v = call_valid(
                &g.operations[*operation],
                &values,
                m.alu(),
                bits,
                Some(m.store()),
                work,
            )
            .map_err(|e| match e {
                ExecError::Work => ExecError::Work,
                e => ExecError::Call {
                    node,
                    error: Box::new(e),
                },
            })?;
            m.step(&Instr::Write {
                target: Target::Reg(*dst),
                src: Operand::Lit(v),
            })
            .map_err(ExecError::Step)
        }
    }
}

/// Runs `graph` on `machine` from node 0 until `HALT` or an error, within `work`.
pub fn run(machine: &mut Machine, graph: &ProgramGraph, work: &mut Work) -> Result<(), ExecError> {
    graph.validate().map_err(ExecError::Graph)?;
    run_valid(machine, graph, work)
}

fn run_valid(
    machine: &mut Machine,
    graph: &ProgramGraph,
    work: &mut Work,
) -> Result<(), ExecError> {
    let mut at = 0;
    loop {
        perform(machine, graph, at, work)?;
        let node = &graph.nodes[at];
        let c = cell(machine, &node.control, at)?;
        match node.cell(c) {
            None => return Err(ExecError::NoRule { node: at }),
            Some(Next::Halt) => return machine.step(&Instr::Halt).map_err(ExecError::Step),
            Some(Next::Node(j)) => at = j,
        }
    }
}
