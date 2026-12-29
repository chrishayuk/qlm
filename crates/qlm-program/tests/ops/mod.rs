//! Operations and machines shared by the tests of several results and of windows. Each is a
//! program graph, as data; nothing here is in the engine.
#![allow(dead_code)]

use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_program::graph::{
    Action, Call, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound, WindowRegs,
};
use qlm_program::step::{Budget, Instr, Machine, Operand};
use qlm_program::store::{Address, Capacity, Location, Reg, Store, Write};

pub fn int(v: i64) -> Value {
    Value::Int(BigInt::from(v))
}

pub fn apply(op: AluOp, dst: usize, a: usize, b: usize) -> Action {
    Action::Instr(Instr::Apply {
        op,
        dst: Reg(dst),
        args: vec![Operand::Reg(Reg(a)), Operand::Reg(Reg(b))],
    })
}

pub fn read(dst: usize, addr: usize) -> Action {
    Action::Instr(Instr::Read {
        dst: Reg(dst),
        addr: Operand::Reg(Reg(addr)),
    })
}

pub fn then(action: Action, next: Next) -> GraphNode {
    GraphNode {
        action,
        control: Control::Always(Some(next)),
    }
}

pub fn compare(action: Action, a: usize, b: usize, cells: [Next; 3]) -> GraphNode {
    GraphNode {
        action,
        control: Control::Compare {
            a: Reg(a),
            b: Reg(b),
            cells: cells.map(Some),
        },
    }
}

pub const STEPS: StepBound = StepBound {
    base: 400,
    per_unit: 0,
    max: 400,
};

pub fn window(base: usize, stride: usize, len: usize) -> Option<WindowRegs> {
    Some(WindowRegs {
        base: Reg(base),
        stride: Reg(stride),
        len: Reg(len),
    })
}

pub fn call(
    operation: usize,
    dsts: &[usize],
    args: &[usize],
    window: Option<WindowRegs>,
) -> Action {
    Action::Call(Call {
        operation,
        dsts: dsts.iter().map(|r| Reg(*r)).collect(),
        args: args.iter().map(|r| Reg(*r)).collect(),
        window,
    })
}

/// `(r0, r1) -> (r0 quot r1, r0 mod r1)` in registers 2 and 3: one program, two results.
pub fn quot_mod() -> Operation {
    Operation {
        graph: ProgramGraph::new(vec![
            then(apply(AluOp::Quot, 2, 0, 1), Next::Node(1)),
            then(apply(AluOp::Mod, 3, 0, 1), Next::Halt),
        ]),
        data: 4,
        constants: vec![],
        inputs: vec![Reg(0), Reg(1)],
        outputs: vec![Reg(2), Reg(3)],
        steps: STEPS,
        memory: Memory::None,
    }
}

/// A walk over cells `0..n-1` (`v` in r0, `n` in r1; r2 the position, r3 a count, r4 the cell read;
/// constants 0 and 1 in r5 and r6). With `count`, its result is how many cells equal `v`;
/// otherwise the position of the first that does (`n` if none).
fn walk(count: bool, memory: Memory) -> Operation {
    let (found, output) = if count {
        (Next::Node(2), Reg(3))
    } else {
        (Next::Halt, Reg(2))
    };
    Operation {
        graph: ProgramGraph::new(vec![
            compare(
                apply(AluOp::Add, 3, 3, 5),
                2,
                1,
                [Next::Node(1), Next::Halt, Next::Halt],
            ),
            compare(read(4, 2), 4, 0, [Next::Node(3), found, Next::Node(3)]),
            then(apply(AluOp::Add, 3, 3, 6), Next::Node(3)),
            compare(
                apply(AluOp::Add, 2, 2, 6),
                2,
                1,
                [Next::Node(1), Next::Halt, Next::Halt],
            ),
        ]),
        data: 5,
        constants: vec![int(0), int(1)],
        inputs: vec![Reg(0), Reg(1)],
        outputs: vec![output],
        steps: STEPS,
        memory,
    }
}

/// How many of the cells `0..n-1` equal `v`: `(v, n) -> count`.
pub fn count(memory: Memory) -> Operation {
    walk(true, memory)
}

/// The first position in `0..n-1` whose cell equals `v` (`n` if none): `(v, n) -> position`.
pub fn find(memory: Memory) -> Operation {
    walk(false, memory)
}

/// The cell at a position: `i -> M[i]`.
pub fn get(memory: Memory) -> Operation {
    Operation {
        graph: ProgramGraph::new(vec![then(read(1, 0), Next::Halt)]),
        data: 2,
        constants: vec![],
        inputs: vec![Reg(0)],
        outputs: vec![Reg(1)],
        steps: STEPS,
        memory,
    }
}

pub fn alu() -> Alu {
    Alu::new(Limits::bounded(1024, 4096))
}

/// A store of `regs` (those listed in `constants` read-only) whose memory cells `0..` hold
/// `memory`.
pub fn store(regs: &[Value], constants: &[usize], memory: &[i64]) -> Store {
    let cap = Capacity {
        cells: memory.len(),
        bits: 1 << 20,
    };
    let mut store = Store::new(regs.to_vec(), cap).unwrap();
    for &r in constants {
        store.protect(Reg(r)).unwrap();
    }
    let cells: Vec<Write> = (memory.iter().enumerate())
        .map(|(i, v)| Write {
            to: Location::Mem(Address::Index(i.into())),
            value: int(*v),
        })
        .collect();
    store.commit(&cells).unwrap();
    store
}

pub fn machine(regs: &[i64], constants: &[usize], memory: &[i64], steps: u64) -> Machine {
    let regs: Vec<Value> = regs.iter().map(|&v| int(v)).collect();
    let budget = Budget {
        steps,
        trace_bits: 1 << 30,
    };
    Machine::new(store(&regs, constants, memory), alu(), budget)
}

/// The registers of `m`, as integers.
pub fn regs(m: &Machine) -> Vec<Value> {
    m.store().register_values().to_vec()
}
