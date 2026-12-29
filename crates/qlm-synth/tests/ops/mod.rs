//! Operations shared by the tests of several results and of windows: program graphs, as data.
#![allow(dead_code)]

use qlm_alu::{AluOp, BigInt, Value};
use qlm_program::graph::{
    Action, Call, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound, WindowRegs,
};
use qlm_program::step::{Instr, Operand};
use qlm_program::store::Reg;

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

fn compare(action: Action, a: usize, b: usize, cells: [Next; 3]) -> GraphNode {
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

/// `(r0, r1) -> (r0 quot r1, r0 mod r1)`: one program, two results.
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

/// How many of the cells `0..n-1` equal `v`: `(v, n) -> count`, by a walk (r2 the position, r3
/// the count, r4 the cell read; constants 0 and 1).
pub fn count(memory: Memory) -> Operation {
    Operation {
        graph: ProgramGraph::new(vec![
            compare(
                apply(AluOp::Add, 3, 3, 5),
                2,
                1,
                [Next::Node(1), Next::Halt, Next::Halt],
            ),
            compare(
                read(4, 2),
                4,
                0,
                [Next::Node(3), Next::Node(2), Next::Node(3)],
            ),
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
        outputs: vec![Reg(3)],
        steps: STEPS,
        memory,
    }
}

/// `(v, m) -> inner(v, m)` in the frame `v, m, result, 0, 2`: the inner call through the window
/// `(0, 2, m)` of what this operation itself sees, or with no window.
pub fn through(inner: Operation, inner_window: bool, memory: Memory) -> Operation {
    let w = if inner_window { window(3, 4, 1) } else { None };
    Operation {
        graph: ProgramGraph {
            nodes: vec![then(call(0, &[2], &[0, 1], w), Next::Halt)],
            operations: vec![inner],
        },
        data: 3,
        constants: vec![int(0), int(2)],
        inputs: vec![Reg(0), Reg(1)],
        outputs: vec![Reg(2)],
        steps: STEPS,
        memory,
    }
}
