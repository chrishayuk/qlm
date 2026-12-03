//! Composition: a relabelled copy of a graph inside a host graph behaves as the original with its
//! registers renamed, and continues where the host says when it would have halted.

use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_program::compose::relabel;
use qlm_program::graph::{Action, Control, GraphNode, Next, ProgramGraph};
use qlm_program::run;
use qlm_step::{Budget, Instr, Machine, Operand};
use qlm_store::{Capacity, Reg, Store};

fn apply(op: AluOp, dst: usize, a: usize, b: usize) -> Instr {
    Instr::Apply {
        op,
        dst: Reg(dst),
        args: vec![Operand::Reg(Reg(a)), Operand::Reg(Reg(b))],
    }
}

/// r0 += r1 * r2 by repeated addition (registers 3 and 4 hold 0 and 1).
fn mul() -> ProgramGraph {
    let cmp = |cells| Control::Compare {
        a: Reg(1),
        b: Reg(3),
        cells,
    };
    ProgramGraph::new(vec![
        GraphNode {
            action: Action::Instr(apply(AluOp::Sub, 1, 1, 4)),
            control: cmp([Some(Next::Halt), Some(Next::Node(1)), Some(Next::Node(1))]),
        },
        GraphNode {
            action: Action::Instr(apply(AluOp::Add, 0, 0, 2)),
            control: cmp([Some(Next::Node(0)), Some(Next::Halt), Some(Next::Node(0))]),
        },
    ])
}

fn run_regs(g: &ProgramGraph, regs: &[i64], constants: [usize; 2]) -> Vec<Value> {
    let vals = regs.iter().map(|&v| Value::Int(BigInt::from(v))).collect();
    let mut store = Store::new(
        vals,
        Capacity {
            cells: 0,
            bits: 1 << 16,
        },
    )
    .unwrap();
    for r in constants {
        store.protect(Reg(r)).unwrap();
    }
    let budget = Budget {
        steps: 10_000,
        trace_bits: 1 << 30,
    };
    let mut m = Machine::new(store, Alu::new(Limits::bounded(1024, 4096)), budget);
    run(&mut m, &g.to_rules().unwrap(), "start", &mut Vec::new()).unwrap();
    m.store().register_values().to_vec()
}

fn int(v: i64) -> Value {
    Value::Int(BigInt::from(v))
}

#[test]
fn identity_copy_is_the_same_program() {
    let copy = ProgramGraph::new(relabel(&mul(), &|r| r, 0, Some(Next::Halt)));
    assert_eq!(copy, mul());
}

#[test]
fn renamed_copy_inside_a_host() {
    // host: n0: r4 := r4 + r0 ... no: the host first clears r5, then runs mul with
    // acc -> r5, counter -> r2, multiplicand -> r1, then copies r5 into r0 and halts.
    // registers: 0..=5 data, 6 = 0, 7 = 1.
    let map = |r: Reg| Reg([5, 2, 1, 6, 7][r.0]);
    let mut nodes = vec![GraphNode {
        action: Action::Instr(apply(AluOp::Sub, 5, 5, 5)),
        control: Control::Always(Some(Next::Node(1))),
    }];
    nodes.extend(relabel(&mul(), &map, 1, Some(Next::Node(3))));
    nodes.push(GraphNode {
        action: Action::Instr(apply(AluOp::Add, 0, 5, 6)),
        control: Control::Always(Some(Next::Halt)),
    });
    let host = ProgramGraph::new(nodes);
    host.validate().unwrap();
    let regs = run_regs(&host, &[0, 7, 6, 0, 0, 99, 0, 1], [6, 7]);
    assert_eq!(regs[0], int(42));
    assert_eq!(regs[5], int(42));
}

#[test]
fn empty_exit_is_left_open() {
    let copy = relabel(&mul(), &|r| r, 4, None);
    assert_eq!(copy[0].cell(0), None);
    assert_eq!(copy[0].cell(1), Some(Next::Node(5)));
    assert_eq!(copy[1].cell(0), Some(Next::Node(4)));
}
