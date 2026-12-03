//! The search's fast evaluation of a call agrees with the exact engine (`qlm_program::exec`)
//! wherever it gives a value, including at the boundary of the step allowance; and it refuses
//! exactly when the exact engine fails, for results within `i64`.

mod common;
use common::Gen;
use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_program::exec;
use qlm_program::graph::{Action, Control, GraphNode, Next, Operation, ProgramGraph, StepBound};
use qlm_step::{Instr, Operand};
use qlm_store::Reg;
use qlm_synth::eval;

fn apply(op: AluOp, dst: usize, a: usize, b: usize) -> Action {
    Action::Instr(Instr::Apply {
        op,
        dst: Reg(dst),
        args: vec![Operand::Reg(Reg(a)), Operand::Reg(Reg(b))],
    })
}

/// r0 += r1 * r2 by repeated addition (r3 = 0, r4 = 1); about 2 * r1 steps.
fn mul(base: u64, per_unit: u64) -> Operation {
    let cmp = |cells| Control::Compare {
        a: Reg(1),
        b: Reg(3),
        cells,
    };
    Operation {
        graph: ProgramGraph::new(vec![
            GraphNode {
                action: apply(AluOp::Sub, 1, 1, 4),
                control: cmp([Some(Next::Halt), Some(Next::Node(1)), Some(Next::Node(1))]),
            },
            GraphNode {
                action: apply(AluOp::Add, 0, 0, 2),
                control: cmp([Some(Next::Node(0)), Some(Next::Halt), Some(Next::Node(0))]),
            },
        ]),
        data: 3,
        constants: vec![Value::Int(BigInt::from(0)), Value::Int(BigInt::from(1))],
        inputs: vec![Reg(1), Reg(2)],
        output: Reg(0),
        steps: StepBound {
            base,
            per_unit,
            max: 60,
        },
    }
}

#[test]
fn fast_calls_agree_with_exact_calls() {
    let alu = Alu::new(Limits::bounded(4096, 8192));
    let mut g = Gen(11);
    let mut agreed = (0, 0);
    for _ in 0..4000 {
        let (x, y) = (g.range(-3, 40), g.range(-1000, 1000));
        let op = mul(g.range(0, 30) as u64, g.range(0, 2) as u64);
        let fast = eval::call(&op, &[x, y], &mut 0);
        let args = [Value::Int(BigInt::from(x)), Value::Int(BigInt::from(y))];
        let exact = exec::call(&op, &args, &alu, 1 << 20).ok();
        assert_eq!(
            fast.map(|v| Value::Int(BigInt::from(v))),
            exact,
            "x {x} y {y} steps {:?}",
            op.steps
        );
        if fast.is_some() {
            agreed.0 += 1;
        } else {
            agreed.1 += 1;
        }
    }
    // both outcomes are exercised: results, and allowances too small
    assert!(agreed.0 > 500 && agreed.1 > 500, "{agreed:?}");
}

/// Both executors refuse a write to one of the operation's constants (finding 3) and a wrong number
/// of arguments (finding 5).
#[test]
fn both_refuse_a_constant_write_and_a_wrong_argument_count() {
    let alu = Alu::new(Limits::bounded(4096, 8192));
    let int = |v: i64| Value::Int(BigInt::from(v));
    let mut writes = mul(30, 4);
    writes.graph = ProgramGraph::new(vec![GraphNode {
        action: apply(AluOp::Add, 4, 1, 2), // register 4 is the constant 1
        control: Control::Always(Some(Next::Halt)),
    }]);
    assert!(exec::call(&writes, &[int(2), int(3)], &alu, 1 << 20).is_err());
    assert_eq!(eval::call(&writes, &[2, 3], &mut 0), None);
    let op = mul(30, 2);
    for args in [&[][..], &[2], &[2, 3, 4]] {
        assert_eq!(eval::call(&op, args, &mut 0), None, "{args:?}");
    }
    assert_eq!(eval::call(&op, &[2, 3], &mut 0), Some(6));
}
