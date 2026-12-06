//! Behaviour rows: a row is exactly the operator's executions over the domain, indexed by output;
//! it is built once, charged to the caller's meter like the term search charges executions, and
//! refused (never truncated) when a limit is reached.

use qlm_alu::{AluOp, BigInt, Value};
use qlm_program::graph::{
    Action, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound,
};
use qlm_step::{Instr, Operand};
use qlm_store::Reg;
use qlm_synth::budget::{Meter, Spent};
use qlm_synth::eval;
use qlm_synth::rows::{Domain, RowError, RowPlan, Rows, MAX_DOMAIN};
use qlm_synth::term::Operator;

fn apply(op: AluOp, dst: usize, a: usize, b: usize) -> Action {
    Action::Instr(Instr::Apply {
        op,
        dst: Reg(dst),
        args: vec![Operand::Reg(Reg(a)), Operand::Reg(Reg(b))],
    })
}

/// x * y for x >= 0 by repeated addition (2x steps; 1 for x = 0), allowance 4 + 2 * (|x| + |y|).
fn mul() -> Operation {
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
        outputs: vec![Reg(0)],
        steps: StepBound {
            base: 4,
            per_unit: 2,
            max: 1 << 20,
        },
        memory: Memory::None,
    }
}

/// M[a] + b: reads memory.
fn look() -> Operation {
    Operation {
        graph: ProgramGraph::new(vec![
            GraphNode {
                action: Action::Instr(Instr::Read {
                    dst: Reg(0),
                    addr: Operand::Reg(Reg(1)),
                }),
                control: Control::Always(Some(Next::Node(1))),
            },
            GraphNode {
                action: apply(AluOp::Add, 0, 0, 2),
                control: Control::Always(Some(Next::Halt)),
            },
        ]),
        data: 3,
        constants: vec![],
        inputs: vec![Reg(1), Reg(2)],
        outputs: vec![Reg(0)],
        steps: StepBound {
            base: 8,
            per_unit: 0,
            max: 8,
        },
        memory: Memory::ReadOnly,
    }
}

fn plan(lo: i64, hi: i64) -> RowPlan {
    RowPlan {
        domain: Domain { lo, hi },
        executions_per_expansion: 4,
        max_rows: 64,
    }
}

const ADD: Operator = Operator::Alu(AluOp::Add);
const MOD: Operator = Operator::Alu(AluOp::Mod);

#[test]
fn a_row_is_the_operators_executions_indexed_by_output() {
    let ops = [mul(), look()];
    let mut rows = Rows::new(&ops, plan(-3, 9)).unwrap();
    let mut meter = Meter::new(1000, 100_000);
    // w mod 4, w free on the left: each remainder from the values giving it, ascending
    let row = rows
        .row(MOD, 0, &[4], (0, &[]), &mut meter)
        .unwrap()
        .clone();
    assert_eq!(row.giving(1), &[-3, 1, 5, 9]);
    assert_eq!(row.giving(4), &[] as &[i64]);
    assert_eq!(row.defined(), 13);
    let outputs: Vec<i64> = row.outputs().map(|(o, _)| o).collect();
    assert_eq!(outputs, [0, 1, 2, 3]);
    // 7 mod w, w free on the right: undefined at w = 0, which is in no entry
    let row = rows
        .row(MOD, 1, &[7], (0, &[]), &mut meter)
        .unwrap()
        .clone();
    assert_eq!(row.defined(), 12);
    assert_eq!(row.giving(1), &[-3, -2, 2, 3, 6]);
    assert_eq!(row.giving(0), &[-1, 1, 7]);
    // every row inverts its operator on the domain, for calls too
    for (op, position, known) in [
        (ADD, 0, 5),
        (Operator::Call(0), 0, 3),
        (Operator::Call(0), 1, 3),
    ] {
        let row = rows
            .row(op, position, &[known], (0, &[]), &mut meter)
            .unwrap()
            .clone();
        for w in -3..=9 {
            let (x, y) = if position == 0 {
                (w, known)
            } else {
                (known, w)
            };
            let v = match op {
                Operator::Alu(a) => eval::apply(a, x, y),
                _ => eval::call_one(&ops[0], &[x, y], &[], &mut meter.work),
            };
            match v {
                Some(v) => assert!(row.giving(v).contains(&w), "{op:?} {x} {y}"),
                None => assert!(row.outputs().all(|(_, ws)| !ws.contains(&w))),
            }
        }
    }
}

#[test]
fn rows_of_memory_readers_belong_to_one_memory() {
    let ops = [mul(), look()];
    let mut rows = Rows::new(&ops, plan(0, 3)).unwrap();
    let mut meter = Meter::new(1000, 100_000);
    let (m0, m1): (&[i64], &[i64]) = (&[5, 6, 7], &[9, 9]);
    let row = rows
        .row(Operator::Read, 0, &[], (0, m0), &mut meter)
        .unwrap();
    assert_eq!((row.giving(6), row.defined()), (&[1i64][..], 3));
    let row = rows
        .row(Operator::Read, 0, &[], (1, m1), &mut meter)
        .unwrap();
    assert_eq!((row.giving(9), row.defined()), (&[0i64, 1][..], 2));
    let row = rows
        .row(Operator::Call(1), 0, &[10], (0, m0), &mut meter)
        .unwrap();
    assert_eq!(row.giving(17), &[2]);
    assert_eq!(rows.stats().rows, 3);
    // an operator that reads nothing has one row whatever the example
    rows.row(ADD, 0, &[1], (0, m0), &mut meter).unwrap();
    rows.row(ADD, 0, &[1], (1, m1), &mut meter).unwrap();
    assert_eq!(rows.stats().rows, 4);
    assert_eq!(rows.reads(Operator::Call(1)), Ok(true));
    assert_eq!(rows.reads(Operator::Call(0)), Ok(false));
}

#[test]
fn cost_is_charged_once_per_row_to_the_callers_meter() {
    let ops = [mul()];
    let mut rows = Rows::new(&ops, plan(0, 9)).unwrap();
    let mut meter = Meter::new(1000, 100_000);
    rows.row(ADD, 0, &[1], (0, &[]), &mut meter).unwrap();
    // 10 executions: 3 expansions at 4 per expansion, one step each
    assert_eq!((meter.expansions, meter.work.used), (3, 10));
    rows.row(ADD, 0, &[1], (0, &[]), &mut meter).unwrap();
    assert_eq!((meter.expansions, meter.work.used), (3, 10));
    // a call costs its own steps as well: x = 0..=9 free, 1 + 2 + 4 + .. + 18 = 91, and one each
    rows.row(Operator::Call(0), 0, &[2], (0, &[]), &mut meter)
        .unwrap();
    assert_eq!((meter.expansions, meter.work.used), (6, 10 + 91 + 10));
    let s = rows.stats();
    assert_eq!(
        (s.rows, s.executions, s.expansions, s.steps),
        (2, 20, 6, 111)
    );
}

#[test]
fn limits_refuse_and_never_truncate() {
    let ops = [mul()];
    let none: (usize, &[i64]) = (0, &[]);
    let bad = |p: RowPlan| Rows::new(&ops, p).err();
    assert_eq!(bad(plan(1, 0)), Some(RowError::Plan));
    assert_eq!(bad(plan(0, MAX_DOMAIN as i64)), Some(RowError::Plan));
    assert_eq!(bad(plan(i64::MIN, i64::MAX)), Some(RowError::Plan));
    let zero = RowPlan {
        executions_per_expansion: 0,
        ..plan(0, 1)
    };
    assert_eq!(bad(zero), Some(RowError::Plan));
    assert_eq!(Domain { lo: -2, hi: 2 }.len(), 5);
    assert!(Domain { lo: 3, hi: 2 }.is_empty());

    let mut rows = Rows::new(&ops, plan(0, 9)).unwrap();
    let mut meter = Meter::new(1000, 100_000);
    let mut row = |op, position, known: &[i64], meter: &mut Meter| {
        rows.row(op, position, known, none, meter).map(|_| ())
    };
    assert_eq!(
        row(Operator::Alu(AluOp::Lt), 0, &[1], &mut meter),
        Err(RowError::Operator)
    );
    assert_eq!(
        row(Operator::Call(7), 0, &[1], &mut meter),
        Err(RowError::Operator)
    );
    assert_eq!(row(ADD, 2, &[1], &mut meter), Err(RowError::Arguments));
    assert_eq!(row(ADD, 0, &[1, 2], &mut meter), Err(RowError::Arguments));
    assert_eq!(
        row(Operator::Read, 0, &[1], &mut meter),
        Err(RowError::Arguments)
    );
    assert_eq!((meter.expansions, meter.work.used), (0, 0));
    // too few expansions: nothing is executed
    let mut small = Meter::new(2, 100_000);
    let spent = Err(RowError::Spent(Spent::Expansions));
    assert_eq!(row(ADD, 0, &[1], &mut small), spent);
    assert_eq!(small.work.used, 0);
    // too few steps: the row is not kept, and is built in full once there is work
    let mut small = Meter::new(1000, 7);
    assert_eq!(
        row(ADD, 0, &[1], &mut small),
        Err(RowError::Spent(Spent::Steps))
    );
    let mut small = Meter::new(1000, 60);
    let spent = Err(RowError::Spent(Spent::Steps));
    assert_eq!(row(Operator::Call(0), 0, &[2], &mut small), spent);
    assert_eq!(row(ADD, 0, &[1], &mut meter), Ok(()));
    assert_eq!(rows.stats().rows, 1);
    assert_eq!(
        rows.row(ADD, 0, &[1], none, &mut meter).unwrap().defined(),
        10
    );

    // most rows kept
    let tight = RowPlan {
        max_rows: 1,
        ..plan(0, 3)
    };
    let mut rows = Rows::new(&ops, tight).unwrap();
    assert!(rows.row(ADD, 0, &[1], none, &mut meter).is_ok());
    assert_eq!(
        rows.row(ADD, 0, &[2], none, &mut meter).err(),
        Some(RowError::Full)
    );
    assert!(rows.row(ADD, 0, &[1], none, &mut meter).is_ok());
    assert_eq!(rows.plan(), tight);
}
