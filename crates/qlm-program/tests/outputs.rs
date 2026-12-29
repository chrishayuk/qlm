//! Operations with several results: declared in order, received by one destination each, written
//! by one machine step each; a call that fails writes nothing; malformed interfaces are refused.

mod ops;

use ops::{apply, call, int, machine, quot_mod, regs, then, STEPS};
use qlm_alu::AluOp;
use qlm_program::exec::{self, ExecError, Work};
use qlm_program::graph::{GraphError, Memory, Next, Operation, ProgramGraph};
use qlm_program::step::{Instr, Operand, StepError, Target};
use qlm_program::store::{Reg, StoreError};

/// `(r0, r1) := L0(r2, r3)`, then halt.
fn host(dsts: &[usize]) -> ProgramGraph {
    ProgramGraph {
        nodes: vec![then(call(0, dsts, &[2, 3], None), Next::Halt)],
        operations: vec![quot_mod()],
    }
}

#[test]
fn results_come_in_declared_order() {
    let run = |op: &Operation, a: i64, b: i64| {
        let mut work = Work::new(1000);
        exec::call(op, &[int(a), int(b)], &ops::alu(), 1 << 16, None, &mut work)
    };
    assert_eq!(run(&quot_mod(), 17, 5), Ok(vec![int(3), int(2)]));
    assert_eq!(run(&quot_mod(), -17, 5), Ok(vec![int(-4), int(3)]));
    // the same program with its outputs declared the other way round gives them the other way
    let mut swapped = quot_mod();
    swapped.outputs = vec![Reg(3), Reg(2)];
    assert_eq!(run(&swapped, 17, 5), Ok(vec![int(2), int(3)]));
    // an output may be an argument register, and one register may not be two outputs
    let mut echo = quot_mod();
    echo.outputs = vec![Reg(3), Reg(0), Reg(2)];
    assert_eq!(run(&echo, 17, 5), Ok(vec![int(2), int(17), int(3)]));
    // a failing program has no results at all
    assert!(matches!(run(&quot_mod(), 1, 0), Err(ExecError::Step(_))));
}

#[test]
fn the_single_result_path_refuses_another_number() {
    let mut work = Work::new(1000);
    let args = [int(17), int(5)];
    assert_eq!(
        exec::call_one(&quot_mod(), &args, &ops::alu(), 1 << 16, None, &mut work),
        Err(ExecError::Outputs { declared: 2 })
    );
    assert_eq!(work.used, 0);
    let mut one = quot_mod();
    one.outputs = vec![Reg(3)];
    assert_eq!(
        exec::call_one(&one, &args, &ops::alu(), 1 << 16, None, &mut work),
        Ok(int(2))
    );
}

#[test]
fn a_call_writes_each_result_by_one_step_in_order() {
    let mut m = machine(&[0, 0, 17, 5], &[], &[], 100);
    let mut work = Work::new(1000);
    exec::run(&mut m, &host(&[1, 0]), &mut work).unwrap();
    assert_eq!(regs(&m), [int(2), int(3), int(17), int(5)]);
    // two writes, in the order of the outputs, then the halt: 3 steps of the caller
    let write = |r: usize, v: i64| Instr::Write {
        target: Target::Reg(Reg(r)),
        src: Operand::Lit(int(v)),
    };
    let trace: Vec<&Instr> = m.trace().iter().map(|s| &s.instr).collect();
    assert_eq!(trace, [&write(1, 3), &write(0, 2), &Instr::Halt]);
    assert_eq!(m.steps_used(), 3);
    // work: the caller's 2 writes and the callee's 2 instructions (a halt is not counted as work,
    // as ever)
    assert_eq!(work.used, 4);
}

#[test]
fn a_call_that_cannot_write_every_result_writes_none() {
    let before = [int(70), int(80), int(17), int(5)];
    let fresh = |steps| machine(&[70, 80, 17, 5], &[], &[], steps);
    // the callee fails
    let mut m = machine(&[70, 80, 17, 0], &[], &[], 100);
    let r = exec::run(&mut m, &host(&[0, 1]), &mut Work::new(1000));
    assert!(matches!(r, Err(ExecError::Call { node: 0, .. })));
    assert_eq!(regs(&m)[..2], before[..2]);
    assert!(m.trace().is_empty());
    // one step left for two writes: refused before the call runs
    let mut m = fresh(1);
    let mut work = Work::new(1000);
    assert_eq!(
        exec::run(&mut m, &host(&[0, 1]), &mut work),
        Err(ExecError::Step(StepError::BudgetExhausted { steps: 1 }))
    );
    assert_eq!(
        (regs(&m), work.used, m.steps_used()),
        (before.to_vec(), 0, 0)
    );
    // one unit of work left for two writes: refused, and the limit is spent
    let mut m = fresh(100);
    let mut work = Work::new(1);
    assert_eq!(
        exec::run(&mut m, &host(&[0, 1]), &mut work),
        Err(ExecError::Work)
    );
    assert_eq!((regs(&m), work.used), (before.to_vec(), 1));
    // the second destination does not exist: the first is not written either
    let mut m = fresh(100);
    let r = exec::run(&mut m, &host(&[0, 9]), &mut Work::new(1000));
    assert!(matches!(
        r,
        Err(ExecError::Step(StepError::Store(
            StoreError::NoRegister { .. }
        )))
    ));
    assert_eq!(regs(&m), before);
    assert!(m.trace().is_empty());
    // the second destination is read-only
    let mut m = machine(&[70, 80, 17, 5], &[1], &[], 100);
    let r = exec::run(&mut m, &host(&[0, 1]), &mut Work::new(1000));
    assert_eq!(
        r,
        Err(ExecError::Step(StepError::Store(StoreError::ReadOnly {
            reg: Reg(1)
        })))
    );
    assert_eq!(regs(&m), before);
    // the trace has room for one record, not two
    let store = ops::store(&before, &[], &[]);
    let budget = qlm_program::step::Budget {
        steps: 100,
        trace_bits: 200,
    };
    let mut m = qlm_program::step::Machine::new(store, ops::alu(), budget);
    let r = exec::run(&mut m, &host(&[0, 1]), &mut Work::new(1000));
    assert_eq!(r, Err(ExecError::Step(StepError::TraceFull { bits: 200 })));
    assert_eq!(regs(&m), before);
}

#[test]
fn malformed_outputs_are_refused() {
    let bad = |change: &dyn Fn(&mut Operation)| {
        let mut op = quot_mod();
        change(&mut op);
        assert!(!op.is_valid());
        let mut g = host(&[0, 1]);
        g.operations[0] = op.clone();
        assert_eq!(g.validate(), Err(GraphError::BadOperation(0)));
        let mut work = Work::new(100);
        let r = exec::call(&op, &[int(1), int(1)], &ops::alu(), 64, None, &mut work);
        assert_eq!(r, Err(ExecError::Operation));
    };
    // no output
    bad(&|o| o.outputs.clear());
    // an output outside the data registers (a constant, and beyond the frame)
    bad(&|o| {
        o.constants = vec![int(1)];
        o.outputs = vec![Reg(2), Reg(4)];
    });
    bad(&|o| o.outputs = vec![Reg(2), Reg(9)]);
    // the same register twice
    bad(&|o| o.outputs = vec![Reg(2), Reg(2)]);
    bad(&|o| o.outputs = vec![Reg(2), Reg(3), Reg(2)]);
}

#[test]
fn malformed_destinations_are_refused() {
    assert_eq!(host(&[0, 1]).validate(), Ok(()));
    // the wrong number of destinations, either way
    for dsts in [&[0][..], &[0, 1, 2], &[]] {
        assert_eq!(
            host(dsts).validate(),
            Err(GraphError::BadCall(0)),
            "{dsts:?}"
        );
        let mut m = machine(&[0, 0, 17, 5], &[], &[], 100);
        let r = exec::run(&mut m, &host(dsts), &mut Work::new(100));
        assert_eq!(r, Err(ExecError::Graph(GraphError::BadCall(0))));
    }
    // the same destination twice
    assert_eq!(host(&[1, 1]).validate(), Err(GraphError::BadCall(0)));
    // a destination that is a constant of the frame, or outside it
    let g = host(&[0, 3]);
    assert_eq!(g.validate_frame(3, 1), Err(GraphError::WritesConstant(0)));
    assert_eq!(g.validate_frame(4, 0), Ok(()));
    assert_eq!(
        host(&[0, 4]).validate_frame(4, 0),
        Err(GraphError::BadRegister(0))
    );
    // so an operation whose program does that is no operation
    let outer = Operation {
        graph: host(&[0, 3]),
        data: 3,
        constants: vec![int(5)],
        inputs: vec![Reg(2)],
        outputs: vec![Reg(0)],
        steps: STEPS,
        memory: Memory::None,
    };
    assert!(!outer.is_valid());
}

#[test]
fn several_results_nest() {
    // (q, r) of (a, b), then (q + r, q - r): an operation with two results calling another
    let inner = Operation {
        graph: ProgramGraph {
            nodes: vec![
                then(call(0, &[2, 3], &[0, 1], None), Next::Node(1)),
                then(apply(AluOp::Add, 4, 2, 3), Next::Node(2)),
                then(apply(AluOp::Sub, 5, 2, 3), Next::Halt),
            ],
            operations: vec![quot_mod()],
        },
        data: 6,
        constants: vec![],
        inputs: vec![Reg(0), Reg(1)],
        outputs: vec![Reg(4), Reg(5)],
        steps: STEPS,
        memory: Memory::None,
    };
    let mut work = Work::new(1000);
    let r = exec::call(
        &inner,
        &[int(17), int(5)],
        &ops::alu(),
        1 << 16,
        None,
        &mut work,
    );
    assert_eq!(r, Ok(vec![int(5), int(1)]));
    // inner: 2 writes + 2 instructions; innermost: 2 instructions
    assert_eq!(work.used, 6);
    // an allowance that covers the callee's instructions but not both of its writes
    let mut tight = inner.clone();
    tight.steps.base = 2;
    tight.steps.max = 2;
    let r = exec::call(
        &tight,
        &[int(17), int(5)],
        &ops::alu(),
        1 << 16,
        None,
        &mut work,
    );
    assert_eq!(
        r,
        Err(ExecError::Step(StepError::BudgetExhausted { steps: 2 }))
    );
}
