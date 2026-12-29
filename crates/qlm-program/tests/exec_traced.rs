//! The traced call (`exec::call_traced`): the same execution as `exec::call`, with the call's own machine
//! records kept within a caller-supplied trace bound; replay from the initial store reproduces the last one;
//! a nested call leaves one literal `WRITE` per result in the caller's trace, never its inner steps.

use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_program::exec::{self, ExecError, Work};
use qlm_program::graph::{
    Action, Call, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound,
};
use qlm_program::step::{replay, Instr, Operand, StepError, Target};
use qlm_program::store::Reg;

fn int(v: i64) -> Value {
    Value::Int(BigInt::from(v))
}

fn alu() -> Alu {
    Alu::new(Limits::bounded(1024, 4096))
}

fn apply(op: AluOp, dst: usize, a: usize, b: usize) -> Action {
    Action::Instr(Instr::Apply {
        op,
        dst: Reg(dst),
        args: vec![Operand::Reg(Reg(a)), Operand::Reg(Reg(b))],
    })
}

/// r0 := r1 * r2 by repeated addition (r1 > 0); registers 3 and 4 are the constants 0 and 1.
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
        constants: vec![int(0), int(1)],
        inputs: vec![Reg(1), Reg(2)],
        outputs: vec![Reg(0)],
        steps: StepBound {
            base: 4,
            per_unit: 4,
            max: 1 << 20,
        },
        memory: Memory::None,
    }
}

/// r0 := mul(r1, r2) by one call, then halt.
fn host() -> Operation {
    Operation {
        graph: ProgramGraph {
            nodes: vec![GraphNode {
                action: Action::Call(Call {
                    operation: 0,
                    dsts: vec![Reg(0)],
                    args: vec![Reg(1), Reg(2)],
                    window: None,
                }),
                control: Control::Always(Some(Next::Halt)),
            }],
            operations: vec![mul()],
        },
        data: 3,
        constants: vec![],
        inputs: vec![Reg(1), Reg(2)],
        outputs: vec![Reg(0)],
        steps: StepBound {
            base: 2,
            per_unit: 0,
            max: 2,
        },
        memory: Memory::None,
    }
}

const BITS: u64 = 1 << 16;

#[test]
fn the_traced_call_is_the_call() {
    for op in [mul(), host()] {
        for (a, b) in [(1, 5), (3, 4), (6, -7)] {
            let args = [int(a), int(b)];
            let (mut w1, mut w2) = (Work::new(1 << 20), Work::new(1 << 20));
            let plain = exec::call(&op, &args, &alu(), BITS, None, &mut w1).unwrap();
            let t = exec::call_traced(&op, &args, &alu(), BITS, u64::MAX, None, &mut w2).unwrap();
            assert_eq!(t.outcome.as_ref().unwrap(), &plain);
            assert_eq!(w1.used, w2.used, "the same work");
            assert_eq!(t.steps, t.trace.len() as u64);
            assert_eq!(t.trace.last().unwrap().instr, Instr::Halt);
            let last = replay(t.initial.clone(), alu(), &t.trace).unwrap();
            assert_eq!(last.register_values(), t.last.register_values());
            assert_eq!(last.reg(Reg(0)).unwrap(), &plain[0]);
        }
    }
}

#[test]
fn a_nested_call_is_one_literal_write_in_the_callers_trace() {
    let t = exec::call_traced(
        &host(),
        &[int(3), int(4)],
        &alu(),
        BITS,
        u64::MAX,
        None,
        &mut Work::new(1 << 20),
    )
    .unwrap();
    assert_eq!(t.trace.len(), 2, "the call's WRITE and the HALT");
    assert_eq!(
        t.trace[0].instr,
        Instr::Write {
            target: Target::Reg(Reg(0)),
            src: Operand::Lit(int(12)),
        }
    );
    assert!(
        t.trace[0].reads.is_empty(),
        "the callee's reads are not the caller's"
    );
}

/// The trace says which records are a callee's results (review F7c): position, node, callee id and
/// argument registers; a program without calls has none, and a failed call leaves none.
#[test]
fn the_nested_calls_are_marked_in_the_trace() {
    let t = exec::call_traced(
        &host(),
        &[int(3), int(4)],
        &alu(),
        BITS,
        u64::MAX,
        None,
        &mut Work::new(1 << 20),
    )
    .unwrap();
    assert_eq!(
        t.calls,
        vec![exec::NestedCall {
            record: 0,
            node: 0,
            callee: qlm_program::capability::id(&mul()).unwrap(),
            args: vec![Reg(1), Reg(2)],
        }]
    );
    let plain = exec::call_traced(
        &mul(),
        &[int(3), int(4)],
        &alu(),
        BITS,
        u64::MAX,
        None,
        &mut Work::new(1 << 20),
    )
    .unwrap();
    assert!(plain.calls.is_empty());
    // the callee's own work runs out: the call fails, and no result is marked
    let short = exec::call_traced(
        &host(),
        &[int(3), int(4)],
        &alu(),
        BITS,
        u64::MAX,
        None,
        &mut Work::new(3),
    )
    .unwrap();
    assert!(short.outcome.is_err() && short.calls.is_empty());
}

#[test]
fn the_trace_bound_ends_the_trace_at_the_refused_step() {
    let args = [int(3), int(4)];
    let full = exec::call_traced(
        &mul(),
        &args,
        &alu(),
        BITS,
        u64::MAX,
        None,
        &mut Work::new(1 << 20),
    )
    .unwrap();
    let bits = qlm_program::step::record_bits(&full.trace[0].reads, &full.trace[0].writes)
        + qlm_program::step::record_bits(&full.trace[1].reads, &full.trace[1].writes);
    let t = exec::call_traced(
        &mul(),
        &args,
        &alu(),
        BITS,
        bits,
        None,
        &mut Work::new(1 << 20),
    )
    .unwrap();
    assert_eq!(t.trace, full.trace[..2]);
    assert!(
        matches!(t.outcome, Err(ExecError::Step(StepError::TraceFull { bits: b })) if b == bits),
        "{:?}",
        t.outcome
    );
    let last = replay(t.initial.clone(), alu(), &t.trace).unwrap();
    assert_eq!(last.register_values(), t.last.register_values());
}

#[test]
fn the_traced_call_is_deterministic() {
    let run = || {
        exec::call_traced(
            &mul(),
            &[int(5), int(9)],
            &alu(),
            BITS,
            u64::MAX,
            None,
            &mut Work::new(1 << 20),
        )
        .unwrap()
    };
    let (a, b) = (run(), run());
    assert_eq!(a.trace, b.trace);
    assert_eq!(a.outcome, b.outcome);
}

#[test]
fn refusals_before_any_step() {
    let mut w = Work::new(1 << 20);
    assert!(matches!(
        exec::call_traced(&mul(), &[int(1)], &alu(), BITS, u64::MAX, None, &mut w),
        Err(ExecError::Arity {
            expected: 2,
            given: 1
        })
    ));
    let mut reads = mul();
    reads.memory = Memory::ReadOnly;
    assert!(matches!(
        exec::call_traced(
            &reads,
            &[int(1), int(2)],
            &alu(),
            BITS,
            u64::MAX,
            None,
            &mut w
        ),
        Err(ExecError::NoMemory)
    ));
    // a spent allowance is an outcome, with the steps before it recorded
    let mut tight = mul();
    tight.steps = StepBound {
        base: 2,
        per_unit: 0,
        max: 2,
    };
    let t = exec::call_traced(
        &tight,
        &[int(5), int(2)],
        &alu(),
        BITS,
        u64::MAX,
        None,
        &mut w,
    )
    .unwrap();
    assert_eq!(t.trace.len(), 2);
    assert!(t.outcome.is_err());
}

/// What `Work` counts (review F7a): every action, not the final `HALT` the machine also takes.
#[test]
fn work_counts_the_actions_not_the_halt() {
    let mut w = Work::new(1 << 20);
    let t = exec::call_traced(
        &mul(),
        &[int(3), int(4)],
        &alu(),
        BITS,
        u64::MAX,
        None,
        &mut w,
    )
    .unwrap();
    assert_eq!(t.trace.last().unwrap().instr, Instr::Halt);
    assert_eq!(t.steps, w.used + 1);
    // exactly the actions' work suffices
    let mut exact = Work::new(w.used);
    assert!(exec::call(&mul(), &[int(3), int(4)], &alu(), BITS, None, &mut exact).is_ok());
}
