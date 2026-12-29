//! A register copy (`WRITE rD rS`) inside a promoted operation: the search's fast evaluator runs it as
//! `qlm_program::exec` does, so a search that needs the operation finds it; and an operation with a
//! step the fast evaluator cannot run is refused when the space is built, never silently left
//! unfound (mid-training's TRANSFER-001 finding, 15 Dec: a compiled power program with a COPY was
//! never found by search though exec ran it).

mod common;
use common::limits;
use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_program::exec::{self, Work};
use qlm_program::graph::{
    Action, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound,
};
use qlm_program::step::{Instr, Operand, Target};
use qlm_program::store::Reg;
use qlm_synth::eval::{self, Unrunnable};
use qlm_synth::refine::{acquire, Plan};
use qlm_synth::search::Order;
use qlm_synth::space::{Space, SpaceError};
use qlm_synth::task::{Example, Frame, Task, Vocabulary};

fn node(action: Action, next: Next) -> GraphNode {
    GraphNode {
        action,
        control: Control::Always(Some(next)),
    }
}

fn add(dst: usize, a: usize, b: usize) -> Action {
    Action::Instr(Instr::Apply {
        op: AluOp::Add,
        dst: Reg(dst),
        args: vec![Operand::Reg(Reg(a)), Operand::Reg(Reg(b))],
    })
}

fn copy(dst: usize, src: usize) -> Action {
    Action::Instr(Instr::Write {
        target: Target::Reg(Reg(dst)),
        src: Operand::Reg(Reg(src)),
    })
}

/// r0 = 3 * r1: COPY r0 <- r1, then r0 += r1 twice.
fn triple(first: Action) -> Operation {
    Operation {
        graph: ProgramGraph::new(vec![
            node(first, Next::Node(1)),
            node(add(0, 0, 1), Next::Node(2)),
            node(add(0, 0, 1), Next::Halt),
        ]),
        data: 3,
        constants: vec![Value::Int(BigInt::from(0)), Value::Int(BigInt::from(1))],
        inputs: vec![Reg(1)],
        outputs: vec![Reg(0)],
        steps: StepBound {
            base: 8,
            per_unit: 0,
            max: 100,
        },
        memory: Memory::None,
    }
}

#[test]
fn a_copy_runs_in_the_fast_evaluator_as_in_exec() {
    let alu = Alu::new(Limits::bounded(4096, 8192));
    let op = triple(copy(0, 1));
    for x in [-7i64, 0, 1, 5, 1 << 40] {
        let fast = eval::call_one(&op, &[x], &[], &mut Work::new(1 << 20));
        let exact = exec::call_one(
            &op,
            &[Value::Int(BigInt::from(x))],
            &alu,
            1 << 20,
            None,
            &mut Work::new(1 << 20),
        )
        .ok();
        assert_eq!(fast, Some(3 * x), "{x}");
        assert_eq!(fast.map(|v| Value::Int(BigInt::from(v))), exact, "{x}");
    }
}

fn task() -> Task {
    Task {
        frame: Frame {
            data: 3,
            constants: vec![0, 1],
        },
        vocabulary: Vocabulary {
            ops: vec![AluOp::Add, AluOp::Sub],
            read: false,
        },
        output: 0,
        further: vec![],
    }
}

/// Tripling takes one node only through the operation (ADD and SUB alone need two): the search finds
/// it, a call of the operation with the copy inside.
#[test]
fn search_finds_a_one_node_call_of_an_operation_with_a_copy() {
    let t = task();
    let space = Space::with_operations(&t, &[triple(copy(0, 1))]).unwrap();
    let ex = |x: i64| Example {
        inputs: vec![(1, x)],
        memory: vec![],
        output: 3 * x,
        further: vec![],
        budget: 40,
        size: x.unsigned_abs(),
    };
    let initial = [ex(2), ex(5)];
    let pool: Vec<Example> = (-6..=9).map(ex).collect();
    let plan = Plan {
        max_nodes: 1,
        max_expansions_per_query: 1_000_000,
        max_steps_per_query: 1_000_000_000,
        max_rounds: 10,
        limits: limits(),
        order: Order::ReuseFirst,
        call_slots: 0,
    };
    let a = acquire(&t, &space, &initial, &pool, plan, None).unwrap();
    let g = a.program.expect("found through the operation");
    assert_eq!(g.nodes.len(), 1);
    assert!(matches!(g.nodes[0].action, Action::Call(_)), "{g:?}");
}

/// A step the fast evaluator cannot run is refused when the space is built, with what and where.
#[test]
fn an_operation_with_a_step_search_cannot_run_is_refused() {
    let t = task();
    let refused = |first: Action, why: Unrunnable| {
        assert_eq!(
            Space::with_operations(&t, &[triple(first)]),
            Err(SpaceError::Unrunnable {
                operation: 0,
                node: 0,
                why
            })
        );
    };
    // a write to memory is refused already as an invalid operation (an operation without memory)
    let mut writes = triple(Action::Instr(Instr::Write {
        target: Target::Mem(Operand::Reg(Reg(1))),
        src: Operand::Reg(Reg(1)),
    }));
    assert_eq!(
        Space::with_operations(&t, std::slice::from_ref(&writes)),
        Err(SpaceError::BadOperation(0))
    );
    // and by the evaluator's own check, should validity ever admit it
    writes.memory = Memory::ReadOnly;
    assert_eq!(
        eval::unrunnable(&writes.graph),
        Some((0, Unrunnable::MemoryWrite))
    );
    // HALT as an action is refused already as an invalid graph; the evaluator's check names it too
    let halts = triple(Action::Instr(Instr::Halt));
    assert_eq!(
        Space::with_operations(&t, std::slice::from_ref(&halts)),
        Err(SpaceError::BadOperation(0))
    );
    assert_eq!(eval::unrunnable(&halts.graph), Some((0, Unrunnable::Halt)));
    refused(
        Action::Instr(Instr::Apply {
            op: AluOp::Lt,
            dst: Reg(0),
            args: vec![Operand::Reg(Reg(1)), Operand::Reg(Reg(1))],
        }),
        Unrunnable::Apply {
            op: AluOp::Lt,
            args: 2,
        },
    );
    refused(
        Action::Instr(Instr::Apply {
            op: AluOp::Add,
            dst: Reg(0),
            args: vec![Operand::Reg(Reg(1))],
        }),
        Unrunnable::Apply {
            op: AluOp::Add,
            args: 1,
        },
    );
    refused(
        Action::Instr(Instr::Write {
            target: Target::Reg(Reg(0)),
            src: Operand::Lit(Value::Bool(true)),
        }),
        Unrunnable::Literal,
    );
    // nested: an operation calling one with such a step is refused at its call's node
    let mut outer = triple(copy(0, 1));
    outer.graph.operations = vec![triple(Action::Instr(Instr::Apply {
        op: AluOp::Eq,
        dst: Reg(0),
        args: vec![Operand::Reg(Reg(1)), Operand::Reg(Reg(1))],
    }))];
    outer.graph.nodes[1].action = Action::Call(qlm_program::graph::Call {
        operation: 0,
        dsts: vec![Reg(0)],
        args: vec![Reg(1)],
        window: None,
    });
    assert_eq!(
        Space::with_operations(&t, &[outer]),
        Err(SpaceError::Unrunnable {
            operation: 0,
            node: 1,
            why: Unrunnable::Apply {
                op: AluOp::Eq,
                args: 2
            }
        })
    );
}

#[test]
fn repeated_calls_validate_the_shared_callee_once_per_graph() {
    let mut op = triple(copy(0, 1));
    for _ in 0..32 {
        let mut parent = triple(copy(0, 1));
        parent.graph.operations = vec![op];
        for node in &mut parent.graph.nodes[..2] {
            node.action = Action::Call(qlm_program::graph::Call {
                operation: 0,
                dsts: vec![Reg(0)],
                args: vec![Reg(1)],
                window: None,
            });
        }
        op = parent;
    }
    assert_eq!(eval::unrunnable(&op.graph), None);
}
