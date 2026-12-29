//! Operations that read their caller's memory: only if declared, never written, the same in both
//! executors, never answered from the memory of calls, and kept by serialisation.

mod common;
use common::Gen;
use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_program::exec::{self, ExecError, Work};
use qlm_program::graph::{
    Action, Call, Control, GraphError, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound,
};
use qlm_program::step::{Instr, Operand, Target};
use qlm_program::store::{Address, Capacity, Location, Reg, Store, Write};
use qlm_synth::cache::Calls;
use qlm_synth::eval;
use qlm_synth::space::{Space, SpaceError};
use qlm_synth::task::{Frame, Task, Vocabulary};

fn int(v: i64) -> Value {
    Value::Int(BigInt::from(v))
}

fn read(dst: usize, addr: usize) -> Action {
    Action::Instr(Instr::Read {
        dst: Reg(dst),
        addr: Operand::Reg(Reg(addr)),
    })
}

fn sub(dst: usize, a: usize, b: usize) -> Action {
    Action::Instr(Instr::Apply {
        op: AluOp::Sub,
        dst: Reg(dst),
        args: vec![Operand::Reg(Reg(a)), Operand::Reg(Reg(b))],
    })
}

fn node(action: Action, control: Control) -> GraphNode {
    GraphNode { action, control }
}

fn op(nodes: Vec<GraphNode>, operations: Vec<Operation>, memory: Memory) -> Operation {
    Operation {
        graph: ProgramGraph { nodes, operations },
        data: 3,
        constants: vec![int(0), int(1)],
        inputs: vec![Reg(1), Reg(2)],
        outputs: vec![Reg(1)],
        steps: StepBound {
            base: 6,
            per_unit: 4,
            max: 1 << 12,
        },
        memory,
    }
}

/// r1 := M[r1], r2 times (r2 > 0).
fn hops(memory: Memory) -> Operation {
    let positive = Control::Compare {
        a: Reg(2),
        b: Reg(3),
        cells: [None, Some(Next::Halt), Some(Next::Node(0))],
    };
    op(
        vec![
            node(read(1, 1), Control::Always(Some(Next::Node(1)))),
            node(sub(2, 2, 4), positive),
        ],
        vec![],
        memory,
    )
}

fn calling(inner: Operation, memory: Memory) -> Operation {
    let c = Call {
        operation: 0,
        dsts: vec![Reg(1)],
        args: vec![Reg(1), Reg(2)],
        window: None,
    };
    op(
        vec![node(Action::Call(c), Control::Always(Some(Next::Halt)))],
        vec![inner],
        memory,
    )
}

fn store(memory: &[i64]) -> Store {
    let cap = Capacity {
        cells: memory.len(),
        bits: 1 << 20,
    };
    let mut s = Store::new(vec![int(0)], cap).unwrap();
    let w: Vec<Write> = (memory.iter().enumerate())
        .map(|(i, &v)| Write {
            to: Location::Mem(Address::Index(i.into())),
            value: int(v),
        })
        .collect();
    s.commit(&w).unwrap();
    s
}

fn exact(o: &Operation, args: [i64; 2], memory: &[i64], work: &mut Work) -> Option<Value> {
    let alu = Alu::new(Limits::bounded(64, 128));
    let args = args.map(int);
    exec::call_one(o, &args, &alu, 1 << 20, Some(&store(memory)), work).ok()
}

#[test]
fn access_is_declared_and_the_declaration_covers_what_is_called() {
    assert!(hops(Memory::ReadOnly).is_valid());
    assert!(!hops(Memory::None).is_valid(), "reads without declaring it");
    let inner = || hops(Memory::ReadOnly);
    assert!(calling(inner(), Memory::ReadOnly).is_valid());
    assert!(
        !calling(inner(), Memory::None).is_valid(),
        "calls a reader without declaring it"
    );
    assert!(!calling(calling(inner(), Memory::None), Memory::ReadOnly).is_valid());
}

#[test]
fn no_operation_may_write_memory() {
    let w = Action::Instr(Instr::Write {
        target: Target::Mem(Operand::Reg(Reg(1))),
        src: Operand::Reg(Reg(2)),
    });
    for m in [Memory::None, Memory::ReadOnly] {
        let o = op(
            vec![node(w.clone(), Control::Always(Some(Next::Halt)))],
            vec![],
            m,
        );
        assert!(!o.is_valid());
        let host = calling(o, Memory::ReadOnly);
        assert_eq!(host.graph.validate(), Err(GraphError::BadOperation(0)));
    }
}

#[test]
fn a_reader_without_a_caller_is_an_explicit_error() {
    let alu = Alu::new(Limits::bounded(64, 128));
    let o = hops(Memory::ReadOnly);
    let mut work = Work::new(1000);
    let r = exec::call_one(&o, &[int(0), int(1)], &alu, 1 << 20, None, &mut work);
    assert_eq!(r, Err(ExecError::NoMemory));
}

#[test]
fn bounds_and_results_agree_in_both_executors_nested_or_not() {
    let mut g = Gen(17);
    let (mut some, mut none) = (0, 0);
    let ops = [
        hops(Memory::ReadOnly),
        calling(hops(Memory::ReadOnly), Memory::ReadOnly),
    ];
    for _ in 0..20_000 {
        let n = g.range(0, 6) as usize;
        // addresses in range, just outside it, and negative
        let memory: Vec<i64> = (0..n).map(|_| g.range(-1, n as i64)).collect();
        let args = [g.range(-2, n as i64 + 1), g.range(0, 5)];
        let limit = g.range(1, 40) as u64;
        for o in &ops {
            let (mut a, mut b) = (Work::new(limit), Work::new(limit));
            let fast = eval::call_one(o, &args, &memory, &mut a);
            let e = exact(o, args, &memory, &mut b);
            assert_eq!(fast.map(int), e, "{memory:?} {args:?}");
            assert_eq!(a.used, b.used);
            if fast.is_some() {
                some += 1;
            } else {
                none += 1;
            }
        }
    }
    assert!(some > 2000 && none > 2000, "{some} {none}");
}

#[test]
fn a_changed_memory_gives_the_changed_result() {
    let o = hops(Memory::ReadOnly);
    let c = Call {
        operation: 0,
        dsts: vec![Reg(0)],
        args: vec![Reg(1), Reg(2)],
        window: None,
    };
    let (action, ops) = (Action::Call(c), [o]);
    let mut calls = Calls::new(1 << 10);
    for (memory, want) in [([1, 2, 0], 2), ([2, 0, 1], 1), ([1, 2, 0], 2)] {
        let mut regs = [0, 0, 2, 0, 1];
        let mut w = Work::new(1000);
        eval::perform(&action, &mut regs, &memory, &ops, &mut w, &mut calls).unwrap();
        assert_eq!(regs[0], want);
    }
    assert_eq!((calls.stats.calls, calls.stats.hits), (3, 0));
}

#[test]
fn readers_are_offered_only_to_tasks_that_may_read() {
    let task = |read| Task {
        frame: Frame {
            data: 3,
            constants: vec![0, 1],
        },
        vocabulary: Vocabulary {
            ops: vec![AluOp::Add],
            read,
        },
        output: 0,
        further: vec![],
    };
    let o = [hops(Memory::ReadOnly)];
    assert!(Space::with_operations(&task(true), &o).is_ok());
    assert_eq!(
        Space::with_operations(&task(false), &o).err(),
        Some(SpaceError::BadOperation(0))
    );
}
