//! A call may give its callee a window onto the caller's memory: read-only, bounded, relative.
//! The same acquired walk over cells `0..n-1` then serves any column of a flattened structure.

mod ops;

use ops::{apply, call, count, find, get, int, machine, read, regs, then, window, STEPS};
use qlm_alu::{AluOp, NodeId, Value};
use qlm_program::exec::{self, ExecError, Work};
use qlm_program::graph::{GraphError, Memory, Next, Operation, ProgramGraph};
use qlm_program::step::{Machine, StepError};
use qlm_program::store::{Address, Capacity, Location, Reg, Store, StoreError, Window, Write};

/// A list of (key, value) pairs, flattened: keys at 0, 2, 4, ...; values at 1, 3, 5, ...
const PAIRS: [i64; 8] = [3, 7, 5, 9, 3, 7, 8, 7];
/// Nodes of a term, three cells each: tag, x, y.
const NODES: [i64; 12] = [1, 40, 41, 2, 50, 51, 1, 60, 61, 1, 70, 71];

/// `r0 := L0(r1, r2)` through the window `(r3, r4, r5)`, then halt. r6 and r7 hold 0 and 1.
fn host(op: Operation, windowed: bool) -> ProgramGraph {
    let w = if windowed { window(3, 4, 5) } else { None };
    ProgramGraph {
        nodes: vec![then(call(0, &[0], &[1, 2], w), Next::Halt)],
        operations: vec![op],
    }
}

/// Runs `host` with `v`, `n` and the window `(base, stride, len)` on `memory`.
fn run(
    g: &ProgramGraph,
    v: i64,
    n: i64,
    w: [i64; 3],
    memory: &[i64],
) -> (Machine, Result<(), ExecError>) {
    let mut m = machine(&[-1, v, n, w[0], w[1], w[2], 0, 1], &[6, 7], memory, 100);
    let r = exec::run(&mut m, g, &mut Work::new(10_000));
    (m, r)
}

fn result(g: &ProgramGraph, v: i64, n: i64, w: [i64; 3], memory: &[i64]) -> Value {
    let (m, r) = run(g, v, n, w, memory);
    assert_eq!(r, Ok(()));
    regs(&m)[0].clone()
}

#[test]
fn one_walk_serves_any_column_of_a_flattened_structure() {
    for memory in [Memory::Window, Memory::ReadOnly] {
        let g = host(count(memory), true);
        // the value column of the pair list: base 1, stride 2, one cell per row
        assert_eq!(result(&g, 7, 4, [1, 2, 4], &PAIRS), int(3));
        // the same operation, the same memory, the key column: another answer
        assert_eq!(result(&g, 7, 4, [0, 2, 4], &PAIRS), int(0));
        assert_eq!(result(&g, 3, 4, [0, 2, 4], &PAIRS), int(2));
        // one field of every node of a term laid out three cells a node
        assert_eq!(result(&g, 1, 4, [0, 3, 4], &NODES), int(3));
        assert_eq!(result(&g, 61, 4, [2, 3, 4], &NODES), int(1));
        // the first rows only, and the rows backwards from the last
        assert_eq!(result(&g, 7, 2, [1, 2, 2], &PAIRS), int(1));
        assert_eq!(result(&g, 7, 3, [7, -2, 3], &PAIRS), int(2));
    }
    // without a window, an operation that reads memory sees all of it at the caller's addresses,
    // as it always did: it can only walk cells 0..n-1
    let g = host(count(Memory::ReadOnly), false);
    assert_eq!(result(&g, 7, 4, [1, 2, 4], &PAIRS), int(1));
    assert_eq!(result(&g, 3, 8, [0, 0, 0], &PAIRS), int(2));
}

#[test]
fn find_the_row_then_read_its_other_field() {
    // r0 := find(r1, r2) in the key column (r3, r4, r2); r5 := r3 + 1, the neighbouring column;
    // r6 := get(r0) there. Then the same cell by the caller's own arithmetic: r7 := r5 + r4 * r0;
    // r8 := M[r7]. Registers 9 and 10 hold 0 and 1.
    let g = ProgramGraph {
        nodes: vec![
            then(call(0, &[0], &[1, 2], window(3, 4, 2)), Next::Node(1)),
            then(apply(AluOp::Add, 5, 3, 10), Next::Node(2)),
            then(call(1, &[6], &[0], window(5, 4, 2)), Next::Node(3)),
            then(apply(AluOp::Mul, 7, 4, 0), Next::Node(4)),
            then(apply(AluOp::Add, 7, 7, 5), Next::Node(5)),
            then(read(8, 7), Next::Halt),
        ],
        operations: vec![find(Memory::Window), get(Memory::Window)],
    };
    assert_eq!(g.validate(), Ok(()));
    assert_eq!(g.validate_frame(9, 2), Ok(()));
    for (key, row, value) in [(3, 0, 7), (5, 1, 9), (8, 3, 7)] {
        let mut m = machine(&[0, key, 4, 0, 2, 0, 0, 0, 0, 0, 1], &[9, 10], &PAIRS, 100);
        exec::run(&mut m, &g, &mut Work::new(10_000)).unwrap();
        let r = regs(&m);
        assert_eq!((&r[0], &r[6], &r[8]), (&int(row), &int(value), &int(value)));
    }
    // a key that is not there: the position is the length, and the second call reads outside
    let mut m = machine(&[0, 4, 4, 0, 2, 0, 0, 0, 0, 0, 1], &[9, 10], &PAIRS, 100);
    let r = exec::run(&mut m, &g, &mut Work::new(10_000));
    assert_eq!(regs(&m)[0], int(4));
    assert_eq!(r, outside(2, 4));
}

/// The error of a call at `node` whose callee read `address` outside its window.
fn outside(node: usize, address: i64) -> Result<(), ExecError> {
    Err(ExecError::Call {
        node,
        error: Box::new(ExecError::Step(StepError::Store(
            StoreError::OutsideWindow {
                address: Address::Index(address.into()),
            },
        ))),
    })
}

/// `r0 := get(r1)` through the window `(r3, r4, r5)`.
fn getter(memory: Memory) -> ProgramGraph {
    ProgramGraph {
        nodes: vec![then(call(0, &[0], &[1], window(3, 4, 5)), Next::Halt)],
        operations: vec![get(memory)],
    }
}

#[test]
fn a_read_outside_the_window_is_an_error_never_a_guess() {
    for memory in [Memory::Window, Memory::ReadOnly] {
        let g = getter(memory);
        // window: cells 1, 3, 5
        assert_eq!(result(&g, 1, 0, [1, 2, 3], &PAIRS), int(9));
        for i in [-1, 3, 4, 100] {
            // the owner has cells at 3 and 4, and at the image 1 + 2 * 3: none is read
            let (m, r) = run(&g, i, 0, [1, 2, 3], &PAIRS);
            assert_eq!(r, outside(0, i), "{i}");
            assert_eq!(regs(&m)[0], int(-1));
            assert!(m.trace().is_empty());
        }
        // an empty window has no cell
        assert_eq!(run(&g, 0, 0, [1, 2, 0], &PAIRS).1, outside(0, 0));
        // inside the window, where the owner has nothing: unset, as anywhere
        let (_, r) = run(&g, 2, 0, [6, 1, 5], &PAIRS);
        let unset = StoreError::Unset {
            address: Address::Index(2.into()),
        };
        assert_eq!(
            r,
            Err(ExecError::Call {
                node: 0,
                error: Box::new(ExecError::Step(StepError::Store(unset)))
            })
        );
    }
    // a graph-node address is no window address, though the caller's memory has that cell
    let node = Value::Ref(NodeId(5));
    let mut s = Store::new(
        vec![int(0)],
        Capacity {
            cells: 9,
            bits: 4096,
        },
    )
    .unwrap();
    let cell = |a: Address, v: i64| Write {
        to: Location::Mem(a),
        value: int(v),
    };
    let mut cells: Vec<Write> = (0..8).map(|i| cell(Address::Index(i.into()), i)).collect();
    cells.push(cell(Address::Node(NodeId(5)), 123));
    s.commit(&cells).unwrap();
    let call = |op: &Operation, caller: &Store| {
        let args = std::slice::from_ref(&node);
        exec::call_one(
            op,
            args,
            &ops::alu(),
            1 << 16,
            Some(caller),
            &mut Work::new(100),
        )
    };
    assert_eq!(call(&get(Memory::ReadOnly), &s), Ok(int(123)));
    let w = Window {
        base: 0.into(),
        stride: 1.into(),
        len: 8.into(),
    };
    let windowed = Store::viewing_window(&s, w, vec![], 1 << 16).unwrap();
    for memory in [Memory::ReadOnly, Memory::Window] {
        assert_eq!(
            call(&get(memory), &windowed),
            Err(ExecError::Step(StepError::Store(
                StoreError::OutsideWindow {
                    address: Address::Node(NodeId(5))
                }
            )))
        );
    }
}

#[test]
fn window_registers_hold_integers_and_a_length_that_is_not_negative() {
    let g = getter(Memory::Window);
    let attempt = |r3: Value, r4: Value, r5: Value| {
        let regs = [int(-1), int(0), int(0), r3, r4, r5];
        let budget = qlm_program::step::Budget {
            steps: 100,
            trace_bits: 1 << 20,
        };
        let mut m = Machine::new(ops::store(&regs, &[], &PAIRS), ops::alu(), budget);
        let mut work = Work::new(100);
        let r = exec::run(&mut m, &g, &mut work);
        // refused before the callee runs: the caller's step is all the work, nothing is written
        assert_eq!((work.used, m.trace().len()), (1, 0));
        assert_eq!(m.store().reg(Reg(0)).unwrap(), &int(-1));
        r
    };
    let not_integer = Err(ExecError::WindowNotInteger { node: 0 });
    assert_eq!(attempt(Value::Bool(true), int(1), int(3)), not_integer);
    assert_eq!(attempt(int(0), Value::Ref(NodeId(1)), int(3)), not_integer);
    let half = ops::alu().apply(AluOp::Div, &[int(1), int(2)]).unwrap();
    assert_eq!(attempt(int(0), int(1), half), not_integer);
    assert_eq!(
        attempt(int(0), int(1), int(-1)),
        Err(ExecError::WindowLength { node: 0 })
    );
    // a window register the frame does not have
    let mut m = machine(&[0, 0, 0, 0, 1], &[], &PAIRS, 100);
    assert!(matches!(
        exec::run(&mut m, &g, &mut Work::new(100)),
        Err(ExecError::Read(StoreError::NoRegister { .. }))
    ));
    assert_eq!(g.validate_frame(5, 0), Err(GraphError::BadRegister(0)));
    // the window's registers may be constants of the frame: the caller computes or is given them
    assert_eq!(g.validate_frame(3, 3), Ok(()));
}

#[test]
fn a_window_must_match_the_declaration() {
    // an operation that declares no memory may not be given a window
    let none = Operation {
        graph: ProgramGraph::new(vec![then(apply(AluOp::Add, 1, 0, 0), Next::Halt)]),
        memory: Memory::None,
        ..get(Memory::None)
    };
    assert!(none.is_valid());
    let mut g = getter(Memory::Window);
    g.operations[0] = none;
    assert_eq!(g.validate(), Err(GraphError::BadWindow(0)));
    let mut m = machine(&[0; 6], &[], &PAIRS, 100);
    assert_eq!(
        exec::run(&mut m, &g, &mut Work::new(100)),
        Err(ExecError::Graph(GraphError::BadWindow(0)))
    );
    // an operation that reads only relative to a window must be given one
    assert_eq!(
        host(count(Memory::Window), false).validate(),
        Err(GraphError::BadWindow(0))
    );
    assert_eq!(host(count(Memory::Window), true).validate(), Ok(()));
    // one that reads what it is given may be called either way
    assert_eq!(host(count(Memory::ReadOnly), false).validate(), Ok(()));
    assert_eq!(host(count(Memory::ReadOnly), true).validate(), Ok(()));
    // an operation that reads must say so, whichever way it reads
    assert!(!get(Memory::None).is_valid());
    // a program that makes a windowed call reads memory: as an operation it must declare it
    let wrap = |memory| Operation {
        graph: getter(Memory::Window),
        data: 6,
        constants: vec![],
        inputs: vec![Reg(1)],
        outputs: vec![Reg(0)],
        steps: STEPS,
        memory,
    };
    assert!(!wrap(Memory::None).is_valid());
    assert!(wrap(Memory::ReadOnly).is_valid());
    assert!(wrap(Memory::Window).is_valid());
}

#[test]
fn a_directly_called_window_reader_needs_a_windowed_view() {
    let owner = ops::store(&[int(0)], &[], &PAIRS);
    let call = |op: &Operation, caller: Option<&Store>| {
        let args = [int(7), int(4)];
        exec::call_one(
            op,
            &args,
            &ops::alu(),
            1 << 16,
            caller,
            &mut Work::new(1000),
        )
    };
    assert_eq!(call(&count(Memory::Window), None), Err(ExecError::NoMemory));
    assert_eq!(
        call(&count(Memory::Window), Some(&owner)),
        Err(ExecError::NoWindow)
    );
    let w = Window {
        base: 1.into(),
        stride: 2.into(),
        len: 4.into(),
    };
    let view = Store::viewing_window(&owner, w, vec![], 1 << 16).unwrap();
    assert_eq!(call(&count(Memory::Window), Some(&view)), Ok(int(3)));
    // one that reads what it is given takes either
    assert_eq!(call(&count(Memory::ReadOnly), Some(&view)), Ok(int(3)));
    assert_eq!(call(&count(Memory::ReadOnly), Some(&owner)), Ok(int(1)));
}

#[test]
fn the_step_allowance_is_the_arguments_alone() {
    // the walk takes 2 + 3n steps at most; allow exactly per_unit * (|v| + |n|)
    let mut op = count(Memory::Window);
    op.steps = qlm_program::graph::StepBound {
        base: 0,
        per_unit: 4,
        max: 1000,
    };
    let g = host(op.clone(), true);
    assert_eq!(exec::allowance(&op, &[int(1), int(3)]), 16);
    // a window of one cell repeated, whatever the size of the numbers that describe it
    for w in [[4, 0, 3], [4, 0, 1_000_000_000], [4, 0, i64::MAX]] {
        assert_eq!(result(&g, 3, 3, w, &PAIRS), int(3));
    }
    // and too few steps for the arguments is too few whatever the window
    op.steps.per_unit = 1;
    let (_, r) = run(&host(op, true), 3, 3, [4, 0, 3], &PAIRS);
    let spent = ExecError::Step(StepError::BudgetExhausted { steps: 6 });
    assert_eq!(
        r,
        Err(ExecError::Call {
            node: 0,
            error: Box::new(spent)
        })
    );
}
