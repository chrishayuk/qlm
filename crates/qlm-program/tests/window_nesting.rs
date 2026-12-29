//! Windows nest: a callee running in a window may call with a window of its own (an affine map of
//! an affine map, every level checking its bound), and what it calls without one sees exactly
//! what it sees, never the owner's whole memory.

mod ops;

use ops::{call, count, int, machine, regs, then, window, STEPS};
use qlm_alu::Value;
use qlm_program::exec::{self, ExecError, Work};
use qlm_program::graph::{Memory, Next, Operation, ProgramGraph};
use qlm_program::step::StepError;
use qlm_program::store::{Address, Reg, StoreError};

/// `(v, m) -> inner(v, m)`, the inner call through `inner_window` of the frame `v, m, result, 0, 2`.
fn through(inner: Operation, inner_window: bool, memory: Memory) -> Operation {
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

/// Runs `r0 := op(v, m)` through the caller's window `w` (none: no window) on cells `i mod 3`.
fn run(op: Operation, v: i64, m: i64, w: Option<[i64; 3]>) -> Result<Value, ExecError> {
    let g = ProgramGraph {
        nodes: vec![then(
            call(0, &[0], &[1, 2], w.and(window(3, 4, 5))),
            Next::Halt,
        )],
        operations: vec![op],
    };
    let memory: Vec<i64> = (0..24).map(|i| i % 3).collect();
    let w = w.unwrap_or([0; 3]);
    let mut mach = machine(&[-1, v, m, w[0], w[1], w[2]], &[], &memory, 100);
    exec::run(&mut mach, &g, &mut Work::new(10_000))?;
    Ok(regs(&mach)[0].clone())
}

/// The error of a read at `address` two calls down.
fn outside(address: i64) -> ExecError {
    let call = |error| ExecError::Call {
        node: 0,
        error: Box::new(error),
    };
    call(call(ExecError::Step(StepError::Store(
        StoreError::OutsideWindow {
            address: Address::Index(address.into()),
        },
    ))))
}

#[test]
fn a_window_of_a_window_composes() {
    // every other cell (base 0, stride 2) of what the callee itself sees
    let every_other = || through(count(Memory::Window), true, Memory::Window);
    assert!(every_other().is_valid());
    // the caller's window: cells 1..=10. The callee's: its indices 0, 2, 4, 6, 8, so the
    // owner's cells 1, 3, 5, 7, 9, which hold 1, 0, 2, 1, 0
    let w = Some([1, 1, 10]);
    assert_eq!(run(every_other(), 1, 5, w), Ok(int(2)));
    assert_eq!(run(every_other(), 0, 5, w), Ok(int(2)));
    assert_eq!(run(every_other(), 2, 5, w), Ok(int(1)));
    // the caller's window: cells 3, 7, 11, 15, 19, 23; the callee's: 3, 11, 19, holding 0, 2, 1
    let w = Some([3, 4, 6]);
    for v in 0..3 {
        assert_eq!(run(every_other(), v, 3, w), Ok(int(1)));
    }
    // backwards: cells 23, 20, ..., 2; the callee's: 23, 17, 11, 5, each holding 2
    assert_eq!(run(every_other(), 2, 4, Some([23, -3, 8])), Ok(int(4)));
}

#[test]
fn every_level_checks_its_own_bound() {
    let every_other = || through(count(Memory::Window), true, Memory::Window);
    // six cells of the inner window need index 10 of the outer one, which has 10 cells: the
    // innermost read at 5 is inside ITS window (length 6) and its image is outside the outer.
    // The owner has a cell at 11, where an unchecked map would lead: it is not read.
    assert_eq!(run(every_other(), 1, 6, Some([1, 1, 10])), Err(outside(5)));
    assert_eq!(run(every_other(), 1, 6, Some([1, 1, 11])), Ok(int(2)));
    // and the inner bound holds where the outer one would allow more: here the inner window is
    // (0, 2, 2), two cells whatever the length of the walk
    let longer = Operation {
        graph: ProgramGraph {
            nodes: vec![then(call(0, &[2], &[0, 1], window(3, 4, 4)), Next::Halt)],
            operations: vec![count(Memory::Window)],
        },
        ..through(count(Memory::Window), true, Memory::Window)
    };
    assert_eq!(run(longer.clone(), 1, 2, Some([1, 1, 10])), Ok(int(1)));
    assert_eq!(run(longer, 1, 3, Some([1, 1, 10])), Err(outside(2)));
}

#[test]
fn a_callee_without_its_own_window_sees_what_its_caller_sees() {
    // relay: calls the walk with NO window. In a window, the walk sees that window.
    for (relay, inner) in [
        (Memory::ReadOnly, Memory::ReadOnly),
        (Memory::Window, Memory::ReadOnly),
    ] {
        let op = || through(count(inner), false, relay);
        assert!(op().is_valid());
        // cells 1, 3, 5, 7 hold 1, 0, 2, 1
        let w = Some([1, 2, 4]);
        assert_eq!(run(op(), 1, 4, w), Ok(int(2)));
        // one cell further is outside the window, though the owner has cells 4 and 9
        assert_eq!(run(op(), 1, 5, w), Err(outside(4)));
    }
    // with no window anywhere, the whole memory at the owner's addresses, as it always was
    let op = through(count(Memory::ReadOnly), false, Memory::ReadOnly);
    assert_eq!(run(op, 1, 5, None), Ok(int(2)));
    // an operation that reads only relative to a window cannot be called without one, by anyone
    assert!(!through(count(Memory::Window), false, Memory::Window).is_valid());
    assert!(!through(count(Memory::Window), false, Memory::ReadOnly).is_valid());
    // and nothing that reads may hide under a declaration of no memory
    assert!(!through(count(Memory::ReadOnly), false, Memory::None).is_valid());
    assert!(!through(count(Memory::Window), true, Memory::None).is_valid());
}
