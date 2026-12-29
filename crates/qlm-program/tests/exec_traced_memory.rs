//! Tracing an operation that reads memory (requirement 10): `exec::call_traced` with a caller memory
//! (`exec::caller_memory`: cells and an optional window) is the untraced `exec::call` on the same memory,
//! with every memory read recorded at its site; replay from `initial` (registers and memory) reproduces
//! the last store; the memory is never written; the refusals are named.

mod ops;

use ops::{alu, count, get, int};
use qlm_alu::{BigInt, Value};
use qlm_program::exec::{self, caller_memory, ExecError, Traced, Work};
use qlm_program::graph::{Memory, Operation};
use qlm_program::step::{replay, Instr, Site, StepError};
use qlm_program::store::{Address, Store, StoreError, Window};

/// A list of (key, value) pairs, flattened: keys at 0, 2, 4, ...; values at 1, 3, 5, ...
const PAIRS: [i64; 8] = [3, 7, 5, 9, 3, 7, 8, 7];
const BITS: u64 = 1 << 16;

fn cells(xs: &[i64]) -> Vec<Value> {
    xs.iter().map(|&x| int(x)).collect()
}

fn w(base: i64, stride: i64, len: i64) -> Window {
    Window {
        base: base.into(),
        stride: stride.into(),
        len: len.into(),
    }
}

fn traced(op: &Operation, args: &[i64], memory: Option<&Store>) -> Result<Traced, ExecError> {
    exec::call_traced(
        op,
        &cells(args),
        &alu(),
        BITS,
        u64::MAX,
        memory,
        &mut Work::new(10_000),
    )
}

fn untraced(op: &Operation, args: &[i64], memory: Option<&Store>) -> Result<Vec<Value>, ExecError> {
    exec::call(
        op,
        &cells(args),
        &alu(),
        BITS,
        memory,
        &mut Work::new(10_000),
    )
}

/// The memory reads of a trace: (address, value) in order.
fn memory_reads(t: &Traced) -> Vec<(i64, Value)> {
    (t.trace.iter().flat_map(|r| &r.reads))
        .filter_map(|(s, v)| match s {
            Site::Mem(Address::Index(i)) => Some((i64::try_from(i).unwrap(), v.clone())),
            _ => None,
        })
        .collect()
}

/// The traced call halts with the untraced call's results and work, and replays to its last store.
fn check_parity(op: &Operation, args: &[i64], memory: &Store) -> Traced {
    let (mut w1, mut w2) = (Work::new(10_000), Work::new(10_000));
    let plain = exec::call(op, &cells(args), &alu(), BITS, Some(memory), &mut w1).unwrap();
    let t = exec::call_traced(
        op,
        &cells(args),
        &alu(),
        BITS,
        u64::MAX,
        Some(memory),
        &mut w2,
    )
    .unwrap();
    assert_eq!(t.outcome.as_ref().unwrap(), &plain);
    assert_eq!(w1.used, w2.used, "the same work");
    assert_eq!(t.trace.last().unwrap().instr, Instr::Halt);
    // replay from the initial store (registers plus the memory it views) reproduces the last store
    let last = replay(t.initial.clone(), alu(), &t.trace).unwrap();
    assert_eq!(last, t.last);
    // the memory is read, never written: no record writes it, and the caller's cells are unchanged
    assert!(t.trace.iter().all(|r| r
        .writes
        .iter()
        .all(|wr| matches!(wr.to, qlm_program::store::Location::Reg(_)))));
    assert_eq!(t.last.memory().count(), memory.memory().count());
    t
}

#[test]
fn a_read_only_memory_operation_traced() {
    let memory = caller_memory(&cells(&PAIRS), None, BITS).unwrap();
    let t = check_parity(&count(Memory::ReadOnly), &[7, 8], &memory);
    assert_eq!(t.outcome.as_ref().unwrap(), &vec![int(3)]);
    // every cell 0..7 read once, in order, at the caller's addresses
    let expected: Vec<_> = (0..8).map(|i| (i, int(PAIRS[i as usize]))).collect();
    assert_eq!(memory_reads(&t), expected);
    // a READ records its address register and then the memory cell
    let read = t
        .trace
        .iter()
        .find(|r| matches!(r.instr, Instr::Read { .. }))
        .unwrap();
    assert!(matches!(read.reads[0].0, Site::Reg(_)));
    assert!(matches!(read.reads[1].0, Site::Mem(_)));
    // a ReadOnly operation also reads a windowed view: what its caller sees
    let view = caller_memory(&cells(&PAIRS), Some(w(1, 2, 4)), BITS).unwrap();
    let t = check_parity(&count(Memory::ReadOnly), &[7, 4], &view);
    assert_eq!(t.outcome.as_ref().unwrap(), &vec![int(3)]);
}

#[test]
fn a_window_operation_traced() {
    // the value column of the pair list: cells 1, 3, 5, 7 at window addresses 0..3
    let view = caller_memory(&cells(&PAIRS), Some(w(1, 2, 4)), BITS).unwrap();
    let t = check_parity(&count(Memory::Window), &[7, 4], &view);
    assert_eq!(t.outcome.as_ref().unwrap(), &vec![int(3)]);
    let expected = vec![(0, int(7)), (1, int(9)), (2, int(7)), (3, int(7))];
    assert_eq!(
        memory_reads(&t),
        expected,
        "reads at the window's addresses"
    );
    // backwards along the keys
    let view = caller_memory(&cells(&PAIRS), Some(w(6, -2, 4)), BITS).unwrap();
    let t = check_parity(&get(Memory::Window), &[1], &view);
    assert_eq!(t.outcome.as_ref().unwrap(), &vec![int(3)]);
}

#[test]
fn a_read_outside_the_window_is_a_recorded_failure() {
    let view = caller_memory(&cells(&PAIRS), Some(w(1, 2, 2)), BITS).unwrap();
    let t = traced(&get(Memory::Window), &[2], Some(&view)).unwrap();
    let outside = StoreError::OutsideWindow {
        address: Address::Index(BigInt::from(2)),
    };
    assert_eq!(
        t.outcome,
        Err(ExecError::Step(StepError::Store(outside.clone())))
    );
    assert_eq!(untraced(&get(Memory::Window), &[2], Some(&view)), t.outcome);
    assert_eq!(
        t.trace.last().unwrap().error,
        Some(StepError::Store(outside))
    );
    assert_eq!(replay(t.initial.clone(), alu(), &t.trace).unwrap(), t.last);
}

#[test]
fn refusals() {
    let memory = caller_memory(&cells(&PAIRS), None, BITS).unwrap();
    // an operation that reads memory, called without: unchanged
    for m in [Memory::ReadOnly, Memory::Window] {
        assert!(matches!(
            traced(&count(m), &[7, 4], None),
            Err(ExecError::NoMemory)
        ));
    }
    // a window reader on memory that is not a windowed view
    assert!(matches!(
        traced(&count(Memory::Window), &[7, 4], Some(&memory)),
        Err(ExecError::NoWindow)
    ));
    // a window reaching outside the memory, at either end; a negative length
    for bad in [w(1, 2, 5), w(-1, 1, 2), w(8, 1, 1), w(7, -2, 5)] {
        assert_eq!(
            caller_memory(&cells(&PAIRS), Some(bad), BITS).unwrap_err(),
            ExecError::WindowOutsideMemory
        );
    }
    assert!(matches!(
        caller_memory(&cells(&PAIRS), Some(w(0, 1, -1)), BITS),
        Err(ExecError::Memory(StoreError::WindowLength { .. }))
    ));
    // an empty window is a memory with no cell
    assert!(caller_memory(&cells(&PAIRS), Some(w(100, 1, 0)), BITS).is_ok());
    // the size bound: the cells and their addresses must fit in the bits given
    assert!(matches!(
        caller_memory(&cells(&PAIRS), None, 16),
        Err(ExecError::Memory(StoreError::SizeExceeded { .. }))
    ));
    let size = memory.size();
    assert!(caller_memory(&cells(&PAIRS), None, size).is_ok());
    assert!(caller_memory(&cells(&PAIRS), None, size - 1).is_err());
}
