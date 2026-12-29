//! The search's fast evaluator and the exact engine agree on calls with several results and on
//! calls through windows, nested ones included; and the memory of calls never answers a windowed
//! call or one with several results.

mod common;
mod ops;

use common::Gen;
use ops::{apply, call, count, int, quot_mod, then, through};
use qlm_alu::{Alu, AluOp, Limits, Value};
use qlm_program::exec::{self, Work};
use qlm_program::graph::{Action, Memory, Next, Operation, ProgramGraph};
use qlm_program::step::{Budget, Machine};
use qlm_program::store::{Address, Capacity, Location, Reg, Store, Write};
use qlm_synth::cache::Calls;
use qlm_synth::eval;

/// The operations of the trials: walks declared both ways, a walk through a window of its
/// caller's window, a walk passed its caller's window, and a program with two results.
fn operations() -> Vec<Operation> {
    vec![
        count(Memory::Window),
        count(Memory::ReadOnly),
        through(count(Memory::Window), true, Memory::Window),
        through(count(Memory::ReadOnly), false, Memory::ReadOnly),
        through(
            through(count(Memory::Window), true, Memory::Window),
            true,
            Memory::ReadOnly,
        ),
        quot_mod(),
    ]
}

/// Runs `action` exactly on `regs` (the last two read-only) and `memory`: the registers after
/// it, and the work, if it could be performed.
fn exact(action: &Action, regs: &[i64], memory: &[i64]) -> Option<(Vec<i64>, u64)> {
    let cap = Capacity {
        cells: memory.len(),
        bits: 1 << 20,
    };
    let mut store = Store::new(regs.iter().map(|v| int(*v)).collect(), cap).unwrap();
    for r in regs.len() - 2..regs.len() {
        store.protect(Reg(r)).unwrap();
    }
    let cells: Vec<Write> = (memory.iter().enumerate())
        .map(|(i, v)| Write {
            to: Location::Mem(Address::Index(i.into())),
            value: int(*v),
        })
        .collect();
    store.commit(&cells).unwrap();
    let budget = Budget {
        steps: 10,
        trace_bits: 1 << 30,
    };
    let mut m = Machine::new(store, Alu::new(Limits::bounded(4096, 8192)), budget);
    let g = ProgramGraph {
        nodes: vec![then(action.clone(), Next::Halt)],
        operations: operations(),
    };
    let mut work = Work::new(1 << 20);
    exec::run(&mut m, &g, &mut work).ok()?;
    let regs = (m.store().register_values().iter())
        .map(|v| match v {
            Value::Int(i) => i64::try_from(i).unwrap(),
            other => panic!("{other}"),
        })
        .collect();
    Some((regs, work.used))
}

fn fast(action: &Action, regs: &[i64], memory: &[i64], slots: usize) -> Option<(Vec<i64>, u64)> {
    let mut regs = regs.to_vec();
    let mut work = Work::new(1 << 20);
    let mut calls = Calls::new(slots);
    eval::perform(
        action,
        &mut regs,
        memory,
        &operations(),
        &mut work,
        &mut calls,
    )?;
    assert_eq!(calls.stats.hits, 0);
    Some((regs, work.used))
}

#[test]
fn fast_and_exact_agree_on_windows_and_several_results() {
    let mut g = Gen(20261206);
    let (mut defined, mut undefined, mut windowed, mut several) = (0, 0, 0, 0);
    for _ in 0..40_000 {
        let memory: Vec<i64> = (0..g.range(0, 14)).map(|_| g.range(0, 2)).collect();
        // r0, r1: destinations; r2..r7: arguments and window values; r8, r9: constants
        let mut regs: Vec<i64> = (0..8).map(|_| g.range(-2, 7)).collect();
        regs.extend([0, 1]);
        let operation = g.range(0, 5) as usize;
        let mut r = |lo, hi| g.range(lo, hi) as usize;
        let action = if operation == 5 {
            let dsts = [[0, 1], [1, 0], [0, 3], [1, 1], [0, 20]][r(0, 4)];
            call(operation, &dsts, &[r(2, 9), r(2, 9)], None)
        } else {
            let w = match r(0, 3) {
                0 => None,
                _ => ops::window(r(2, 9), r(2, 9), r(2, 9)),
            };
            call(operation, &[r(0, 1)], &[r(2, 9), r(2, 9)], w)
        };
        let (e, f) = (
            exact(&action, &regs, &memory),
            fast(&action, &regs, &memory, 64),
        );
        assert_eq!(f, e, "{action:?} on {regs:?} and {memory:?}");
        match (&e, &action) {
            (None, _) => undefined += 1,
            (Some(_), Action::Call(c)) => {
                defined += 1;
                windowed += usize::from(c.window.is_some());
                several += usize::from(c.dsts.len() > 1);
            }
            _ => unreachable!(),
        }
    }
    // the trials cover what they are for
    assert!(defined > 5000 && undefined > 5000, "{defined} {undefined}");
    assert!(windowed > 2000 && several > 1000, "{windowed} {several}");
}

#[test]
fn a_failed_call_writes_nothing_in_the_fast_evaluator_either() {
    // the second destination does not exist
    let action = call(5, &[0, 20], &[2, 3], None);
    let mut regs = vec![70, 80, 17, 5];
    let mut work = Work::new(100);
    let r = eval::perform(
        &action,
        &mut regs,
        &[],
        &operations(),
        &mut work,
        &mut Calls::new(0),
    );
    assert_eq!((r, regs), (None, vec![70, 80, 17, 5]));
    // work for both writes is needed before the call runs
    let action = call(5, &[0, 1], &[2, 3], None);
    let mut regs = vec![70, 80, 17, 5];
    let mut work = Work::new(1);
    let r = eval::perform(
        &action,
        &mut regs,
        &[],
        &operations(),
        &mut work,
        &mut Calls::new(0),
    );
    assert_eq!((r, regs, work.used), (None, vec![70, 80, 17, 5], 1));
    // the direct paths: every result, or one where there is one
    let mut work = Work::new(100);
    assert_eq!(
        eval::call(&quot_mod(), &[17, 5], &[], &mut work),
        Some(vec![3, 2])
    );
    assert_eq!(eval::call_one(&quot_mod(), &[17, 5], &[], &mut work), None);
    assert_eq!(
        eval::call_one(&count(Memory::ReadOnly), &[1, 3], &[1, 0, 1], &mut work),
        Some(2)
    );
    // an operation that reads only relative to a window has none when called directly
    assert_eq!(
        eval::call(&count(Memory::Window), &[1, 3], &[1, 0, 1], &mut work),
        None
    );
}

#[test]
fn the_memory_of_calls_never_answers_a_windowed_call() {
    let ops = operations();
    let pairs = [3, 7, 5, 9, 3, 7, 8, 7];
    let other = [3, 0, 5, 0, 3, 7, 8, 0];
    let mut calls = Calls::new(1 << 10);
    let mut work = Work::new(1 << 20);
    // r0 := count(r1, r2) through (r3, r4, r2): the same operation and the SAME ARGUMENTS each
    // time; only the window, or the memory, differs
    for operation in [0, 1] {
        let action = call(operation, &[0], &[1, 2], ops::window(3, 4, 2));
        let mut run = |base: i64, stride: i64, memory: &[i64]| {
            let mut regs = vec![-1, 7, 4, base, stride];
            eval::perform(&action, &mut regs, memory, &ops, &mut work, &mut calls).unwrap();
            regs[0]
        };
        for _ in 0..3 {
            assert_eq!(run(1, 2, &pairs), 3);
            assert_eq!(run(0, 2, &pairs), 0);
            assert_eq!(run(1, 2, &other), 1);
            assert_eq!(run(0, 1, &pairs), 1);
            assert_eq!(run(4, 1, &pairs), 2);
        }
    }
    assert_eq!(
        (calls.stats.calls, calls.stats.hits, calls.stats.saved),
        (30, 0, 0)
    );
    // a call with several results is not remembered either, and is right every time
    let action = call(5, &[0, 1], &[2, 3], None);
    for (a, b) in [(17, 5), (17, 5), (9, 2), (17, 5)] {
        let mut regs = vec![0, 0, a, b];
        eval::perform(&action, &mut regs, &[], &ops, &mut work, &mut calls).unwrap();
        assert_eq!(regs[..2], [a / b, a % b]);
    }
    assert_eq!((calls.stats.calls, calls.stats.hits), (34, 0));
    // whereas a call with one result and no memory still is (the memory is working)
    let double = Operation {
        graph: ProgramGraph::new(vec![then(apply(AluOp::Add, 1, 0, 0), Next::Halt)]),
        data: 2,
        constants: vec![],
        inputs: vec![Reg(0)],
        outputs: vec![Reg(1)],
        steps: ops::STEPS,
        memory: Memory::None,
    };
    let action = call(0, &[0], &[1], None);
    for _ in 0..3 {
        let mut regs = vec![0, 21];
        let one = std::slice::from_ref(&double);
        eval::perform(&action, &mut regs, &[], one, &mut work, &mut calls).unwrap();
        assert_eq!(regs[0], 42);
    }
    assert_eq!((calls.stats.calls, calls.stats.hits), (37, 2));
}
