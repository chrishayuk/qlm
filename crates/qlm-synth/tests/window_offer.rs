//! Restricting the windowed calls a space offers: the unrestricted space is the one it was, call
//! for call and in order; each restriction removes exactly the calls it names; and what a
//! restriction excludes is really not found.

mod common;
mod ops;

use common::{example, limits};
use ops::{call, count, window};
use qlm_alu::AluOp;
use qlm_program::graph::{Action, Call, Memory};
use qlm_synth::refine::{acquire, Acquisition, Plan};
use qlm_synth::search::{Order, Status};
use qlm_synth::space::{Offer, Space, SpaceError, WindowLen, WindowReg, Windows};
use qlm_synth::task::{Example, Frame, Task, Vocabulary};

const WINDOWS: Offer = Offer {
    several_results: false,
    windows: true,
};

/// `data` data registers and the constants 1 and 2; reads allowed.
fn task(data: usize) -> Task {
    Task {
        frame: Frame {
            data,
            constants: vec![1, 2],
        },
        vocabulary: Vocabulary {
            ops: vec![AluOp::Add],
            read: true,
        },
        output: 0,
        further: vec![],
    }
}

fn within(declared_only: bool, base: WindowReg, stride: WindowReg, len: WindowLen) -> Windows {
    Windows {
        declared_only,
        base,
        stride,
        len,
    }
}

/// The tightest restriction for a task whose inputs are `inputs`.
fn tightest(inputs: &[usize]) -> Windows {
    within(
        true,
        WindowReg::Constants,
        WindowReg::Constants,
        WindowLen::Inputs(inputs.to_vec()),
    )
}

fn calls(space: &Space) -> Vec<Call> {
    (space.actions.iter())
        .filter_map(|a| match a {
            Action::Call(c) => Some(c.clone()),
            Action::Instr(_) => None,
        })
        .collect()
}

/// The calls of ONE operation with one result and two arguments as they were enumerated when
/// windows were first offered (6a1f4f1), written out independently: the calls without a window
/// (if `plain`), then for every base, stride and length over all `n` registers, every
/// destination and argument pair.
fn as_first_offered(n: usize, data: usize, plain: bool) -> Vec<Call> {
    let mut out = Vec::new();
    let mut each = |w: Option<[usize; 3]>| {
        for dst in 0..data {
            for a in 0..n {
                for b in 0..n {
                    let Action::Call(c) =
                        call(0, &[dst], &[a, b], w.and_then(|w| window(w[0], w[1], w[2])))
                    else {
                        unreachable!()
                    };
                    out.push(c);
                }
            }
        }
    };
    if plain {
        each(None);
    }
    for base in 0..n {
        for stride in 0..n {
            for len in 0..n {
                each(Some([base, stride, len]));
            }
        }
    }
    out
}

#[test]
fn unrestricted_is_the_space_it_was_call_for_call_and_in_order() {
    let t = task(3);
    for (memory, plain) in [(Memory::ReadOnly, true), (Memory::Window, false)] {
        let operations = [count(memory)];
        let was = Space::build_with(&t, &[], &operations, WINDOWS).unwrap();
        let all = Space::build_within(&t, &[], &operations, WINDOWS, &Windows::ALL).unwrap();
        assert_eq!(all, was);
        // every unrestricted choice, written out, is Windows::ALL
        let written = within(false, WindowReg::Any, WindowReg::Any, WindowLen::Any);
        assert_eq!(written, Windows::ALL);
        assert_eq!(calls(&all), as_first_offered(5, 3, plain));
        // the instructions come first, untouched
        let instrs = Space::new(&t).unwrap().actions;
        assert_eq!(all.actions[..instrs.len()], instrs[..]);
        assert_eq!(all.actions.len(), instrs.len() + calls(&all).len());
    }
    // without windows offered, a restriction changes nothing
    let reader = [count(Memory::ReadOnly)];
    let plain = Space::with_operations(&t, &reader).unwrap();
    let none = Offer::default();
    for w in [Windows::ALL, tightest(&[1, 2])] {
        assert_eq!(
            Space::build_within(&t, &[], &reader, none, &w).unwrap(),
            plain
        );
    }
    assert_eq!(plain.calls(), (75, 0));
}

#[test]
fn each_restriction_removes_exactly_the_calls_it_names() {
    // 3 data registers and 2 constants: 5 registers; one result, two arguments: 3 * 5 * 5 = 75
    // calls for each window, and 5 * 5 * 5 = 125 windows unrestricted
    let t = task(3);
    let (any, constants) = (WindowReg::Any, WindowReg::Constants);
    let reader = [count(Memory::ReadOnly)];
    let unrestricted = Space::build_with(&t, &[], &reader, WINDOWS).unwrap();
    assert_eq!(unrestricted.calls(), (75, 75 * 125));
    let all = calls(&unrestricted);
    let constant = |r: usize| r >= 3;
    type Kept = fn(&[usize; 3]) -> bool;
    let cases: [(Windows, usize, Kept); 7] = [
        (
            within(false, constants, any, WindowLen::Any),
            2 * 5 * 5,
            |w| w[0] >= 3,
        ),
        (
            within(false, any, constants, WindowLen::Any),
            5 * 2 * 5,
            |w| w[1] >= 3,
        ),
        (within(false, any, any, WindowLen::Data), 5 * 5 * 3, |w| {
            w[2] < 3
        }),
        (
            within(false, any, any, WindowLen::Inputs(vec![1, 2])),
            5 * 5 * 2,
            |w| w[2] == 1 || w[2] == 2,
        ),
        (
            within(false, any, any, WindowLen::Inputs(vec![])),
            0,
            |_| false,
        ),
        (
            within(false, constants, constants, WindowLen::Data),
            2 * 2 * 3,
            |w| w[0] >= 3 && w[1] >= 3 && w[2] < 3,
        ),
        (
            within(false, constants, constants, WindowLen::Inputs(vec![2])),
            2 * 2,
            |w| w[0] >= 3 && w[1] >= 3 && w[2] == 2,
        ),
    ];
    assert!(constant(3) && !constant(2));
    for (w, windows, kept) in cases {
        let s = Space::build_within(&t, &[], &reader, WINDOWS, &w).unwrap();
        assert_eq!(s.calls(), (75, 75 * windows), "{w:?}");
        // exactly the unrestricted calls that the restriction keeps, in the unrestricted order
        let expected: Vec<Call> = (all.iter())
            .filter(|c| match &c.window {
                None => true,
                Some(r) => kept(&[r.base.0, r.stride.0, r.len.0]),
            })
            .cloned()
            .collect();
        assert_eq!(calls(&s), expected, "{w:?}");
        // an operation declared to read through a window: the same windows, no call without one
        let declared = [count(Memory::Window)];
        let d = Space::build_within(&t, &[], &declared, WINDOWS, &w);
        if windows == 0 {
            // left with no call at all, it is refused, not silently left out
            assert_eq!(d, Err(SpaceError::BadOperation(0)), "{w:?}");
        } else {
            assert_eq!(d.unwrap().calls(), (0, 75 * windows), "{w:?}");
        }
    }
    // declared only: a reader of all memory is called only without a window; one declared to
    // read through a window keeps every window
    let declared_only = within(true, any, any, WindowLen::Any);
    let s = Space::build_within(&t, &[], &reader, WINDOWS, &declared_only).unwrap();
    assert_eq!(s, Space::with_operations(&t, &reader).unwrap());
    let declared = [count(Memory::Window)];
    let s = Space::build_within(&t, &[], &declared, WINDOWS, &declared_only).unwrap();
    assert_eq!(s, Space::build_with(&t, &[], &declared, WINDOWS).unwrap());
    // both at once, each by its own rule
    let both = [count(Memory::ReadOnly), count(Memory::Window)];
    let s = Space::build_within(&t, &[], &both, WINDOWS, &tightest(&[1, 2])).unwrap();
    assert_eq!(s.calls(), (75, 75 * 2 * 2 * 2));
    assert!(calls(&s)
        .iter()
        .all(|c| c.window.is_some() == (c.operation == 1)));
}

#[test]
fn malformed_and_oversized_restrictions() {
    let t = task(3);
    let reader = [count(Memory::ReadOnly)];
    let len = |r: &[usize]| {
        let w = within(
            false,
            WindowReg::Any,
            WindowReg::Any,
            WindowLen::Inputs(r.to_vec()),
        );
        Space::build_within(&t, &[], &reader, WINDOWS, &w).map(|s| s.calls())
    };
    assert_eq!(len(&[0, 1, 2]), Ok((75, 75 * 75)));
    // a constant register, a register outside the frame, a repeat, out of order
    for bad in [&[3][..], &[1, 9], &[1, 1], &[2, 1]] {
        assert_eq!(len(bad), Err(SpaceError::BadWindows), "{bad:?}");
    }
    // refused even where no window is offered: a stated choice is well formed
    let w = within(
        false,
        WindowReg::Any,
        WindowReg::Any,
        WindowLen::Inputs(vec![7]),
    );
    assert_eq!(
        Space::build_within(&t, &[], &reader, Offer::default(), &w),
        Err(SpaceError::BadWindows)
    );
    // a frame without constants has no constant base: a declared window reader is refused
    let bare = Task {
        frame: Frame {
            data: 3,
            constants: vec![],
        },
        ..t.clone()
    };
    let w = within(false, WindowReg::Constants, WindowReg::Any, WindowLen::Any);
    let declared = [count(Memory::Window)];
    assert_eq!(
        Space::build_within(&bare, &[], &declared, WINDOWS, &w),
        Err(SpaceError::BadOperation(0))
    );
    assert_eq!(
        Space::build_within(&bare, &[], &reader, WINDOWS, &w).map(|s| s.calls()),
        Ok((27, 0))
    );
    // the limit on candidates counts what is offered: a frame too wide for every window is
    // within the limit once restricted
    let wide = Task {
        frame: Frame {
            data: 3,
            constants: (0..12).collect(),
        },
        ..t.clone()
    };
    assert_eq!(
        Space::build_with(&wide, &[], &reader, WINDOWS).err(),
        Some(SpaceError::TooLarge)
    );
    let w = within(
        false,
        WindowReg::Any,
        WindowReg::Any,
        WindowLen::Inputs(vec![2]),
    );
    let s = Space::build_within(&wide, &[], &reader, WINDOWS, &w).unwrap();
    assert_eq!(s.calls(), (3 * 15 * 15, 3 * 15 * 15 * 15 * 15));
}

fn plan() -> Plan {
    Plan {
        max_nodes: 1,
        max_expansions_per_query: 2_000_000,
        max_steps_per_query: 1 << 32,
        max_rounds: 10,
        limits: limits(),
        order: Order::HaltFirst,
        call_slots: 0,
    }
}

fn expansions(a: &Acquisition) -> u64 {
    a.queries.iter().map(|q| q.stats.expansions).sum()
}

/// Rows of (key, value) pairs, flattened; `v` in r1, the number of rows in r2; the answer is how
/// many VALUES equal `v`.
fn column_example(pairs: &[(i64, i64)], v: i64) -> Example {
    let memory: Vec<i64> = pairs.iter().flat_map(|(k, x)| [*k, *x]).collect();
    let answer = pairs.iter().filter(|p| p.1 == v).count() as i64;
    let rows = pairs.len();
    example(&[(1, v), (2, rows as i64)], &memory, answer, 4, rows as u64)
}

#[test]
fn a_window_of_constants_and_an_input_is_acquired_in_fewer_expansions() {
    // the constants 1 and 2 are the base and the stride of the value column; the rows are in r2
    let t = task(3);
    let pool = [
        column_example(&[(7, 7), (7, 3), (3, 7)], 7),
        column_example(&[(4, 4), (4, 4), (5, 4), (4, 1)], 4),
        column_example(&[(1, 2)], 1),
        column_example(&[(9, 9), (9, 8), (9, 9), (8, 9), (9, 0)], 9),
        column_example(&[], 3),
        column_example(&[(0, 1), (5, 1), (6, 1)], 1),
    ];
    let wanted = call(0, &[0], &[1, 2], window(3, 4, 2));
    for memory in [Memory::ReadOnly, Memory::Window] {
        let operations = [count(memory)];
        let run = |w: &Windows| {
            let space = Space::build_within(&t, &[], &operations, WINDOWS, w).unwrap();
            let a = acquire(&t, &space, &pool[..2], &pool, plan(), None).unwrap();
            (space.calls().1, a)
        };
        let (all_calls, all) = run(&Windows::ALL);
        // a reader of all memory gets a window only if windows are not for declared readers alone
        let tight = Windows {
            declared_only: memory == Memory::Window,
            ..tightest(&[1, 2])
        };
        let (tight_calls, tight) = run(&tight);
        for a in [&all, &tight] {
            let g = a.program.as_ref().expect("found");
            assert_eq!(g.nodes.len(), 1);
            assert_eq!(g.nodes[0].action, wanted);
        }
        assert_eq!((all_calls, tight_calls), (75 * 125, 75 * 8));
        assert!(
            expansions(&tight) < expansions(&all),
            "{} against {}",
            expansions(&tight),
            expansions(&all)
        );
    }
    // declared only: the reader of all memory has no window, so there is no one-node program
    let reader = [count(Memory::ReadOnly)];
    let space = Space::build_within(&t, &[], &reader, WINDOWS, &tightest(&[1, 2])).unwrap();
    let a = acquire(&t, &space, &pool[..2], &pool, plan(), None).unwrap();
    assert!(a.program.is_none());
    assert_eq!(a.queries.last().unwrap().status, Status::Exhausted);
}

/// `v` in r1, a length in r2 and a BASE in r3; the answer is how many of the `len` cells from
/// `base` equal `v`.
fn slice_example(memory: &[i64], v: i64, base: usize, len: usize) -> Example {
    let answer = memory[base..base + len].iter().filter(|x| **x == v).count() as i64;
    example(
        &[(1, v), (2, len as i64), (3, base as i64)],
        memory,
        answer,
        4,
        len as u64,
    )
}

#[test]
fn a_base_in_a_register_is_found_only_where_the_caller_allows_it() {
    let t = task(4);
    let pool = [
        slice_example(&[5, 5, 1, 5, 5, 2, 5], 5, 2, 3),
        slice_example(&[3, 0, 3, 3, 0, 3], 3, 3, 3),
        slice_example(&[8, 8, 8, 8], 8, 0, 4),
        slice_example(&[1, 2, 1, 2, 1, 2, 1], 1, 4, 2),
        slice_example(&[6, 6, 6], 6, 3, 0),
        slice_example(&[9, 4, 9, 9, 4, 9, 9, 9], 9, 5, 3),
    ];
    let operations = [count(Memory::Window)];
    let run = |w: &Windows| {
        let space = Space::build_within(&t, &[], &operations, WINDOWS, w).unwrap();
        acquire(&t, &space, &pool[..2], &pool, plan(), None).unwrap()
    };
    // unrestricted: one call through (r3, the constant 1, r2)
    let a = run(&Windows::ALL);
    let g = a.program.expect("found");
    assert_eq!(g.nodes.len(), 1);
    assert_eq!(g.nodes[0].action, call(0, &[0], &[1, 2], window(3, 4, 2)));
    // a restriction on the stride or the length alone still allows it
    let inputs = WindowLen::Inputs(vec![1, 2, 3]);
    let a = run(&within(true, WindowReg::Any, WindowReg::Constants, inputs));
    assert_eq!(a.program, Some(g));
    // constants only for the base: the space is searched to its end, and it is not there
    for w in [
        within(false, WindowReg::Constants, WindowReg::Any, WindowLen::Any),
        tightest(&[1, 2, 3]),
    ] {
        let a = run(&w);
        assert!(a.program.is_none(), "{w:?}");
        assert_eq!(a.queries.last().unwrap().status, Status::Exhausted);
    }
}
