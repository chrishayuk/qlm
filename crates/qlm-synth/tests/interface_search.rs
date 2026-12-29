//! Tasks with several outputs, and the two forms of call the graph search uses only when asked:
//! calls of operations with several results, and calls with a window onto memory.

mod common;
mod ops;

use common::{example, limits};
use ops::{call, count, quot_mod, window};
use qlm_alu::AluOp;
use qlm_program::exec::Work;
use qlm_program::graph::{Action, Memory};
use qlm_synth::address::{select, Rule, Select, SelectError};
use qlm_synth::budget::Meter;
use qlm_synth::enumerate::{self, Keep, TermError, TermPlan};
use qlm_synth::exact::reproduces;
use qlm_synth::refine::{acquire, Plan};
use qlm_synth::search::Order;
use qlm_synth::space::{Offer, Space, SpaceError};
use qlm_synth::task::{Example, Frame, InputError, Task, Vocabulary};

fn task(ops: &[AluOp], read: bool, constants: &[i64], further: &[usize]) -> Task {
    Task {
        frame: Frame {
            data: 3,
            constants: constants.to_vec(),
        },
        vocabulary: Vocabulary {
            ops: ops.to_vec(),
            read,
        },
        output: 0,
        further: further.to_vec(),
    }
}

fn plan(max_nodes: usize) -> Plan {
    Plan {
        max_nodes,
        max_expansions_per_query: 2_000_000,
        max_steps_per_query: 1 << 30,
        max_rounds: 10,
        limits: limits(),
        order: Order::HaltFirst,
        call_slots: 0,
    }
}

/// `(a, b) -> (a + b, a - b)`: the sum in r0, the difference in r1.
fn sum_difference(a: i64, b: i64) -> Example {
    Example {
        further: vec![a - b],
        ..example(&[(1, a), (2, b)], &[], a + b, 8, (a + b) as u64)
    }
}

#[test]
fn a_task_with_several_outputs_is_checked() {
    let t = task(&[AluOp::Add], false, &[0, 1], &[1]);
    assert_eq!(t.validate(), Ok(()));
    let with = |further: &[usize]| task(&[AluOp::Add], false, &[0, 1], further).validate();
    assert_eq!(with(&[0]), Err(InputError::OutputTwice(0)));
    assert_eq!(with(&[1, 2, 1]), Err(InputError::OutputTwice(1)));
    assert_eq!(with(&[3]), Err(InputError::OutputNotData(3)));
    assert_eq!(with(&[1, 9]), Err(InputError::OutputNotData(9)));
    // an example gives one answer per output: no fewer, no more
    assert_eq!(t.check(&sum_difference(1, 2)), Ok(()));
    let answers = |given| Err(InputError::Answers { outputs: 2, given });
    assert_eq!(t.check(&example(&[(1, 1)], &[], 1, 8, 1)), answers(1));
    let mut three = sum_difference(1, 2);
    three.further.push(0);
    assert_eq!(t.check(&three), answers(3));
    let one = task(&[AluOp::Add], false, &[0, 1], &[]);
    assert_eq!(
        one.check(&sum_difference(1, 2)),
        Err(InputError::Answers {
            outputs: 1,
            given: 2
        })
    );
    // every answer must be held
    assert!(t.answered(&sum_difference(5, 3), &[8, 2, 3, 0, 1]));
    assert!(!t.answered(&sum_difference(5, 3), &[8, 5, 3, 0, 1]));
    assert!(!t.answered(&sum_difference(5, 3), &[0, 2, 3, 0, 1]));
}

#[test]
fn a_program_is_right_only_if_every_output_is() {
    let ops = [AluOp::Add, AluOp::Sub];
    let two = task(&ops, false, &[0, 1], &[1]);
    let one = task(&ops, false, &[0, 1], &[]);
    let examples: Vec<Example> = [(5, 3), (2, 9), (0, 0), (7, 1), (4, 4), (1, 6)]
        .map(|(a, b)| sum_difference(a, b))
        .to_vec();
    let single: Vec<Example> = (examples.iter())
        .map(|e| Example {
            further: vec![],
            ..e.clone()
        })
        .collect();
    let space = Space::new(&two).unwrap();
    // one output: one node (the sum)
    let a = acquire(&one, &space, &single[..2], &single, plan(3), None).unwrap();
    let first = a.program.expect("found");
    assert_eq!(first.nodes.len(), 1);
    // judged as a program for both outputs, it is wrong on every example it leaves r1 = a on
    let judge = |program, t: &Task, e: &Example| {
        reproduces(t, program, e, limits(), &mut Work::new(1000)).unwrap()
    };
    assert!(judge(&first, &one, &single[0]));
    assert!(!judge(&first, &two, &examples[0]));
    // the same examples with both answers: two nodes, and right on the whole pool exactly
    let a = acquire(&two, &space, &examples[..2], &examples, plan(3), None).unwrap();
    let both = a.program.expect("found");
    assert_eq!(both.nodes.len(), 2);
    assert!(examples.iter().all(|e| judge(&both, &two, e)));
    // an example whose second answer is wrong is not reproduced
    let mut wrong = examples[0].clone();
    wrong.further[0] += 1;
    assert!(!judge(&both, &two, &wrong));
}

#[test]
fn stages_that_compute_one_value_refuse_several_outputs() {
    let two = task(&[AluOp::Add, AluOp::Sub], false, &[0, 1], &[1]);
    let ex = [sum_difference(5, 3), sum_difference(2, 9)];
    let terms = TermPlan {
        max_applications: 2,
        keep: Keep::Distinct,
        max_terms: 1000,
        max_bytes: 1 << 20,
        max_rounds: 4,
        limits: limits(),
        call_slots: 0,
    };
    let mut meter = Meter::new(1000, 1000);
    let r = enumerate::acquire(&two, &[], &ex, &[], terms, &mut meter, None);
    assert_eq!(r.err(), Some(TermError::Input(InputError::SeveralOutputs)));
    let s = Select {
        rule: Rule::Direct,
        keep: 1,
        probes: 1,
        max_steps: 100,
        call_slots: 0,
    };
    let r = select(&two, &[], &ex, s, &mut meter);
    assert_eq!(r.err(), Some(SelectError::SeveralOutputs));
    assert_eq!((meter.expansions, meter.work.used), (0, 0));
}

fn calls(space: &Space) -> Vec<&qlm_program::graph::Call> {
    (space.actions.iter())
        .filter_map(|a| match a {
            Action::Call(c) => Some(c),
            Action::Instr(_) => None,
        })
        .collect()
}

#[test]
fn nothing_further_is_offered_unless_asked() {
    let t = task(&[AluOp::Add], true, &[1, 2], &[]);
    let reader = [count(Memory::ReadOnly)];
    // the default is the space it always was
    let plain = Space::with_operations(&t, &reader).unwrap();
    assert_eq!(Space::build(&t, &[], &reader).unwrap(), plain);
    assert_eq!(
        Space::build_with(&t, &[], &reader, Offer::default()).unwrap(),
        plain
    );
    assert!(calls(&plain)
        .iter()
        .all(|c| c.window.is_none() && c.dsts.len() == 1));
    assert_eq!(calls(&plain).len(), 3 * 25);
    // an operation that needs a form not offered is refused, never left out
    let refused = Err(SpaceError::BadOperation(0));
    assert_eq!(Space::with_operations(&t, &[quot_mod()]), refused);
    assert_eq!(
        Space::with_operations(&t, &[count(Memory::Window)]),
        refused
    );
    let windows = Offer {
        several_results: false,
        windows: true,
    };
    let several = Offer {
        several_results: true,
        windows: false,
    };
    assert_eq!(Space::build_with(&t, &[], &[quot_mod()], windows), refused);
    assert_eq!(
        Space::build_with(&t, &[], &[count(Memory::Window)], several),
        refused
    );
    // a window reader in a task whose programs may not read is refused whatever is offered
    let blind = task(&[AluOp::Add], false, &[1, 2], &[]);
    assert_eq!(
        Space::build_with(&blind, &[], &[count(Memory::Window)], windows),
        refused
    );
}

#[test]
fn offered_calls_are_enumerated_in_full_after_the_others() {
    let t = task(&[AluOp::Add], true, &[1, 2], &[]);
    let windows = Offer {
        several_results: false,
        windows: true,
    };
    let several = Offer {
        several_results: true,
        windows: false,
    };
    // several results: every ordered choice of distinct data registers, every argument pair
    let s = Space::build_with(&t, &[], &[quot_mod()], several).unwrap();
    let c = calls(&s);
    assert_eq!(c.len(), 3 * 2 * 25);
    assert!(c
        .iter()
        .all(|c| c.dsts.len() == 2 && c.dsts[0] != c.dsts[1] && c.window.is_none()));
    assert!(c.iter().all(|c| c.dsts.iter().all(|d| d.0 < 3)));
    assert!(c.contains(&&qlm_program::graph::Call {
        operation: 0,
        dsts: vec![qlm_program::store::Reg(2), qlm_program::store::Reg(0)],
        args: vec![qlm_program::store::Reg(4), qlm_program::store::Reg(1)],
        window: None,
    }));
    // a window reader: only windowed calls, the window's registers any three, constants included
    let s = Space::build_with(&t, &[], &[count(Memory::Window)], windows).unwrap();
    let c = calls(&s);
    assert_eq!(c.len(), 3 * 25 * 125);
    assert!(c.iter().all(|c| c.window.is_some()));
    let Action::Call(wanted) = call(0, &[0], &[1, 2], window(3, 4, 2)) else {
        unreachable!()
    };
    assert!(c.contains(&&wanted));
    // one that reads what it is given: its calls as ever, in the same order, then the windowed
    let plain = Space::with_operations(&t, &[count(Memory::ReadOnly)]).unwrap();
    let s = Space::build_with(&t, &[], &[count(Memory::ReadOnly)], windows).unwrap();
    assert_eq!(s.actions[..plain.actions.len()], plain.actions[..]);
    assert_eq!(calls(&s).len(), 3 * 25 + 3 * 25 * 125);
    assert!(s.actions[plain.actions.len()..]
        .iter()
        .all(|a| matches!(a, Action::Call(c) if c.window.is_some())));
    // an operation with no memory gets no window even when windows are offered
    let both = Offer {
        several_results: true,
        windows: true,
    };
    let s = Space::build_with(&t, &[], &[quot_mod()], both).unwrap();
    assert!(calls(&s).iter().all(|c| c.window.is_none()));
    // and the limit on candidates counts them all
    let wide = Task {
        frame: Frame {
            data: 3,
            constants: (0..30).collect(),
        },
        ..t.clone()
    };
    assert!(Space::with_operations(&wide, &[count(Memory::ReadOnly)]).is_ok());
    assert_eq!(
        Space::build_with(&wide, &[], &[count(Memory::ReadOnly)], windows).err(),
        Some(SpaceError::TooLarge)
    );
}

/// Rows of (key, value) pairs, flattened; `v` in r1, the number of rows in r2; the answer is how
/// many VALUES equal `v`.
fn column_example(pairs: &[(i64, i64)], v: i64) -> Example {
    let memory: Vec<i64> = pairs.iter().flat_map(|(k, x)| [*k, *x]).collect();
    let answer = pairs.iter().filter(|p| p.1 == v).count() as i64;
    example(
        &[(1, v), (2, pairs.len() as i64)],
        &memory,
        answer,
        4,
        pairs.len() as u64,
    )
}

#[test]
fn the_search_reuses_a_walk_on_a_column_through_a_window() {
    // the frame's constants are 1 and 2: the base and the stride of the value column
    let t = task(&[AluOp::Add], true, &[1, 2], &[]);
    let pool = [
        column_example(&[(7, 7), (7, 3), (3, 7)], 7),
        column_example(&[(4, 4), (4, 4), (5, 4), (4, 1)], 4),
        column_example(&[(1, 2)], 1),
        column_example(&[(9, 9), (9, 8), (9, 9), (8, 9), (9, 0)], 9),
        column_example(&[], 3),
        // fewer than rows: a window whose length was the value would be too short for the walk
        column_example(&[(0, 1), (5, 1), (6, 1)], 1),
    ];
    // without windows the walk can only count cells 0..n-1: no one-node program
    let plain = Space::with_operations(&t, &[count(Memory::ReadOnly)]).unwrap();
    let a = acquire(&t, &plain, &pool[..2], &pool, plan(1), None).unwrap();
    assert!(a.program.is_none());
    // with them: one call of the same walk, through (1, 2, rows)
    for memory in [Memory::ReadOnly, Memory::Window] {
        let windows = Offer {
            several_results: false,
            windows: true,
        };
        let space = Space::build_with(&t, &[], &[count(memory)], windows).unwrap();
        let a = acquire(&t, &space, &pool[..2], &pool, plan(1), None).unwrap();
        let g = a.program.expect("found");
        assert_eq!(g.nodes.len(), 1);
        assert_eq!(g.nodes[0].action, call(0, &[0], &[1, 2], window(3, 4, 2)));
        assert_eq!(g.validate(), Ok(()));
        for e in &pool {
            assert_eq!(
                reproduces(&t, &g, e, limits(), &mut Work::new(10_000)),
                Ok(true)
            );
        }
    }
}

#[test]
fn the_search_calls_an_operation_with_two_results() {
    // (a, b) in r1, r2 -> the quotient in r0 and the remainder in r1
    let t = task(&[AluOp::Add], false, &[0, 1], &[1]);
    let ex = |a: i64, b: i64| Example {
        further: vec![a.rem_euclid(b)],
        ..example(&[(1, a), (2, b)], &[], a.div_euclid(b), 4, a as u64)
    };
    let pool = [ex(17, 5), ex(9, 2), ex(3, 7), ex(40, 8), ex(1, 1)];
    let several = Offer {
        several_results: true,
        windows: false,
    };
    let space = Space::build_with(&t, &[], &[quot_mod()], several).unwrap();
    let a = acquire(&t, &space, &pool[..2], &pool, plan(1), None).unwrap();
    let g = a.program.expect("found");
    assert_eq!(g.nodes.len(), 1);
    assert_eq!(g.nodes[0].action, call(0, &[0, 1], &[1, 2], None));
    for e in &pool {
        assert_eq!(
            reproduces(&t, &g, e, limits(), &mut Work::new(1000)),
            Ok(true)
        );
    }
    // the call is two steps of the caller: a budget of one step refuses it, in the search and
    // exactly alike
    let tight: Vec<Example> = (pool.iter())
        .map(|e| Example {
            budget: 1,
            ..e.clone()
        })
        .collect();
    let a = acquire(&t, &space, &tight[..2], &tight, plan(1), None).unwrap();
    assert!(a.program.is_none());
    assert_eq!(
        reproduces(&t, &g, &tight[0], limits(), &mut Work::new(1000)),
        Ok(false)
    );
    let two: Vec<Example> = (pool.iter())
        .map(|e| Example {
            budget: 2,
            ..e.clone()
        })
        .collect();
    assert!(acquire(&t, &space, &two[..2], &two, plan(1), None)
        .unwrap()
        .program
        .is_some());
    assert_eq!(
        reproduces(&t, &g, &two[0], limits(), &mut Work::new(1000)),
        Ok(true)
    );
}
