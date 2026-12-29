//! The memory of calls changes no outcome: the same programs, the same choices, the same logical
//! work, at every work limit; only physical steps are saved.

use qlm_alu::{AluOp, BigInt, Limits, Value};
use qlm_program::exec::Work;
use qlm_program::graph::{
    Action, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound,
};
use qlm_program::step::{Instr, Operand};
use qlm_program::store::Reg;
use qlm_synth::cache::Calls;
use qlm_synth::eval;
use qlm_synth::refine::{acquire, Plan};
use qlm_synth::search::{search, Config, Order, Stats};
use qlm_synth::space::Space;
use qlm_synth::task::{Example, Frame, Task, Vocabulary};

fn apply(op: AluOp, dst: usize, a: usize, b: usize) -> Action {
    Action::Instr(Instr::Apply {
        op,
        dst: Reg(dst),
        args: vec![Operand::Reg(Reg(a)), Operand::Reg(Reg(b))],
    })
}

/// r0 += r1 * r2 by repeated addition (r3 = 0, r4 = 1).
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
        constants: vec![Value::Int(BigInt::from(0)), Value::Int(BigInt::from(1))],
        inputs: vec![Reg(1), Reg(2)],
        outputs: vec![Reg(0)],
        steps: StepBound {
            base: 6,
            per_unit: 4,
            max: 1 << 12,
        },
        memory: Memory::None,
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

/// r0 = x * x * y.
fn example(x: i64, y: i64) -> Example {
    Example {
        inputs: vec![(1, x), (2, y)],
        memory: vec![],
        output: x * x * y,
        further: vec![],
        budget: 16,
        size: (x + y) as u64,
    }
}

#[test]
fn searches_are_identical_with_and_without_memory() {
    let t = task();
    let space = Space::with_operations(&t, &[mul()]).unwrap();
    let ex = [example(2, 3), example(3, 5), example(5, 2)];
    let mut hits = 0;
    // limits from far too little to ample: every way a search can end, cut mid-call included
    for max_steps in [1, 10, 100, 999, 1000, 1001, 12_345, 100_000, 1 << 24] {
        for max_nodes in [1, 2] {
            let run = |call_slots| {
                let c = Config {
                    max_nodes,
                    max_expansions: 200_000,
                    max_steps,
                    order: Order::ReuseFirst,
                    call_slots,
                };
                search(&t, &space, &ex, c, None).unwrap()
            };
            let (s0, g0, n0) = run(0);
            assert_eq!((n0.calls.hits, n0.calls.saved), (0, 0));
            for slots in [1, 7, 64, 1 << 16] {
                let (s, g, n) = run(slots);
                assert_eq!((s, &g), (s0, &g0), "limit {max_steps} slots {slots}");
                let logical = |n: Stats| (n.expansions, n.steps, n.calls.calls);
                assert_eq!(logical(n), logical(n0), "limit {max_steps} slots {slots}");
                assert!(n.calls.saved <= n.steps);
                hits += n.calls.hits;
            }
        }
    }
    assert!(hits > 1000, "{hits}");
}

#[test]
fn acquisition_is_identical_with_and_without_memory() {
    let t = task();
    let space = Space::with_operations(&t, &[mul()]).unwrap();
    let pool: Vec<Example> = (0..5)
        .flat_map(|x| (0..5).map(move |y| example(x, y)))
        .collect();
    let run = |call_slots| {
        let plan = Plan {
            max_nodes: 2,
            max_expansions_per_query: 1_000_000,
            max_steps_per_query: 1 << 32,
            max_rounds: 20,
            limits: Limits::bounded(4096, 8192),
            order: Order::ReuseFirst,
            call_slots,
        };
        acquire(&t, &space, &[example(2, 3)], &pool, plan, None).unwrap()
    };
    let (a, b) = (run(0), run(1 << 14));
    assert!(a.program.is_some());
    assert_eq!(a.program, b.program);
    assert_eq!(a.examples_used, b.examples_used);
    for (p, q) in a.queries.iter().zip(&b.queries) {
        assert_eq!(
            (
                p.nodes,
                p.examples,
                p.status,
                p.stats.expansions,
                p.stats.steps
            ),
            (
                q.nodes,
                q.examples,
                q.status,
                q.stats.expansions,
                q.stats.steps
            )
        );
    }
    assert_eq!(a.queries.len(), b.queries.len());
}

/// One call at every remaining allowance of work: remembered or not, the same result and the same
/// work used; and a call cut short by the limit is not remembered as a failure.
#[test]
fn a_remembered_call_never_succeeds_where_an_executed_one_would_not() {
    let op = mul();
    let mut full = Work::new(u64::MAX);
    let want = eval::call_one(&op, &[9, 7], &[], &mut full);
    assert_eq!(want, Some(63));
    for limit in 0..full.used + 3 {
        let mut plain = Work::new(limit);
        let r = eval::call_one(&op, &[9, 7], &[], &mut plain);
        // remembered under an ample limit, then asked under this one
        let mut m = Calls::new(8);
        m.call(0, &[9, 7], &mut Work::new(u64::MAX), |w| {
            eval::call_one(&op, &[9, 7], &[], w)
        });
        let mut w = Work::new(limit);
        let hit = m.call(0, &[9, 7], &mut w, |_| unreachable!("remembered"));
        assert_eq!((hit, w.used), (r, plain.used), "limit {limit}");
        // asked under this limit first, then under an ample one
        let mut m = Calls::new(8);
        m.call(0, &[9, 7], &mut Work::new(limit), |w| {
            eval::call_one(&op, &[9, 7], &[], w)
        });
        let mut w = Work::new(u64::MAX);
        let after = m.call(0, &[9, 7], &mut w, |w| eval::call_one(&op, &[9, 7], &[], w));
        assert_eq!((after, w.used), (want, full.used), "limit {limit}");
    }
}

/// A call that fails by its own allowance fails whatever the limit: remembered, and the same.
#[test]
fn own_allowance_failures_are_remembered() {
    let op = mul();
    let mut plain = Work::new(u64::MAX);
    assert_eq!(eval::call_one(&op, &[5000, 1], &[], &mut plain), None);
    let mut m = Calls::new(8);
    for _ in 0..2 {
        let mut w = Work::new(u64::MAX);
        let r = m.call(0, &[5000, 1], &mut w, |w| {
            eval::call_one(&op, &[5000, 1], &[], w)
        });
        assert_eq!((r, w.used), (None, plain.used));
    }
    assert_eq!(m.stats.hits, 1);
}

/// Operations and argument lists that could be confused are not.
#[test]
fn keys_do_not_collide() {
    let mut m = Calls::new(1);
    let mut w = Work::new(u64::MAX);
    for (j, args, v) in [
        (0, &[1, 2][..], 10),
        (1, &[1, 2], 20),
        (0, &[2, 1], 30),
        (0, &[1], 40),
        (0, &[1, 0], 50),
        (0, &[1, 2], 10),
    ] {
        assert_eq!(m.call(j, args, &mut w, |_| Some(v)), Some(v));
    }
    assert_eq!(m.stats.hits, 0);
}
