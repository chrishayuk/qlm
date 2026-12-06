//! End-to-end acquisition from input/output examples. The examples are test data: the crate is
//! given only a frame, a vocabulary, an output register and examples.

use qlm_alu::{AluOp, Limits};
use qlm_synth::refine::{acquire, Plan};
use qlm_synth::space::Space;
use qlm_synth::task::{Example, Frame, Task, Vocabulary};

fn task(ops: Vec<AluOp>, read: bool) -> Task {
    Task {
        frame: Frame {
            data: 3,
            constants: vec![0, 1],
        },
        vocabulary: Vocabulary { ops, read },
        output: 0,
        further: vec![],
    }
}

fn plan(max_nodes: usize) -> Plan {
    Plan {
        max_nodes,
        max_expansions_per_query: 50_000_000,
        max_steps_per_query: u64::MAX,
        max_rounds: 20,
        limits: Limits::bounded(4096, 8192),
        order: qlm_synth::search::Order::HaltFirst,
        call_slots: 0,
    }
}

/// Inputs (r1 = n, r2 = k), answer n * k, budget linear in n.
fn product(n: i64, k: i64) -> Example {
    Example {
        inputs: vec![(1, n), (2, k)],
        memory: vec![],
        output: n * k,
        further: vec![],
        budget: 4 * n as u64 + 6,
        size: n as u64,
    }
}

#[test]
fn acquires_repeated_addition() {
    let t = task(vec![AluOp::Add, AluOp::Sub], false);
    let space = Space::new(&t).unwrap();
    let initial = [product(0, 3), product(1, 5), product(2, 4), product(3, 7)];
    let pool: Vec<Example> = (0..=6)
        .flat_map(|n| (1..=9).map(move |k| product(n, k)))
        .collect();
    let start = std::time::Instant::now();
    let a = acquire(&t, &space, &initial, &pool, plan(3), None).unwrap();
    let secs = start.elapsed().as_secs_f64();
    for q in &a.queries {
        eprintln!("{q:?}");
    }
    let program = a.program.expect("acquired");
    eprintln!(
        "{} nodes, {} examples, {secs:.2}s",
        program.nodes.len(),
        a.examples_used.len()
    );
    for r in program.to_rules().unwrap() {
        eprintln!("  {r}");
    }
    // generalisation far beyond the examples, on the exact engine
    for (n, k) in [(100, 7), (1000, 9), (537, -3)] {
        let e = Example {
            budget: 4 * n as u64 + 6,
            ..product(n, k)
        };
        assert!(
            qlm_synth::exact::reproduces(
                &t,
                &program,
                &e,
                Limits::bounded(4096, 8192),
                &mut qlm_program::exec::Work::new(1 << 32)
            )
            .unwrap(),
            "{n} {k}"
        );
    }
}

fn list(xs: &[i64], answer: i64) -> Example {
    let n = xs.len() as i64;
    Example {
        inputs: vec![(2, n)],
        memory: xs.to_vec(),
        output: answer,
        further: vec![],
        budget: 4 * n as u64 + 6,
        size: n as u64,
    }
}

fn lists(seed: u64, count: usize, max_len: usize, f: fn(&[i64]) -> i64) -> Vec<Example> {
    let mut g = seed;
    let mut next = move || {
        g = g
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        g >> 33
    };
    (0..count)
        .map(|_| {
            let len = 1 + (next() as usize % max_len);
            let xs: Vec<i64> = (0..len).map(|_| 1 + (next() % 99) as i64).collect();
            list(&xs, f(&xs))
        })
        .collect()
}

fn acquire_list(
    f: fn(&[i64]) -> i64,
    max_nodes: usize,
    budget: u64,
) -> qlm_program::graph::ProgramGraph {
    let t = task(vec![AluOp::Add, AluOp::Sub], true);
    let space = Space::new(&t).unwrap();
    let initial = [
        list(&[4], f(&[4])),
        list(&[3, 8], f(&[3, 8])),
        list(&[9, 2, 5], f(&[9, 2, 5])),
    ];
    let pool = lists(1, 60, 6, f);
    let p = Plan {
        max_expansions_per_query: budget,
        ..plan(max_nodes)
    };
    let a = acquire(&t, &space, &initial, &pool, p, None).unwrap();
    for q in &a.queries {
        eprintln!("{q:?}");
    }
    let program = a.program.expect("acquired");
    for e in lists(2, 20, 100, f) {
        assert!(qlm_synth::exact::reproduces(
            &t,
            &program,
            &e,
            Limits::bounded(4096, 8192),
            &mut qlm_program::exec::Work::new(1 << 32)
        )
        .unwrap());
    }
    program
}

#[test]
fn acquires_list_sum_from_memory() {
    acquire_list(|xs| xs.iter().sum(), 3, 300_000_000);
}

#[test]
fn acquires_list_maximum_with_a_branch() {
    let g = acquire_list(|xs| *xs.iter().max().unwrap(), 3, 2_000_000_000);
    assert!(g
        .nodes
        .iter()
        .any(|n| matches!(n.control, qlm_program::graph::Control::Compare { .. })));
}

#[test]
fn exact_acceptance_rejects_wrong_and_over_budget() {
    let t = task(vec![AluOp::Add, AluOp::Sub], false);
    let space = Space::new(&t).unwrap();
    let a = acquire(
        &t,
        &space,
        &[product(2, 3), product(3, 4)],
        &[],
        plan(2),
        None,
    )
    .unwrap();
    let g = a.program.unwrap();
    assert!(!qlm_synth::exact::reproduces(
        &t,
        &g,
        &Example {
            output: 13,
            further: vec![],
            ..product(3, 4)
        },
        Limits::bounded(64, 128),
        &mut qlm_program::exec::Work::new(1 << 32)
    )
    .unwrap());
    assert!(!qlm_synth::exact::reproduces(
        &t,
        &g,
        &Example {
            budget: 2,
            ..product(30, 4)
        },
        Limits::bounded(64, 128),
        &mut qlm_program::exec::Work::new(1 << 32)
    )
    .unwrap());
}
