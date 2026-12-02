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
    }
}

fn plan(max_nodes: usize) -> Plan {
    Plan {
        max_nodes,
        max_expansions_per_query: 50_000_000,
        max_rounds: 20,
        limits: Limits::bounded(4096, 8192),
    }
}

/// Inputs (r1 = n, r2 = k), answer n * k, budget linear in n.
fn product(n: i64, k: i64) -> Example {
    Example {
        inputs: vec![(1, n), (2, k)],
        memory: vec![],
        output: n * k,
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
    let a = acquire(&t, &space, &initial, &pool, plan(3), None);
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
            qlm_synth::exact::reproduces(&t, &program, &e, Limits::bounded(4096, 8192)),
            "{n} {k}"
        );
    }
}
