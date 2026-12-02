//! Cumulative acquisition: a program acquired from examples is reused, as data, to acquire a
//! program whose primitives alone make it harder. Every program here is acquired from examples:
//! multiplication (ADD, SUB) first; then power and factorial with ADD and SUB only, with the
//! acquired multiplication offered as an anonymous library entry. Test data only.

mod common;
use common::limits;
use qlm_alu::AluOp;
use qlm_program::graph::ProgramGraph;
use qlm_synth::exact::reproduces;
use qlm_synth::library::Entry;
use qlm_synth::refine::{acquire, Plan};
use qlm_synth::search::Order;
use qlm_synth::space::Space;
use qlm_synth::task::{Example, Frame, Task, Vocabulary};

fn task(data: usize) -> Task {
    Task {
        frame: Frame {
            data,
            constants: vec![0, 1],
        },
        vocabulary: Vocabulary {
            ops: vec![AluOp::Add, AluOp::Sub],
            read: false,
        },
        output: 0,
    }
}

fn plan(max_nodes: usize, budget: u64) -> Plan {
    Plan {
        max_nodes,
        max_expansions_per_query: budget,
        max_rounds: 30,
        limits: limits(),
        order: Order::ReuseFirst,
    }
}

/// The step budget grows with the answer: these programs run in time proportional to it.
fn example(inputs: &[(usize, i64)], output: i64, size: u64) -> Example {
    let size = size + output.unsigned_abs();
    Example {
        inputs: inputs.to_vec(),
        memory: vec![],
        output,
        budget: 4 * size + 6,
        size,
    }
}

fn acquired_multiplication() -> ProgramGraph {
    let t = task(3);
    let product = |n: i64, k: i64| example(&[(1, n), (2, k)], n * k, n as u64);
    let initial = [product(0, 3), product(1, 5), product(2, 4), product(3, 7)];
    let pool: Vec<Example> = (0..=6)
        .flat_map(|n| (1..=9).map(move |k| product(n, k)))
        .collect();
    let a = acquire(
        &t,
        &Space::new(&t).unwrap(),
        &initial,
        &pool,
        plan(2, 10_000_000),
        None,
    );
    a.program.expect("multiplication acquired")
}

fn power(b: i64, e: u32) -> Example {
    example(&[(1, b), (2, e as i64)], b.pow(e), e as u64)
}

fn factorial(n: i64) -> Example {
    example(&[(1, n)], (1..=n).product(), n as u64)
}

fn run(
    name: &str,
    library: &[Entry],
    initial: &[Example],
    pool: &[Example],
    tests: &[Example],
) -> Option<ProgramGraph> {
    let t = task(4);
    let space = Space::with_library(&t, library).unwrap();
    let start = std::time::Instant::now();
    let a = acquire(&t, &space, initial, pool, plan(4, 300_000_000), None);
    let expansions: u64 = a.queries.iter().map(|q| q.stats.expansions).sum();
    eprintln!(
        "{name}: library entries {}, blocks {}, found {}, {:.1}s, {} expansions, {} examples",
        library.len(),
        space.blocks.len(),
        a.program.is_some(),
        start.elapsed().as_secs_f64(),
        expansions,
        a.examples_used.len()
    );
    let g = a.program?;
    for r in g.to_rules().unwrap() {
        eprintln!("    {r}");
    }
    for e in tests {
        assert!(
            reproduces(&t, &g, e, limits()),
            "{name}: fails on {:?}",
            e.inputs
        );
    }
    Some(g)
}

fn power_sets() -> (Vec<Example>, Vec<Example>, Vec<Example>) {
    let initial = vec![power(2, 0), power(2, 1), power(3, 1), power(2, 2)];
    let pool = (1..=3)
        .flat_map(|b| (0..=4).map(move |e| power(b, e)))
        .collect();
    let tests = (1..=3)
        .flat_map(|b| (5..=9).map(move |e| power(b, e)))
        .collect();
    (initial, pool, tests)
}

fn factorial_sets() -> (Vec<Example>, Vec<Example>, Vec<Example>) {
    let initial = vec![factorial(0), factorial(1), factorial(2), factorial(3)];
    let pool = (0..=5).map(factorial).collect();
    let tests = (6..=9).map(factorial).collect();
    (initial, pool, tests)
}

/// EXPERIMENT (negative, 2026-12-02): with the acquired multiplication offered as a spliced block
/// (24 bindings), power was NOT acquired within 300M expansions per query (about 10 min): the
/// in-place block still needs 4 free nodes of scaffolding (initialise, count down, copy, clear).
/// Run with `--ignored`. See q-lm `docs/mid/compute-010.md`.
#[test]
#[ignore]
fn power_and_factorial_by_reusing_acquired_multiplication() {
    let mul = Entry {
        graph: acquired_multiplication(),
        frame: task(3).frame,
    };
    let library = [mul];
    let (i, p, t) = power_sets();
    assert!(run("power, with library", &library, &i, &p, &t).is_some());
    let (i, p, t) = factorial_sets();
    assert!(run("factorial, with library", &library, &i, &p, &t).is_some());
}

/// The control: the same tasks and budgets without the library. (2026-12-02: power not found;
/// factorial "found" a 4-node program that fits n <= 5 and fails at n = 6.)
#[test]
#[ignore]
fn power_and_factorial_without_library() {
    let (i, p, t) = power_sets();
    run("power, no library", &[], &i, &p, &t);
    let (i, p, t) = factorial_sets();
    run("factorial, no library", &[], &i, &p, &t);
}

#[test]
fn library_blocks_bind_by_constant_value() {
    let mul = Entry {
        graph: acquired_multiplication(),
        frame: task(3).frame,
    };
    let t = task(4);
    // 3 data registers into 4: 4 * 3 * 2 = 24 bindings
    assert_eq!(
        Space::with_library(&t, std::slice::from_ref(&mul))
            .unwrap()
            .blocks
            .len(),
        24
    );
    // a host without the constant 1 cannot host the entry
    let mut no_one = task(4);
    no_one.frame.constants = vec![0, 2];
    assert!(Space::with_library(&no_one, &[mul])
        .unwrap()
        .blocks
        .is_empty());
}
