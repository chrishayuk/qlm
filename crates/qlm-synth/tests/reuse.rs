//! Cumulative acquisition: a program acquired from examples is reused, as data, to acquire a
//! program whose primitives alone make it harder. Every program here is acquired from examples:
//! multiplication (ADD, SUB) first; then power and factorial with ADD and SUB only, with the
//! acquired multiplication offered either as structure to copy (a spliced block) or PROMOTED to an
//! operation the search can call in one node (executed by its own graph). Test data only.

mod common;
use common::limits;
use qlm_alu::AluOp;
use qlm_alu::{BigInt, Value};
use qlm_program::graph::{Action, Memory, Operation, ProgramGraph, StepBound};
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
        further: vec![],
    }
}

fn plan(max_nodes: usize, budget: u64) -> Plan {
    Plan {
        max_nodes,
        max_expansions_per_query: budget,
        max_steps_per_query: 20_000_000_000,
        max_rounds: 30,
        limits: limits(),
        order: Order::ReuseFirst,
        call_slots: 0,
    }
}

/// The step budget grows with the answer: these programs run in time proportional to it.
fn example(inputs: &[(usize, i64)], output: i64, size: u64) -> Example {
    let size = size + output.unsigned_abs();
    Example {
        inputs: inputs.to_vec(),
        memory: vec![],
        output,
        further: vec![],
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
    )
    .unwrap();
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
    run_in(name, &space, initial, pool, tests, 300_000_000)
}

fn run_in(
    name: &str,
    space: &Space,
    initial: &[Example],
    pool: &[Example],
    tests: &[Example],
    budget: u64,
) -> Option<ProgramGraph> {
    let t = task(4);
    let library = &space.operations;
    let start = std::time::Instant::now();
    let a = acquire(&t, space, initial, pool, plan(4, budget), None).unwrap();
    let expansions: u64 = a.queries.iter().map(|q| q.stats.expansions).sum();
    eprintln!(
        "{name}: operations {}, blocks {}, found {}, {:.1}s, {} expansions, {} examples",
        library.len(),
        space.blocks.len(),
        a.program.is_some(),
        start.elapsed().as_secs_f64(),
        expansions,
        a.examples_used.len()
    );
    for q in &a.queries {
        eprintln!(
            "    k={} examples={} {:?} expansions={} steps={}",
            q.nodes, q.examples, q.status, q.stats.expansions, q.stats.steps
        );
    }
    let g = a.program?;
    for (i, n) in g.nodes.iter().enumerate() {
        eprintln!("    n{i}: {:?} {:?}", n.action, n.control);
    }
    for e in tests {
        assert!(
            reproduces(
                &t,
                &g,
                e,
                limits(),
                &mut qlm_program::exec::Work::new(1 << 32)
            )
            .unwrap(),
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
#[ignore = "an experiment with a recorded negative result: fails after about 10 minutes"]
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
#[ignore = "a control experiment that reports and asserts nothing"]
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

/// A program acquired in the frame of `task(3)` (inputs r1, r2; answer r0), promoted to an
/// operation. Its step allowance has the same generic form as every example's budget here,
/// linear in the size of its input: 6 + 4 * (|x| + |y|), at most 2^18 steps.
fn promoted(graph: ProgramGraph) -> Operation {
    Operation {
        graph,
        data: 3,
        constants: vec![Value::Int(BigInt::from(0)), Value::Int(BigInt::from(1))],
        inputs: vec![qlm_program::store::Reg(1), qlm_program::store::Reg(2)],
        outputs: vec![qlm_program::store::Reg(0)],
        steps: StepBound {
            base: 6,
            per_unit: 4,
            max: 1 << 18,
        },
        memory: Memory::None,
    }
}

fn calls(g: &ProgramGraph) -> usize {
    g.nodes
        .iter()
        .filter(|n| matches!(n.action, Action::Call(_)))
        .count()
}

/// The acquired multiplication, promoted to an operation, makes power and factorial (ADD and SUB
/// only) acquirable: each is found as a 3-node graph that calls it, exact on held-out inputs.
/// (2026-12-03: power 183 s, factorial 97 s.) Run with `--ignored`.
#[test]
#[ignore = "an acquisition of about 5 minutes"]
fn power_and_factorial_by_calling_promoted_multiplication() {
    let t = task(4);
    let space = Space::with_operations(&t, &[promoted(acquired_multiplication())]).unwrap();
    let (i, p, tests) = power_sets();
    let g = run_in("power, promoted", &space, &i, &p, &tests, 100_000_000).expect("power");
    assert!(calls(&g) > 0, "power uses the acquired multiplication");
    let (i, p, tests) = factorial_sets();
    let g = run_in("factorial, promoted", &space, &i, &p, &tests, 100_000_000).expect("factorial");
    assert!(calls(&g) > 0, "factorial uses the acquired multiplication");
}

/// A program acquired for something else (r0 = r1 + r2 + 1), from ADD and SUB.
fn acquired_increment_sum() -> ProgramGraph {
    let t = task(3);
    let f = |a: i64, b: i64| example(&[(1, a), (2, b)], a + b + 1, (a + b) as u64);
    let initial = [f(0, 0), f(1, 2), f(3, 1), f(2, 5)];
    let pool: Vec<Example> = (0..=6)
        .flat_map(|a| (0..=6).map(move |b| f(a, b)))
        .collect();
    let a = acquire(
        &t,
        &Space::new(&t).unwrap(),
        &initial,
        &pool,
        plan(3, 10_000_000),
        None,
    )
    .unwrap();
    a.program.expect("a + b + 1 acquired")
}

/// The control: an irrelevant promoted program in place of multiplication, the same budget.
/// (2026-12-03: power not found; factorial "found" a 4-node program that fits n <= 5 and fails at
/// n = 6, so this test FAILS there, which is the result.) Run with `--ignored`; recorded in q-lm
/// `docs/mid/compute-010.md`.
#[test]
#[ignore = "a control experiment that fails by design"]
fn power_and_factorial_with_an_irrelevant_operation() {
    let t = task(4);
    let space = Space::with_operations(&t, &[promoted(acquired_increment_sum())]).unwrap();
    let (i, p, tests) = power_sets();
    run_in(
        "power, irrelevant operation",
        &space,
        &i,
        &p,
        &tests,
        100_000_000,
    );
    let (i, p, tests) = factorial_sets();
    run_in(
        "factorial, irrelevant operation",
        &space,
        &i,
        &p,
        &tests,
        100_000_000,
    );
}
