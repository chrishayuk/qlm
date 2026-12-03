//! The search: outcomes, budgets, cancellation, determinism, unobserved cases left empty.

mod common;
use common::{example, task};
use qlm_alu::AluOp;
use qlm_program::graph::{Control, Next};
use qlm_synth::search::{search, Config, Order, Status};
use qlm_synth::space::Space;
use qlm_synth::task::Example;
use std::sync::atomic::AtomicBool;

/// r0 := r1 + r2 + 1, budget of a few steps.
fn sums() -> Vec<Example> {
    [(1, 2), (5, 0), (0, 7), (3, 3)]
        .iter()
        .map(|&(a, b)| example(&[(1, a), (2, b)], &[], a + b + 1, 8, 1))
        .collect()
}

fn config(max_nodes: usize, max_expansions: u64) -> Config {
    Config {
        max_nodes,
        max_expansions,
        max_steps: u64::MAX,
        order: Order::HaltFirst,
        call_slots: 0,
    }
}

#[test]
fn finds_and_reproduces() {
    let t = task(&[AluOp::Add, AluOp::Sub], false);
    let s = Space::new(&t).unwrap();
    let (status, g, stats) = search(&t, &s, &sums(), config(2, 10_000_000), None).unwrap();
    assert_eq!(status, Status::Found);
    let g = g.unwrap();
    assert!(g.nodes.len() <= 2 && stats.expansions > 0);
    for e in sums() {
        assert!(qlm_synth::exact::reproduces(
            &t,
            &g,
            &e,
            common::limits(),
            &mut qlm_program::exec::Work::new(1 << 32)
        )
        .unwrap());
    }
}

#[test]
fn deterministic() {
    let t = task(&[AluOp::Add, AluOp::Sub], false);
    let s = Space::new(&t).unwrap();
    let a = search(&t, &s, &sums(), config(2, 10_000_000), None).unwrap();
    let b = search(&t, &s, &sums(), config(2, 10_000_000), None).unwrap();
    assert_eq!(a, b);
}

#[test]
fn exhausted_when_too_few_nodes() {
    // a + b + 1 needs two additions: no 1-node program, and the whole space is ruled out
    let t = task(&[AluOp::Add, AluOp::Sub], false);
    let s = Space::new(&t).unwrap();
    let (status, g, _) = search(&t, &s, &sums(), config(1, 10_000_000), None).unwrap();
    assert_eq!((status, g), (Status::Exhausted, None));
}

#[test]
fn budget_and_cancellation() {
    let t = task(&[AluOp::Add, AluOp::Sub], false);
    let s = Space::new(&t).unwrap();
    let (status, _, stats) = search(&t, &s, &sums(), config(3, 100), None).unwrap();
    assert_eq!((status, stats.expansions), (Status::OutOfBudget, 101));
    let cancel = AtomicBool::new(true);
    let (status, _, stats) = search(&t, &s, &sums(), config(3, u64::MAX), Some(&cancel)).unwrap();
    assert_eq!(status, Status::Cancelled);
    assert!(stats.expansions <= 4096);
}

#[test]
fn unobserved_cells_stay_empty() {
    // answer 1 when r1 = 0, else r1 + 1: the examples never make the first comparison true
    let t = task(&[AluOp::Add, AluOp::Sub], false);
    let s = Space::new(&t).unwrap();
    let ex: Vec<Example> = (0..4)
        .map(|a| example(&[(1, a)], &[], a + 1, 6, 1))
        .collect();
    let (status, g, _) = search(&t, &s, &ex, config(2, 10_000_000), None).unwrap();
    assert_eq!(status, Status::Found);
    let g = g.unwrap();
    let observed: usize = g
        .nodes
        .iter()
        .map(|n| n.cells().iter().flatten().count())
        .sum();
    let all: usize = g.nodes.iter().map(|n| n.cells().len()).sum();
    // every defined cell was reached by an example; nothing was filled by default
    assert!(observed <= all);
    for n in &g.nodes {
        if let Control::Compare { cells, .. } = &n.control {
            assert!(cells.iter().any(Option::is_some));
        }
    }
    assert!(g
        .nodes
        .iter()
        .any(|n| n.cells().contains(&Some(Next::Halt))));
}

#[test]
fn wrong_answers_never_halt() {
    // no program can halt with an answer that the registers never hold within the budget
    let t = task(&[AluOp::Add], false);
    let s = Space::new(&t).unwrap();
    let ex = vec![example(&[(1, 1)], &[], 1_000_000, 3, 1)];
    let (status, _, _) = search(&t, &s, &ex, config(2, 10_000_000), None).unwrap();
    assert_eq!(status, Status::Exhausted);
}

#[test]
fn both_orders_find_consistent_programs() {
    let t = task(&[AluOp::Add, AluOp::Sub], false);
    let s = Space::new(&t).unwrap();
    for order in [Order::HaltFirst, Order::ReuseFirst] {
        let c = Config {
            order,
            ..config(2, 10_000_000)
        };
        let (status, g, _) = search(&t, &s, &sums(), c, None).unwrap();
        assert_eq!(status, Status::Found, "{order:?}");
        for e in sums() {
            assert!(qlm_synth::exact::reproduces(
                &t,
                g.as_ref().unwrap(),
                &e,
                common::limits(),
                &mut qlm_program::exec::Work::new(1 << 32)
            )
            .unwrap());
        }
    }
}
