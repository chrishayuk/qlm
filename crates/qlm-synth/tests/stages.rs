//! Selection by behaviour, and stages on one account.

mod common;
use common::{example, limits, Gen};
use qlm_alu::{AluOp, Value};
use qlm_program::exec::Work;
use qlm_program::graph::{Memory, Operation, StepBound};
use qlm_program::store::Reg;
use qlm_synth::address::{select, Cut, Rule, Select, SelectError};
use qlm_synth::budget::{Meter, Spent};
use qlm_synth::enumerate::{self, Keep, TermPlan, TermStatus};
use qlm_synth::exact::reproduces;
use qlm_synth::refine::{acquire, acquire_within, Plan};
use qlm_synth::search::{Order, Status};
use qlm_synth::space::Space;
use qlm_synth::stages::{self, StageError, Stages};
use qlm_synth::task::{Example, Frame, Task, Vocabulary};

fn task() -> Task {
    Task {
        frame: Frame {
            data: 4,
            constants: vec![0, 1],
        },
        vocabulary: Vocabulary {
            ops: vec![AluOp::Add, AluOp::Sub],
            read: true,
        },
        output: 0,
        further: vec![],
    }
}

const MEMORY: [i64; 6] = [3, 2, 5, 4, 1, 0];

fn data(seed: u64, n: usize, f: impl Fn(i64, i64, i64) -> i64) -> Vec<Example> {
    let mut g = Gen(seed);
    (0..n)
        .map(|i| {
            let (a, b, c) = (g.range(0, 5), g.range(0, 9), g.range(0, 9));
            example(&[(1, a), (2, b), (3, c)], &MEMORY, f(a, b, c), 64, i as u64)
        })
        .collect()
}

fn terms(n: usize) -> TermPlan {
    TermPlan {
        max_applications: n,
        keep: Keep::Distinct,
        max_terms: 100_000,
        max_bytes: 1 << 28,
        max_rounds: 20,
        limits: limits(),
        call_slots: 256,
    }
}

fn graph(nodes: usize) -> Plan {
    Plan {
        max_nodes: nodes,
        max_expansions_per_query: 1_000_000,
        max_steps_per_query: 100_000_000,
        max_rounds: 20,
        limits: limits(),
        order: Order::ReuseFirst,
        call_slots: 256,
    }
}

fn op(reads: bool, f: impl Fn(i64, i64) -> i64) -> Operation {
    let mut t = task();
    t.frame.data = 3;
    t.vocabulary.read = reads;
    let mut g = Gen(9);
    let ex: Vec<Example> = (0..12)
        .map(|i| {
            let (a, b) = (g.range(0, 5), g.range(0, 9));
            example(&[(1, a), (2, b)], &MEMORY, f(a, b), 16, i)
        })
        .collect();
    let mut m = Meter::new(1 << 30, 1 << 40);
    let p = enumerate::acquire(&t, &[], &ex, &[], terms(4), &mut m, None).unwrap();
    let p = p.program.expect("found");
    Operation {
        graph: p.graph,
        data: p.frame.data,
        constants: (p.frame.constants.iter())
            .map(|c| Value::Int((*c).into()))
            .collect(),
        inputs: vec![Reg(1), Reg(2)],
        outputs: vec![Reg(0)],
        steps: StepBound {
            base: 10,
            per_unit: 0,
            max: 100,
        },
        memory: if reads {
            Memory::ReadOnly
        } else {
            Memory::None
        },
    }
}

/// `a + 2b`, `M[a] - b`, and three that do not help.
fn library() -> Vec<Operation> {
    vec![
        op(false, |a, b| a - b - 1),
        op(false, |a, b| a + b + b),
        op(false, |a, b| a + a + 1 + b),
        op(true, |a, b| MEMORY[a as usize] - b),
        op(false, |a, b| b + b + b - a),
    ]
}

fn pick(rule: Rule, keep: usize) -> Select {
    Select {
        rule,
        keep,
        probes: 6,
        max_steps: 10_000_000,
        call_slots: 256,
    }
}

fn meter() -> Meter {
    Meter::new(10_000_000, 1_000_000_000)
}

#[test]
fn direct_finds_the_capability_and_pair_finds_both() {
    let (ops, t) = (library(), task());
    let ex = data(1, 20, |a, b, _| MEMORY[a as usize] - b);
    let s = select(&t, &ops, &ex, pick(Rule::Direct, 1), &mut meter()).unwrap();
    assert_eq!((s.chosen, s.scores[3]), (vec![3], 6));
    // a chain of both
    let ex = data(2, 20, |a, b, c| (MEMORY[a as usize] - b) + c + c);
    let s = select(&t, &ops, &ex, pick(Rule::Pair, 2), &mut meter()).unwrap();
    let mut chosen = s.chosen.clone();
    chosen.sort_unstable();
    assert_eq!((chosen, s.scores[1], s.scores[3]), (vec![1, 3], 6, 6));
    assert!([0, 2, 4].iter().all(|j| s.scores[*j] < 6));
}

/// Ties keep the caller's order; the same operations in another order are scored the same.
#[test]
fn ranking_is_deterministic_and_stable() {
    let (ops, t) = (library(), task());
    let ex = data(3, 20, |a, b, c| a * 1000 + b * c);
    let s = select(&t, &ops, &ex, pick(Rule::Pair, 3), &mut meter()).unwrap();
    let again = select(&t, &ops, &ex, pick(Rule::Pair, 3), &mut meter()).unwrap();
    assert_eq!(s, again);
    let mut sorted: Vec<usize> = (0..5).collect();
    sorted.sort_by_key(|j| std::cmp::Reverse(s.scores[*j]));
    assert_eq!(s.chosen, sorted[..3]);
    let back: Vec<Operation> = ops.iter().rev().cloned().collect();
    let r = select(&t, &back, &ex, pick(Rule::Pair, 3), &mut meter()).unwrap();
    assert_eq!(r.scores.iter().rev().copied().collect::<Vec<_>>(), s.scores);
    // nor does the memory of calls change anything
    let mut none = pick(Rule::Pair, 3);
    none.call_slots = 0;
    assert_eq!(select(&t, &ops, &ex, none, &mut meter()).unwrap(), s);
}

#[test]
fn a_cut_is_reported_and_its_scores_are_not_used() {
    let (ops, t) = (library(), task());
    let ex = data(2, 20, |a, b, c| (MEMORY[a as usize] - b) + c + c);
    let mut small = pick(Rule::Pair, 2);
    small.max_steps = 500;
    let mut m = meter();
    let s = select(&t, &ops, &ex, small, &mut m).unwrap();
    assert_eq!(
        (s.cut, s.chosen.as_slice()),
        (Some(Cut::Allowance), &[0, 1][..])
    );
    assert!(s.scores.iter().all(|x| *x == 0) && s.steps <= 500 && m.work.used == s.steps);
    let mut m = Meter::new(10, 1 << 40);
    let s = select(&t, &ops, &ex, pick(Rule::Pair, 2), &mut m).unwrap();
    assert_eq!(
        (s.cut, m.expansions),
        (Some(Cut::Meter(Spent::Expansions)), 10)
    );
    let mut m = Meter::new(1 << 40, 300);
    let s = select(&t, &ops, &ex, pick(Rule::Pair, 2), &mut m).unwrap();
    assert!(s.cut.is_some() && m.work.used == 300);
    // nothing to probe, or examples with other inputs
    let refused = |t: &Task, ex: &[Example], s: Select| select(t, &ops, ex, s, &mut meter()).err();
    let one = pick(Rule::Direct, 1);
    assert_eq!(refused(&t, &[], one), Some(SelectError::NoExamples));
    let mut odd = ex.clone();
    odd[2].inputs.pop();
    assert_eq!(refused(&t, &odd, one), Some(SelectError::Examples));
}

#[test]
fn each_refusal_is_told_apart_and_no_limit_is_raised_for_the_caller() {
    let (ops, t) = (library(), task());
    let ex = data(1, 20, |a, b, _| MEMORY[a as usize] - b);
    let with = |probes, keep| Select {
        probes,
        ..pick(Rule::Direct, keep)
    };
    // no probes asked for: refused, not raised to one; nothing is charged
    let mut m = meter();
    assert_eq!(
        select(&t, &ops, &ex, with(0, 2), &mut m),
        Err(SelectError::NoProbes)
    );
    assert_eq!((m.expansions, m.work.used), (0, 0));
    // an operation the task may not call, by its position
    let mut blind = t.clone();
    blind.vocabulary.read = false;
    let got = select(&blind, &ops, &ex, with(6, 2), &mut meter());
    assert_eq!(got, Err(SelectError::NotCallable(3)));
    // more probes than examples: every example, and the selection says how many
    let all = select(&t, &ops, &ex, with(1000, 2), &mut meter()).unwrap();
    assert_eq!(all.probes, ex.len());
    assert_eq!(
        all,
        select(&t, &ops, &ex, with(ex.len(), 2), &mut meter()).unwrap()
    );
    // keep 0 selects nothing (the scores are still reported); keep above the library ranks it all
    let none = select(&t, &ops, &ex, with(6, 0), &mut meter()).unwrap();
    assert!(none.chosen.is_empty() && none.scores.len() == ops.len());
    let every = select(&t, &ops, &ex, with(6, 99), &mut meter()).unwrap();
    assert_eq!(every.chosen.len(), ops.len());
    assert_eq!(every.chosen[0], 3);
    assert_eq!(every.scores, none.scores);
    // through the stages the reason is kept
    let s = Stages {
        select: Some(with(0, 2)),
        terms: None,
        graph: None,
    };
    let got = stages::acquire(&t, &ops, &ex[..4], &ex, s, &mut meter(), None);
    assert_eq!(got.err(), Some(StageError::Select(SelectError::NoProbes)));
}

#[test]
fn stages_share_one_account() {
    let (ops, t) = (library(), task());
    let f = |a: i64, b: i64, c: i64| (MEMORY[a as usize] - b) + c + c;
    let (ex, held) = (data(2, 20, f), data(4, 50, f));
    let s = Stages {
        select: Some(pick(Rule::Pair, 2)),
        terms: Some((terms(2), 1_000_000, 100_000_000)),
        graph: None,
    };
    let mut m = meter();
    let r = stages::acquire(&t, &ops, &ex[..4], &ex, s, &mut m, None).unwrap();
    let p = r.program.expect("found");
    assert!(held.iter().all(|e| {
        reproduces(&p.task(&t), &p.graph, e, limits(), &mut Work::new(1 << 20)) == Ok(true)
    }));
    let (sel, te) = (r.selection.unwrap(), r.terms.unwrap());
    let used: u64 = te.queries.iter().map(|q| q.expansions).sum();
    assert_eq!(m.expansions, sel.expansions + used);
    assert_eq!(te.status, TermStatus::Found);
    // just short of what it took, nothing is found, and nothing is overdrawn
    let mut short = Meter::new(m.expansions - 1, 1 << 40);
    let r = stages::acquire(&t, &ops, &ex[..4], &ex, s, &mut short, None).unwrap();
    assert!(r.program.is_none() && short.expansions <= short.max_expansions);
}

/// A branch: terms are ruled out and the graph search, on what is left, finds it.
#[test]
fn graphs_follow_terms() {
    let t = task();
    let f = |_: i64, b: i64, c: i64| if b < c { c } else { b };
    let (ex, held) = (data(5, 30, f), data(6, 50, f));
    let s = Stages {
        select: None,
        terms: Some((terms(2), 100_000, 10_000_000)),
        graph: Some(graph(3)),
    };
    let mut m = meter();
    let r = stages::acquire(&t, &[], &ex[..4], &ex, s, &mut m, None).unwrap();
    assert_eq!(r.terms.as_ref().unwrap().status, TermStatus::Exhausted);
    let p = r.program.expect("found");
    assert!(held.iter().all(|e| {
        reproduces(&p.task(&t), &p.graph, e, limits(), &mut Work::new(1 << 20)) == Ok(true)
    }));
    let terms_used: u64 = r.terms.unwrap().queries.iter().map(|q| q.expansions).sum();
    let g: u64 = (r.graph.unwrap().queries.iter())
        .map(|q| q.stats.expansions)
        .sum();
    assert_eq!(m.expansions, terms_used + g);
    // a later stage gets what is left, not a fresh allowance
    let mut m = Meter::new(terms_used + 5, 1 << 40);
    let r = stages::acquire(&t, &[], &ex[..4], &ex, s, &mut m, None).unwrap();
    assert!(r.program.is_none() && m.expansions == terms_used + 5);
    assert_eq!(
        r.graph.unwrap().queries.last().unwrap().status,
        Status::OutOfBudget
    );
}

/// Without a limit the metered graph acquisition is the plain one.
#[test]
fn an_unlimited_meter_changes_nothing() {
    let t = task();
    let ex = data(5, 30, |_, b, c| if b < c { c } else { b });
    let space = Space::new(&t).unwrap();
    let a = acquire(&t, &space, &ex[..4], &ex, graph(3), None).unwrap();
    let mut m = Meter::new(u64::MAX, u64::MAX);
    let b = acquire_within(&t, &space, &ex[..4], &ex, graph(3), &mut m, None).unwrap();
    assert!(a.program == b.program && a.queries == b.queries);
    let steps: u64 = a.queries.iter().map(|q| q.stats.steps).sum();
    assert!(m.work.used > steps, "exact acceptance is charged too");
}
