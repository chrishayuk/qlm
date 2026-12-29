//! Term search: what it finds, its limits, lowering, refinement, promotion, merging, and that the program it
//! returns is the one the exact engine runs.

mod common;
use common::{example, limits, Gen};
use qlm_alu::AluOp;
use qlm_program::capability::{id, Library};
use qlm_program::exec::Work;
use qlm_program::graph::{Memory, Operation, StepBound};
use qlm_program::store::Reg;
use qlm_synth::budget::{Meter, Spent};
use qlm_synth::enumerate::{acquire, Keep, TermAcquisition, TermError, TermPlan, TermStatus};
use qlm_synth::exact::reproduces;
use qlm_synth::json;
use qlm_synth::space::SpaceError;
use qlm_synth::task::{Example, Frame, Task, Vocabulary};
use qlm_synth::term::{lower, Arena, LowerError, Operator, Term};
use std::sync::atomic::AtomicBool;

fn task(read: bool) -> Task {
    Task {
        frame: Frame {
            data: 4,
            constants: vec![0, 1],
        },
        vocabulary: Vocabulary {
            ops: vec![AluOp::Add, AluOp::Sub],
            read,
        },
        output: 0,
        further: vec![],
    }
}

fn plan(n: usize, keep: Keep) -> TermPlan {
    TermPlan {
        max_applications: n,
        keep,
        max_terms: 1_000_000,
        max_bytes: 1 << 30,
        max_rounds: 20,
        limits: limits(),
        call_slots: 1 << 10,
    }
}

fn meter() -> Meter {
    Meter::new(10_000_000, 1_000_000_000)
}

/// Examples of `f` on three numbers (and a memory).
fn data(seed: u64, n: usize, f: impl Fn(&[i64], i64, i64, i64) -> i64) -> Vec<Example> {
    let mut g = Gen(seed);
    (0..n)
        .map(|i| {
            let m: Vec<i64> = (0..6).map(|k| (k * 5 + 3) % 6).collect();
            let (a, b, c) = (g.range(0, 5), g.range(0, 9), g.range(0, 9));
            example(&[(1, a), (2, b), (3, c)], &m, f(&m, a, b, c), 32, i as u64)
        })
        .collect()
}

/// The operation `g(x, y)` acquired by terms, promoted.
fn promoted(reads: bool, f: impl Fn(&[i64], i64, i64) -> i64) -> Operation {
    let t = Task {
        frame: Frame {
            data: 3,
            constants: vec![0, 1],
        },
        ..task(reads)
    };
    let mut g = Gen(7);
    let ex: Vec<Example> = (0..12)
        .map(|i| {
            let m: Vec<i64> = (0..6).map(|k| (k * 5 + 3) % 6).collect();
            let (a, b) = (g.range(0, 5), g.range(0, 9));
            example(&[(1, a), (2, b)], &m, f(&m, a, b), 16, i)
        })
        .collect();
    let a = acquire(
        &t,
        &[],
        &ex,
        &[],
        plan(4, Keep::Distinct),
        &mut meter(),
        None,
    )
    .unwrap();
    let p = a.program.expect("found");
    Operation {
        graph: p.graph,
        data: p.frame.data,
        constants: (p.frame.constants.iter())
            .map(|c| qlm_alu::Value::Int((*c).into()))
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

fn reproduces_all(t: &Task, a: &TermAcquisition, ex: &[Example]) -> bool {
    let p = a.program.as_ref().unwrap();
    ex.iter()
        .all(|e| reproduces(&p.task(t), &p.graph, e, limits(), &mut Work::new(1 << 30)) == Ok(true))
}

#[test]
fn finds_compositions_and_generalises() {
    let t = task(true);
    let f = |m: &[i64], a: i64, b: i64, c: i64| m[a as usize] + b + b - c;
    let (train, held) = (data(1, 12, f), data(2, 50, f));
    for keep in [Keep::Every, Keep::Distinct] {
        let a = acquire(&t, &[], &train, &[], plan(4, keep), &mut meter(), None).unwrap();
        assert_eq!(a.status, TermStatus::Found);
        assert!(reproduces_all(&t, &a, &held));
    }
}

#[test]
fn distinct_keeps_fewer_terms_and_costs_no_more() {
    let t = task(false);
    let f = |_: &[i64], a: i64, b: i64, c: i64| a + b + c + c;
    let train = data(1, 12, f);
    let kept = |keep| {
        let mut m = meter();
        let a = acquire(&t, &[], &train, &[], plan(3, keep), &mut m, None).unwrap();
        assert_eq!(a.status, TermStatus::Found);
        (a.queries[0].kept, m.expansions, m.work.used)
    };
    let (every, distinct) = (kept(Keep::Every), kept(Keep::Distinct));
    assert!(distinct.0 < every.0 && distinct.1 < every.1 && distinct.2 < every.2);
}

/// On one example `b + b` and `b * 2`-like terms are equal to many others: adding examples must bring back
/// what was discarded as equal.
#[test]
fn refinement_reconsiders_discarded_terms() {
    let t = task(false);
    let f = |_: &[i64], a: i64, b: i64, c: i64| a + a + b - c;
    let pool = data(3, 30, f);
    // an example on which every input is equal: nearly everything coincides
    let first = vec![example(&[(1, 1), (2, 1), (3, 1)], &[], 2, 32, 0)];
    let mut m = meter();
    let a = acquire(
        &t,
        &[],
        &first,
        &pool,
        plan(3, Keep::Distinct),
        &mut m,
        None,
    )
    .unwrap();
    assert_eq!(a.status, TermStatus::Found);
    assert!(a.queries.len() > 1 && a.examples_used.len() == a.queries.len());
    assert!(reproduces_all(&t, &a, &pool));
    assert!(m.expansions >= a.queries.iter().map(|q| q.expansions).sum());
}

#[test]
fn one_meter_covers_refinement() {
    let t = task(false);
    let f = |_: &[i64], a: i64, b: i64, c: i64| a + a + b - c;
    let pool = data(3, 30, f);
    let first = vec![example(&[(1, 1), (2, 1), (3, 1)], &[], 2, 32, 0)];
    let mut full = meter();
    let p = plan(3, Keep::Distinct);
    acquire(&t, &[], &first, &pool, p, &mut full, None).unwrap();
    for cut in [1, full.expansions / 2, full.expansions - 1] {
        let mut m = Meter::new(cut, 1 << 40);
        let a = acquire(&t, &[], &first, &pool, p, &mut m, None).unwrap();
        assert_eq!(a.status, TermStatus::Spent(Spent::Expansions));
        assert!(a.program.is_none() && m.expansions == cut);
    }
    let mut m = Meter::new(1 << 40, full.work.used - 1);
    let a = acquire(&t, &[], &first, &pool, p, &mut m, None).unwrap();
    assert_eq!(a.status, TermStatus::Spent(Spent::Steps));
    assert!(m.work.used <= m.work.limit);
    let mut m = Meter::new(full.expansions, full.work.used);
    let a = acquire(&t, &[], &first, &pool, p, &mut m, None).unwrap();
    assert_eq!(a.status, TermStatus::Found);
}

#[test]
fn storage_is_bounded() {
    let t = task(false);
    let train = data(1, 12, |_, a, b, c| 7 * a + 11 * b + 13 * c);
    let mut p = plan(5, Keep::Distinct);
    p.max_terms = 50;
    let a = acquire(&t, &[], &train, &[], p, &mut meter(), None).unwrap();
    assert_eq!((a.status, a.queries[0].kept), (TermStatus::Full, 50));
    let mut p = plan(5, Keep::Every);
    p.max_bytes = 10_000;
    let a = acquire(&t, &[], &train, &[], p, &mut meter(), None).unwrap();
    assert_eq!(a.status, TermStatus::Full);
    assert!(a.queries[0].bytes < 10_000 + 400);
}

#[test]
fn exhaustion_and_cancellation_and_refusals() {
    let t = task(false);
    let train = data(1, 12, |_, a, b, c| a * 1000 + b * c);
    let a = acquire(
        &t,
        &[],
        &train,
        &[],
        plan(2, Keep::Distinct),
        &mut meter(),
        None,
    )
    .unwrap();
    assert_eq!(a.status, TermStatus::Exhausted);
    let stop = AtomicBool::new(true);
    let p = plan(6, Keep::Distinct);
    let a = acquire(&t, &[], &train, &[], p, &mut meter(), Some(&stop)).unwrap();
    assert_eq!(a.status, TermStatus::Cancelled);
    let mut odd = train.clone();
    odd[3].inputs.pop();
    let e = acquire(&t, &[], &odd, &[], p, &mut meter(), None).unwrap_err();
    assert_eq!(e, TermError::InputsDiffer);
    let mut bad = task(false);
    bad.vocabulary.ops.push(AluOp::Lt);
    let e = acquire(&bad, &[], &train, &[], p, &mut meter(), None).unwrap_err();
    assert!(matches!(e, TermError::Space(SpaceError::Unsupported(_))));
    // an operation that reads memory where programs may not
    let reads = promoted(true, |m, a, b| m[a as usize] + b);
    let e = acquire(&t, &[reads], &train, &[], p, &mut meter(), None).unwrap_err();
    assert!(matches!(e, TermError::Space(SpaceError::BadOperation(0))));
}

/// A program longer than an example's own step budget is never offered.
#[test]
fn step_budgets_bound_the_length() {
    let t = task(false);
    let mut train = data(1, 12, |_, a, b, c| a + b + c + c);
    train[5].budget = 2;
    let a = acquire(
        &t,
        &[],
        &train,
        &[],
        plan(4, Keep::Distinct),
        &mut meter(),
        None,
    )
    .unwrap();
    assert_eq!(a.status, TermStatus::Exhausted);
}

#[test]
fn lowering_shares_subterms_and_keeps_only_called_operations() {
    let t = task(false);
    let (unused, dbl) = (
        promoted(false, |_, a, b| a - b),
        promoted(false, |_, a, b| a + a + b),
    );
    let mut arena = Arena::default();
    let (x, y) = (arena.leaf(Term::Input(1)), arena.leaf(Term::Constant(1)));
    assert_eq!(lower(&t, &arena, &[], x).unwrap_err(), LowerError::Leaf);
    let s = arena.apply(Operator::Alu(AluOp::Add), &[x, y]);
    let c = arena.apply(Operator::Call(1), &[s, s]);
    let root = arena.apply(Operator::Alu(AluOp::Sub), &[c, s]);
    let p = lower(&t, &arena, &[unused, dbl.clone()], root).unwrap();
    assert_eq!((p.graph.nodes.len(), p.frame.data), (3, 6));
    assert_eq!(p.graph.operations, vec![dbl]);
    // 3(a+1) - (a+1)
    let e = example(&[(1, 4)], &[], 10, 8, 0);
    let ok = reproduces(&p.task(&t), &p.graph, &e, limits(), &mut Work::new(1000));
    assert_eq!(ok, Ok(true));
}

/// Two learners, acquired separately, merged; then a third composes what both found, and its own program is
/// promoted with its dependencies: identity, JSON and execution agree at every stage.
#[test]
fn promotion_merging_nesting_and_json() {
    let (f, g) = (
        promoted(false, |_, a, b| a + a + b),
        promoted(true, |m, a, b| m[a as usize] - b),
    );
    let (mut one, mut two) = (Library::new(), Library::new());
    let (fi, gi) = (one.insert(&f).unwrap(), two.insert(&g).unwrap());
    two.insert(&f).unwrap();
    one.merge(&two).unwrap();
    assert_eq!(one.len(), 2);
    let ops = [one.get(fi).unwrap(), one.get(gi).unwrap()];
    let t = task(true);
    let h = |m: &[i64], a: i64, b: i64, c: i64| 2 * (m[a as usize] - b) + c;
    let (train, held) = (data(5, 12, h), data(6, 40, h));
    let p = plan(3, Keep::Distinct);
    let a = acquire(&t, &ops, &train, &[], p, &mut meter(), None).unwrap();
    assert!(reproduces_all(&t, &a, &held));
    let l = a.program.unwrap();
    assert_eq!(l.graph.operations.len(), 2);
    let op = Operation {
        graph: l.graph.clone(),
        data: l.frame.data,
        constants: (l.frame.constants.iter())
            .map(|c| qlm_alu::Value::Int((*c).into()))
            .collect(),
        inputs: vec![Reg(1), Reg(2), Reg(3)],
        outputs: vec![Reg(0)],
        steps: StepBound {
            base: 40,
            per_unit: 0,
            max: 400,
        },
        memory: Memory::ReadOnly,
    };
    let top = one.insert(&op).unwrap();
    assert_eq!((one.len(), top), (3, id(&op).unwrap()));
    // through JSON and back: the same library, and a program of one call reproduces the answers
    let doc = serde_json::json!({"capabilities": json::capabilities_json(&one).unwrap()});
    let back = json::capabilities(&doc).unwrap();
    assert_eq!(back.len(), 3);
    let reloaded = back.get(top).unwrap();
    let a = acquire(
        &t,
        &[reloaded],
        &train,
        &[],
        plan(1, Keep::Distinct),
        &mut meter(),
        None,
    )
    .unwrap();
    assert!(reproduces_all(&t, &a, &held));
}

/// The result does not depend on the call cache, only the physical work does.
#[test]
fn the_call_cache_changes_nothing() {
    let g = promoted(true, |m, a, b| m[a as usize] - b);
    let f = promoted(false, |_, a, b| a + a + b);
    let t = task(true);
    let train = data(5, 12, |m, a, b, c| 2 * (m[a as usize] - b) + c);
    let run = |slots| {
        let mut p = plan(3, Keep::Distinct);
        p.call_slots = slots;
        let mut m = meter();
        let a = acquire(&t, &[f.clone(), g.clone()], &train, &[], p, &mut m, None).unwrap();
        (a.program, m, a.queries[0].calls)
    };
    let (none, some, tiny) = (run(0), run(1 << 12), run(1));
    assert!(none.0 == some.0 && none.1 == some.1 && none.0 == tiny.0 && none.1 == tiny.1);
    assert!(none.2.hits == 0 && some.2.hits > 0);
}

#[test]
fn request_and_result() {
    let train = data(1, 12, |_, a, b, c| a + b + c + c);
    let ex: Vec<_> = (train.iter())
        .map(|e| serde_json::json!({"inputs": e.inputs, "memory": e.memory, "output": e.output, "budget": e.budget, "size": e.size}))
        .collect();
    let mut r = serde_json::json!({
        "frame": {"data": 4, "constants": [0, 1]}, "ops": ["ADD", "SUB"], "read": false, "output": 0,
        "initial": ex[..4], "pool": ex,
        "plan": {"max_nodes": 3, "max_expansions_per_query": 1_000_000, "max_steps_per_query": 1_000_000_000, "max_rounds": 10,
                 "result_bits": 1024, "work_bits": 2048, "order": "halt_first"},
        "terms": {"max_applications": 3, "keep": "distinct", "max_terms": 10_000, "max_bytes": 1_000_000}});
    let q = json::parse_request(&r).unwrap();
    let (p, mut m) = q.terms.unwrap();
    let a = acquire(&q.task, &q.operations, &q.initial, &q.pool, p, &mut m, None).unwrap();
    let out = json::term_result_json(&a, &m, 0.1).unwrap();
    assert_eq!(out["found"], serde_json::json!(true));
    let nodes = json::parse_nodes(&out["program"]["nodes"]).unwrap();
    assert_eq!(nodes, a.program.unwrap().graph.nodes);
    for (k, bad) in [
        ("keep", serde_json::json!("some")),
        ("max_terms", serde_json::json!(0)),
        ("extra", serde_json::json!(1)),
    ] {
        let mut b = r.clone();
        b["terms"][k] = bad;
        assert!(json::parse_request(&b).is_err(), "{k}");
    }
    r["terms"].as_object_mut().unwrap().remove("max_bytes");
    assert!(json::parse_request(&r).is_err());
}
