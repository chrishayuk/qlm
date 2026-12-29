//! Checked execution (`qlm_program::exec::call_checked`): every call held to its contract, nested calls to the
//! contract their caller names, limits in force, the two costs, and remembered results that respect every limit.

mod ops;

use ops::{apply, call, int, quot_mod, then, STEPS};
use qlm_alu::{Alu, AluOp, BigInt, Limits as AluLimits, Value};
use qlm_program::capability::id;
use qlm_program::contract::{
    Contract, ContractId, Contracts, Input, Limit, Limits, Malformed, Outcome, Plan, Type,
};
use qlm_program::exec::{self, call_checked, ExecError, Receipt, Remembered, Work};
use qlm_program::graph::{Memory, Next, Operation, ProgramGraph};
use qlm_program::store::Reg;

const LIMITS: Limits = Limits {
    total_steps: 1000,
    result_bits: 256,
    work_bits: 1024,
    store_bits: 4096,
};

/// `(r0, r1) -> (r2, r3)`: `calls` calls of `quot_mod` on its own arguments, the last one's results kept.
fn host(calls: usize) -> Operation {
    let nodes = (0..calls)
        .map(|i| {
            let next = if i + 1 == calls {
                Next::Halt
            } else {
                Next::Node(i + 1)
            };
            then(call(0, &[2, 3], &[0, 1], None), next)
        })
        .collect();
    Operation {
        graph: ProgramGraph {
            nodes,
            operations: vec![quot_mod()],
        },
        data: 4,
        constants: vec![],
        inputs: vec![Reg(0), Reg(1)],
        outputs: vec![Reg(2), Reg(3)],
        steps: STEPS,
        memory: Memory::None,
    }
}

/// `(r0, r1) -> r2 = (r0 < r1)`: a truth value, not an integer.
fn less() -> Operation {
    Operation {
        graph: ProgramGraph::new(vec![then(apply(AluOp::Lt, 2, 0, 1), Next::Halt)]),
        data: 3,
        constants: vec![],
        inputs: vec![Reg(0), Reg(1)],
        outputs: vec![Reg(2)],
        steps: STEPS,
        memory: Memory::None,
    }
}

fn contract(
    op: &Operation,
    boxes: &[(i64, i64)],
    limits: Limits,
    calls: &[ContractId],
) -> Contract {
    Contract {
        program: id(op).unwrap(),
        inputs: (boxes.iter())
            .map(|&(min, max)| Input {
                kind: Type::Integer,
                min: BigInt::from(min),
                max: BigInt::from(max),
            })
            .collect(),
        outputs: vec![Type::Integer; op.outputs.len()],
        limits,
        calls: (op
            .graph
            .operations
            .iter()
            .map(|o| id(o).unwrap())
            .zip(calls.iter().copied()))
        .collect(),
    }
}

/// The plan of `op` under `boxes`, its `quot_mod` (if it calls it) under `inner`.
fn plan(
    op: &Operation,
    boxes: &[(i64, i64)],
    limits: Limits,
    inner: Option<(&[(i64, i64)], Limits)>,
) -> Plan {
    let mut all = Contracts::new();
    let calls: Vec<ContractId> = (inner.iter())
        .map(|(b, l)| all.insert(contract(&quot_mod(), b, *l, &[])).unwrap())
        .collect();
    let top = all.insert(contract(op, boxes, limits, &calls)).unwrap();
    Plan::new(&all, top, op).unwrap()
}

/// The unchecked executor under the same limits: the results and the steps used.
fn unchecked(op: &Operation, args: &[Value]) -> (Result<Vec<Value>, ExecError>, u64) {
    let alu = Alu::new(AluLimits::bounded(LIMITS.result_bits, LIMITS.work_bits));
    let mut work = Work::new(LIMITS.total_steps);
    let r = exec::call(op, args, &alu, LIMITS.store_bits, None, &mut work);
    (r, work.used)
}

const WIDE: [(i64, i64); 2] = [(-100, 100), (1, 100)];

#[test]
fn inside_its_contract_a_call_is_the_unchecked_call_with_a_receipt() {
    let (q, h) = (quot_mod(), host(1));
    let (pq, ph) = (
        plan(&q, &WIDE, LIMITS, None),
        plan(&h, &WIDE, LIMITS, Some((&WIDE[..], LIMITS))),
    );
    for a in [-100, -17, 0, 1, 17, 100] {
        for b in [1, 2, 5, 100] {
            for (op, p) in [(&q, &pq), (&h, &ph)] {
                let args = [int(a), int(b)];
                let (want, steps) = unchecked(op, &args);
                let (mut memory, mut work) = (Remembered::new(0), Work::new(LIMITS.total_steps));
                let r = call_checked(op, p, &args, &mut memory, &mut work);
                let expected = Receipt {
                    program: id(op).unwrap(),
                    contract: p.id,
                    args: args.to_vec(),
                    outcome: Outcome::Success(want.unwrap()),
                    path: vec![],
                    limits: LIMITS,
                    logical_steps: steps,
                    executed_steps: steps,
                    remembered: false,
                };
                assert_eq!(r, expected);
                assert_eq!(
                    (work.used, memory.executed, memory.len()),
                    (steps, steps, 0)
                );
            }
        }
    }
}

#[test]
fn a_call_outside_its_contract_runs_nothing() {
    let q = quot_mod();
    let p = plan(&q, &[(0, 200), (1, 200)], LIMITS, None);
    let call = |args: &[Value]| {
        let (mut memory, mut work) = (Remembered::new(8), Work::new(LIMITS.total_steps));
        let r = call_checked(&q, &p, args, &mut memory, &mut work);
        assert_eq!(
            (r.logical_steps, r.executed_steps, work.used, memory.len()),
            (0, 0, 0, 0),
            "{args:?}"
        );
        assert!(r.path.is_empty() && !r.remembered);
        r.outcome
    };
    // just outside each bound; quotient by zero is kept out by the bounds, and never reaches the ALU
    assert_eq!(
        call(&[int(-1), int(1)]),
        Outcome::OutsideDomain { argument: 0 }
    );
    assert_eq!(
        call(&[int(201), int(1)]),
        Outcome::OutsideDomain { argument: 0 }
    );
    assert_eq!(
        call(&[int(0), int(0)]),
        Outcome::OutsideDomain { argument: 1 }
    );
    assert_eq!(
        call(&[int(0), int(201)]),
        Outcome::OutsideDomain { argument: 1 }
    );
    assert_eq!(
        call(&[int(1), Value::Bool(true)]),
        Outcome::Malformed(Malformed::NotInteger { argument: 1 })
    );
    assert_eq!(
        call(&[int(1)]),
        Outcome::Malformed(Malformed::Arity {
            expected: 2,
            given: 1
        })
    );
    // just inside
    for (a, b) in [(0, 1), (200, 200)] {
        let (mut memory, mut work) = (Remembered::new(8), Work::new(LIMITS.total_steps));
        let r = call_checked(&q, &p, &[int(a), int(b)], &mut memory, &mut work);
        assert_eq!(r.outcome.name(), "success");
    }
    // the unchecked executor does run the same program on the same arguments: only the contract refuses it
    assert!(unchecked(&q, &[int(201), int(1)]).0.is_ok());
    // a plan made for another operation is refused, not run
    let (mut memory, mut work) = (Remembered::new(8), Work::new(LIMITS.total_steps));
    let r = call_checked(
        &less(),
        &plan(&host(1), &WIDE, LIMITS, Some((&WIDE[..], LIMITS))),
        &[int(1), int(2)],
        &mut memory,
        &mut work,
    );
    assert_eq!(
        (r.outcome, work.used),
        (Outcome::Failed(ExecError::Operation), 0)
    );
}

#[test]
fn a_nested_call_is_held_to_the_contract_its_caller_names() {
    let h = host(1);
    // the host accepts -100..=100, but holds its `quot_mod` to 0..=9 by 1..=9
    let narrow: [(i64, i64); 2] = [(0, 9), (1, 9)];
    let p = plan(&h, &WIDE, LIMITS, Some((&narrow[..], LIMITS)));
    let inner = p.nested[0].id;
    let call = |a: i64, b: i64| {
        let (mut memory, mut work) = (Remembered::new(8), Work::new(LIMITS.total_steps));
        let r = call_checked(&h, &p, &[int(a), int(b)], &mut memory, &mut work);
        (r, memory.len())
    };
    let (ok, kept) = call(9, 9);
    assert_eq!(ok.outcome, Outcome::Success(vec![int(1), int(0)]));
    assert_eq!(kept, 2); // the nested call and the call itself
                         // inside the host's box, outside the nested contract's: no value, the path to the nested call, and the
                         // nested call ran nothing (the host's own call action was counted before it was refused)
    for (a, b, argument) in [(10, 9, 0), (-1, 9, 0), (9, 10, 1)] {
        let (r, kept) = call(a, b);
        assert_eq!(r.outcome, Outcome::OutsideDomain { argument }, "{a} {b}");
        assert_eq!((r.path.as_slice(), kept), (&[0usize][..], 0));
        assert_eq!(r.logical_steps, 2);
        assert_eq!(r.outcome.values(), None);
    }
    // the same refusal as an execution error names the contract that refused
    let e = ExecError::Call {
        node: 0,
        error: Box::new(ExecError::OutsideDomain {
            contract: inner,
            argument: 0,
        }),
    };
    assert_eq!(
        (Outcome::of_error(&e), Outcome::path(&e)),
        (Outcome::OutsideDomain { argument: 0 }, vec![0])
    );
    // a contract set that does not name the nested program's contract gives no plan at all
    let mut all = Contracts::new();
    let top = all.insert(contract(&h, &WIDE, LIMITS, &[])).unwrap();
    assert!(Plan::new(&all, top, &h).is_err());
}

#[test]
fn a_result_of_the_wrong_type_is_a_failure() {
    let l = less();
    let p = plan(&l, &WIDE, LIMITS, None);
    let (mut memory, mut work) = (Remembered::new(8), Work::new(LIMITS.total_steps));
    let r = call_checked(&l, &p, &[int(1), int(2)], &mut memory, &mut work);
    assert_eq!(
        r.outcome,
        Outcome::Failed(ExecError::ResultType {
            contract: p.id,
            output: 0
        })
    );
    assert_eq!((memory.len(), r.logical_steps), (0, 1));
}

#[test]
fn limits_in_force_are_the_smaller_of_the_contracts_and_the_callers() {
    let (q, h) = (quot_mod(), host(1));
    let args = [int(17), int(5)];
    let steps = unchecked(&h, &args).1;
    let inner_steps = unchecked(&q, &args).1;
    let with = |f: &dyn Fn(&mut Limits)| {
        let mut l = LIMITS;
        f(&mut l);
        l
    };
    let run = |outer: Limits, inner: Limits, budget: u64| {
        let p = plan(&h, &WIDE, outer, Some((&WIDE[..], inner)));
        let (mut memory, mut work) = (Remembered::new(8), Work::new(budget));
        let r = call_checked(&h, &p, &args, &mut memory, &mut work);
        (r, work.used)
    };
    let (r, used) = run(LIMITS, LIMITS, 1000);
    assert_eq!((r.outcome.name(), used), ("success", steps));
    // the contract's own total_steps, although the caller has more: spent up to the contract's and no further
    let (r, used) = run(with(&|l| l.total_steps = steps - 1), LIMITS, 1000);
    assert_eq!(
        (r.outcome, used),
        (Outcome::Exhausted(Limit::TotalSteps), steps - 1)
    );
    assert_eq!(
        (r.limits.total_steps, r.logical_steps),
        (steps - 1, steps - 1)
    );
    // the caller's remaining budget, although the contract allows more
    let (r, used) = run(LIMITS, LIMITS, steps - 1);
    assert_eq!(
        (r.outcome, used, r.limits.total_steps),
        (Outcome::Exhausted(Limit::TotalSteps), steps - 1, steps - 1)
    );
    assert_eq!(run(LIMITS, LIMITS, steps).0.outcome.name(), "success");
    // the nested contract's total_steps
    let (r, _) = run(LIMITS, with(&|l| l.total_steps = inner_steps - 1), 1000);
    assert_eq!(r.outcome, Outcome::Exhausted(Limit::TotalSteps));
    assert_eq!(
        run(LIMITS, with(&|l| l.total_steps = inner_steps), 1000)
            .0
            .outcome
            .name(),
        "success"
    );
    // bit limits: the nested contract's own, and the caller's passed down to a nested call that declares more
    for tight in [
        with(&|l| l.result_bits = 1),
        with(&|l| l.work_bits = 1),
        with(&|l| l.store_bits = 1),
    ] {
        let nested = run(LIMITS, tight, 1000).0;
        let passed = run(tight, LIMITS, 1000).0;
        assert!(
            matches!(nested.outcome, Outcome::Exhausted(l) if l != Limit::TotalSteps),
            "{nested:?}"
        );
        assert!(
            matches!(passed.outcome, Outcome::Exhausted(l) if l != Limit::TotalSteps),
            "{passed:?}"
        );
        assert_eq!(nested.path, vec![0]);
    }
}

#[test]
fn remembered_results_cost_the_same_and_respect_the_budget() {
    let q = quot_mod();
    let p = plan(&q, &WIDE, LIMITS, None);
    let args = [int(17), int(5)];
    let steps = unchecked(&q, &args).1;
    assert!(steps > 1);
    // remembered or not, the logical cost and the budget left are the same; only what is executed differs
    for capacity in [0, 8] {
        let (mut memory, mut work) = (Remembered::new(capacity), Work::new(1000));
        let first = call_checked(&q, &p, &args, &mut memory, &mut work);
        let second = call_checked(&q, &p, &args, &mut memory, &mut work);
        assert_eq!(first.outcome, second.outcome);
        assert_eq!(
            (first.logical_steps, second.logical_steps, work.used),
            (steps, steps, 2 * steps)
        );
        let reused = capacity > 0;
        assert_eq!(
            (second.remembered, second.executed_steps),
            (reused, if reused { 0 } else { steps })
        );
        assert_eq!(
            (memory.executed, memory.reused),
            (if reused { steps } else { 2 * steps }, u64::from(reused))
        );
    }
    // two calls whose steps fit the budget only if the first were free: the second is exhausted, the first
    // remembered or not, and the budget is spent
    for capacity in [0, 8] {
        let (mut memory, mut work) = (Remembered::new(capacity), Work::new(2 * steps - 1));
        assert_eq!(
            call_checked(&q, &p, &args, &mut memory, &mut work)
                .outcome
                .name(),
            "success"
        );
        let second = call_checked(&q, &p, &args, &mut memory, &mut work);
        assert_eq!(
            second.outcome,
            Outcome::Exhausted(Limit::TotalSteps),
            "capacity {capacity}"
        );
        assert_eq!((second.remembered, work.used), (false, 2 * steps - 1));
    }
    // an exhausted call is not remembered: repeated with a larger budget it succeeds
    let (mut memory, mut work) = (Remembered::new(8), Work::new(steps - 1));
    assert_eq!(
        call_checked(&q, &p, &args, &mut memory, &mut work).outcome,
        Outcome::Exhausted(Limit::TotalSteps)
    );
    assert!(memory.is_empty());
    let mut work = Work::new(steps);
    let again = call_checked(&q, &p, &args, &mut memory, &mut work);
    assert_eq!(
        (again.outcome.name(), again.remembered, memory.len()),
        ("success", false, 1)
    );
    // a refusal is not remembered either
    let mut work = Work::new(1000);
    call_checked(&q, &p, &[int(1), int(0)], &mut memory, &mut work);
    assert_eq!(memory.len(), 1);
    // a result remembered under one contract is not an answer under a second one for the same program
    let other = plan(&q, &[(0, 100), (1, 100)], LIMITS, None);
    assert_ne!(other.id, p.id);
    let r = call_checked(&q, &other, &args, &mut memory, &mut work);
    assert_eq!(
        (r.remembered, r.executed_steps, memory.len()),
        (false, steps, 2)
    );
}

#[test]
fn a_repeated_nested_call_is_reused_within_one_call() {
    let h = host(3);
    let p = plan(&h, &WIDE, LIMITS, Some((&WIDE[..], LIMITS)));
    let args = [int(17), int(5)];
    let (want, steps) = unchecked(&h, &args);
    let inner = unchecked(&quot_mod(), &args).1;
    let (mut memory, mut work) = (Remembered::new(8), Work::new(1000));
    let r = call_checked(&h, &p, &args, &mut memory, &mut work);
    assert_eq!(r.outcome, Outcome::Success(want.unwrap()));
    // the logical cost is the unchecked cost; two of the three nested executions were not made
    assert_eq!(
        (r.logical_steps, r.executed_steps),
        (steps, steps - 2 * inner)
    );
    assert_eq!((work.used, memory.reused, r.remembered), (steps, 2, false));
    // with a budget one short of the logical cost, reuse does not let it through
    let (mut memory, mut work) = (Remembered::new(8), Work::new(steps - 1));
    let r = call_checked(&h, &p, &args, &mut memory, &mut work);
    assert_eq!(r.outcome, Outcome::Exhausted(Limit::TotalSteps));
}

#[test]
fn a_result_remembered_under_looser_limits_is_run_again_under_stricter_ones() {
    let (h, q) = (host(1), quot_mod());
    let args = [int(17), int(5)];
    let inner = unchecked(&q, &args).1;
    let tight = Limits {
        result_bits: 64,
        ..LIMITS
    };
    // two contracts for the host that name the SAME nested contract and pass down different limits
    let mut all = Contracts::new();
    let nested = all.insert(contract(&q, &WIDE, LIMITS, &[])).unwrap();
    let loose_id = all.insert(contract(&h, &WIDE, LIMITS, &[nested])).unwrap();
    let tight_id = all.insert(contract(&h, &WIDE, tight, &[nested])).unwrap();
    let (loose, strict) = (
        Plan::new(&all, loose_id, &h).unwrap(),
        Plan::new(&all, tight_id, &h).unwrap(),
    );
    assert_eq!(loose.nested[0].id, strict.nested[0].id);
    let run = |first: &Plan, second: &Plan| {
        let (mut memory, mut work) = (Remembered::new(8), Work::new(1000));
        let a = call_checked(&h, first, &args, &mut memory, &mut work);
        let b = call_checked(&h, second, &args, &mut memory, &mut work);
        assert_eq!((a.outcome.name(), b.outcome.name()), ("success", "success"));
        assert_eq!(a.logical_steps, b.logical_steps);
        b.logical_steps - b.executed_steps
    };
    // remembered under 256 result bits, asked for under 64: the nested call is run again
    assert_eq!(run(&loose, &strict), 0);
    // remembered under 64, asked for under 256: reused
    assert_eq!(run(&strict, &loose), inner);
}

#[test]
fn a_foreign_or_mutated_plan_refuses_before_a_remembered_call() {
    let original = host(1);
    let mut other = host(2);
    other.outputs.swap(0, 1);
    let p = plan(&original, &WIDE, LIMITS, Some((&WIDE[..], LIMITS)));
    let args = [int(17), int(5)];
    let mut work = Work::new(1000);
    let mut memory = Remembered::new(8);
    let warm = call_checked(&original, &p, &args, &mut memory, &mut work);
    assert!(matches!(warm.outcome, Outcome::Success(_)));
    assert_eq!(unchecked(&other, &args).0.unwrap(), [int(2), int(3)]);
    assert_eq!(warm.outcome, Outcome::Success(vec![int(3), int(2)]));
    let mut changed = p.clone();
    changed.nested[0].contract.inputs[0].max = 0.into();
    let mut missing = p.clone();
    missing.nested.clear();
    let mut stale = p.clone();
    stale.contract.limits.total_steps = 0;
    let before = (memory.len(), memory.reused, work.used);
    for (op, plan) in [
        (&other, &p),
        (&original, &changed),
        (&original, &missing),
        (&original, &stale),
    ] {
        let got = call_checked(op, plan, &args, &mut memory, &mut work);
        assert_eq!(got.outcome, Outcome::Failed(ExecError::Operation));
        assert_eq!(
            (got.logical_steps, got.executed_steps, got.remembered),
            (0, 0, false)
        );
        assert_eq!((memory.len(), memory.reused, work.used), before);
    }
    let repeat = call_checked(&original, &p, &args, &mut memory, &mut work);
    assert_eq!(repeat.outcome, warm.outcome);
    assert!(repeat.remembered);
}

#[test]
fn remembered_work_is_bound_to_the_actual_frame_at_every_depth() {
    let mut padded = quot_mod();
    padded.constants = vec![int(987654321); 200];
    let mut outer = host(1);
    outer.graph.operations[0] = padded.clone();
    let args = [int(17), int(5)];
    for (compact, raw, inner, capacity) in [
        (quot_mod(), padded, None, 8),
        (host(1), outer.clone(), Some((&WIDE[..], LIMITS)), 1),
        (host(1), outer, Some((&WIDE[..], LIMITS)), 8),
    ] {
        let p = plan(&compact, &WIDE, LIMITS, inner);
        assert_eq!(p, plan(&raw, &WIDE, LIMITS, inner));
        assert!(p.matches(&raw));
        use qlm_program::capability::{canonical, execution_id};
        assert_ne!(execution_id(&compact), execution_id(&raw));
        assert_eq!(execution_id(&canonical(&raw).unwrap()), id(&raw));
        let call = |op, mut_memory: &mut Remembered| {
            call_checked(op, &p, &args, mut_memory, &mut Work::new(1000))
        };
        let cold = call(&raw, &mut Remembered::new(0));
        assert_eq!(cold.outcome, Outcome::Exhausted(Limit::StoreBits));
        let mut m = Remembered::new(capacity);
        let good = call(&compact, &mut m);
        assert_eq!(good.outcome, Outcome::Success(vec![int(3), int(2)]));
        let hit = call(&raw, &mut m);
        assert_eq!(cold, hit);
        assert_eq!(m.reused, 0);
        let again = call(&compact, &mut m);
        assert_eq!(again.outcome, good.outcome);
        assert_eq!(again.logical_steps, good.logical_steps);
        assert!(again.executed_steps < good.executed_steps);
        let limits = Limits {
            store_bits: 32768,
            ..LIMITS
        };
        let more = plan(&raw, &WIDE, limits, inner.map(|(b, _)| (b, limits)));
        assert_eq!(
            call_checked(&raw, &more, &args, &mut m, &mut Work::new(1000)).outcome,
            good.outcome
        );
    }
}

#[test]
fn distinct_call_slots_can_share_a_contract_and_a_result() {
    let mut op = host(2);
    op.graph.operations.push(quot_mod());
    op.graph.nodes[1].action = call(1, &[2, 3], &[0, 1], None);
    let p = plan(&op, &WIDE, LIMITS, Some((&WIDE[..], LIMITS)));
    assert_eq!((p.nested.len(), p.contract.calls.len()), (2, 1));
    let mut m = Remembered::new(8);
    for executed in [6, 0] {
        let r = call_checked(&op, &p, &[int(17), int(5)], &mut m, &mut Work::new(1000));
        assert_eq!(r.outcome, Outcome::Success(vec![int(3), int(2)]));
        assert_eq!((r.logical_steps, r.executed_steps), (8, executed));
    }
}
