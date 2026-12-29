//! The same exact program and machine, with demand reads in place of a Store.
mod ops;
use ops::{alu, count, find, get, int, read, then};
use qlm_alu::{NodeId, Value};
use qlm_program::step::{replay_with_read, StepError};
use qlm_program::store::{Address, StoreError};
use qlm_program::{
    exec::{call_traced, caller_memory, BitLimits, ExecError, Failure, Projection, Work},
    graph::{Memory, Next, StepBound},
};

const VIEW: Projection = Projection {
    limits: BitLimits {
        result_bits: 1024,
        work_bits: 4096,
        store_bits: 65536,
    },
    trace_bits: 65536,
};

#[test]
fn exact_traces_include_the_same_reads_branches_and_halt() {
    let mut cases = 0;
    for mask in 0..32 {
        let cells: Vec<_> = (0..5).map(|i| int((mask >> i) & 1)).collect();
        let owner = caller_memory(&cells, None, VIEW.limits.store_bits).unwrap();
        for op in [find(Memory::ReadOnly), count(Memory::ReadOnly)] {
            for n in 0..=6 {
                for target in 0..=2 {
                    let args = [int(target), int(n)];
                    let mut original = Work::new(1000);
                    let mut projected = Work::new(1000);
                    let expected = call_traced(
                        &op,
                        &args,
                        &alu(),
                        VIEW.limits.store_bits,
                        VIEW.trace_bits,
                        Some(&owner),
                        &mut original,
                    )
                    .unwrap();
                    let mut addresses = Vec::new();
                    let attempt = VIEW
                        .call(
                            &op,
                            &args,
                            &mut projected,
                            |addr| {
                                addresses.push(addr.clone());
                                owner.load(addr).ok().cloned()
                            },
                            &|| false,
                        )
                        .unwrap();
                    assert_eq!(
                        attempt.outcome,
                        expected.outcome.map_err(Failure::Execution)
                    );
                    assert_eq!(attempt.trace, expected.trace);
                    assert_eq!(original.used, projected.used);
                    let mut replayed = vec![];
                    let last = replay_with_read(
                        expected.initial.clone(),
                        alu(),
                        &attempt.trace,
                        |_, addr| {
                            replayed.push(addr.clone());
                            owner.load(addr).cloned()
                        },
                    )
                    .unwrap();
                    assert_eq!(last, expected.last);
                    assert_eq!(addresses, replayed);
                    if !addresses.is_empty() {
                        assert!(replay_with_read(
                            expected.initial,
                            alu(),
                            &attempt.trace,
                            |_, _| Ok(int(9))
                        )
                        .is_err());
                    }
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 1344);
}

#[test]
fn two_missing_addresses_retry_from_entry_with_no_register_injection() {
    let mut op = get(Memory::ReadOnly);
    op.graph.nodes = vec![
        then(read(1, 0), Next::Node(1)),
        then(read(1, 1), Next::Halt),
    ];
    let refs = [NodeId(12), NodeId(8), NodeId(3)];
    for budget in 0..=5 {
        let mut work = Work::new(budget);
        let mut probes = vec![];
        for stage in 0..=2 {
            let x = VIEW
                .call(
                    &op,
                    &[Value::Ref(refs[0])],
                    &mut work,
                    |a| {
                        probes.push(a.clone());
                        let index = refs.iter().position(|&r| *a == Address::Node(r)).unwrap();
                        (index < stage).then(|| Value::Ref(refs[index + 1]))
                    },
                    &|| false,
                )
                .unwrap();
            if x.outcome == Err(Failure::Execution(ExecError::Work)) {
                assert!(budget < 5);
                break;
            }
            if stage < 2 {
                assert_eq!(
                    x.outcome,
                    Err(Failure::Execution(ExecError::Step(StepError::Store(
                        StoreError::Unset {
                            address: Address::Node(refs[stage])
                        }
                    ))))
                );
            } else {
                assert_eq!(x.outcome, Ok(vec![Value::Ref(refs[2])]));
            }
        }
        assert_eq!(work.used, budget);
        let expected = [0, 0, 1, 0, 1].map(|i| Address::Node(refs[i]));
        assert_eq!(probes, &expected[..budget as usize]);
    }
}

#[test]
fn transported_values_and_final_halt_are_bounded() {
    let mut op = get(Memory::ReadOnly);
    let mut view = VIEW;
    view.limits.result_bits = 3;
    let run = |view: Projection, op: &_| {
        view.call(op, &[int(1)], &mut Work::new(1), |_| Some(int(8)), &|| {
            false
        })
        .unwrap()
    };
    let full = run(view, &op);
    assert_eq!(
        full.outcome,
        Err(Failure::ResultBits {
            output: 0,
            bits: 4,
            limit: 3
        })
    );
    view.limits.result_bits = 4;
    view.trace_bits = full.trace_bits;
    assert_eq!(run(view, &op).outcome, Ok(vec![int(8)]));
    for bits in [0, full.trace_bits - 1] {
        view.trace_bits = bits;
        let mut reads = 0;
        let mut work = Work::new(1);
        let x = view
            .call(
                &op,
                &[int(1)],
                &mut work,
                |_| {
                    reads += 1;
                    Some(int(8))
                },
                &|| false,
            )
            .unwrap();
        assert_eq!(
            x.outcome,
            Err(Failure::Execution(ExecError::Step(StepError::TraceFull {
                bits
            })))
        );
        assert_eq!((reads, work.used), (1, 1));
        assert_eq!(x.trace.len(), usize::from(bits != 0));
    }
    op.steps = StepBound {
        base: 1,
        per_unit: 0,
        max: 1,
    };
    assert_eq!(
        run(VIEW, &op).outcome,
        Err(Failure::Execution(ExecError::Step(
            StepError::BudgetExhausted { steps: 1 }
        )))
    );
}

#[test]
fn refusal_before_read_and_cancellation_between_instructions() {
    let mut op = get(Memory::ReadOnly);
    let mut work = Work::new(10);
    let mut reject = |view: Projection, op: &_, args: &[_]| {
        assert!(view
            .call(
                op,
                args,
                &mut work,
                |_| panic!("read before admission"),
                &|| false
            )
            .is_err());
    };
    reject(VIEW, &get(Memory::Window), &[int(1)]);
    reject(VIEW, &get(Memory::None), &[int(1)]);
    reject(VIEW, &op, &[]);
    let mut tiny = VIEW;
    tiny.limits.store_bits = 1;
    reject(tiny, &op, &[int(1)]);
    op.graph.operations.push(get(Memory::ReadOnly));
    reject(VIEW, &op, &[int(1)]);
    op.graph.operations.clear();
    op.data = usize::MAX;
    reject(VIEW, &op, &[int(1)]);
    assert_eq!(work.used, 0);
    let polls = std::cell::Cell::new(0);
    let op = count(Memory::ReadOnly);
    for cut in 0..2 {
        polls.set(0);
        let x = VIEW
            .call(
                &op,
                &[int(1), int(2)],
                &mut work,
                |_| panic!("late read"),
                &|| {
                    let i = polls.get();
                    polls.set(i + 1);
                    i == cut
                },
            )
            .unwrap();
        assert_eq!(x.outcome, Err(Failure::Cancelled));
        assert_eq!(x.trace.len(), cut);
    }
    assert_eq!(work.used, 1);
}

#[test]
fn cancellation_during_the_final_load_produces_neither_result_nor_wait() {
    for payload in [None, Some(int(1))] {
        let cancelled = std::cell::Cell::new(false);
        let mut work = Work::new(1);
        let x = VIEW
            .call(
                &get(Memory::ReadOnly),
                &[int(1)],
                &mut work,
                |_| {
                    cancelled.set(true);
                    payload.clone()
                },
                &|| cancelled.get(),
            )
            .unwrap();
        assert_eq!(x.outcome, Err(Failure::Cancelled));
        assert_eq!(work.used, 1);
        assert_eq!(x.trace[0].error.is_none(), payload.is_some());
    }
}

#[test]
fn replay_requires_a_new_record_and_a_representable_successor_index() {
    let op = get(Memory::ReadOnly);
    let owner = caller_memory(&[int(5)], None, VIEW.limits.store_bits).unwrap();
    let t = call_traced(
        &op,
        &[int(0)],
        &alu(),
        VIEW.limits.store_bits,
        VIEW.trace_bits,
        Some(&owner),
        &mut Work::new(1),
    )
    .unwrap();
    let replay_both = |indices: &[u64], ok: bool| {
        let records = indices
            .iter()
            .enumerate()
            .map(|(i, &index)| {
                let mut rec = t.trace[i.min(1)].clone();
                rec.index = index;
                rec
            })
            .collect::<Vec<_>>();
        assert_eq!(
            qlm_program::step::replay(t.initial.clone(), alu(), &records).is_ok(),
            ok
        );
        assert_eq!(
            replay_with_read(t.initial.clone(), alu(), &records, |_, addr| owner
                .load(addr)
                .cloned())
            .is_ok(),
            ok
        );
    };
    replay_both(&[0, 1], true);
    replay_both(&[1, 2], true);
    replay_both(&[0, 1, 1], false);
    replay_both(&[1, 2, 3], false);
    replay_both(&[u64::MAX, 0], false);
    replay_both(&[u64::MAX - 1, u64::MAX], false);
    replay_both(&[u64::MAX - 2, u64::MAX - 1], true);
}

#[test]
fn exact_setup_refusals_include_unwritten_registers_and_typed_arguments() {
    let op = count(Memory::ReadOnly);
    let owner = caller_memory(&[int(1)], None, VIEW.limits.store_bits).unwrap();
    for first in [int(0), int(1234), Value::Bool(true), Value::Ref(NodeId(0))] {
        let args = [first, int(0)];
        for bits in 0..=80 {
            let mut view = VIEW;
            view.limits.store_bits = bits;
            let mut a = Work::new(10);
            let mut b = Work::new(10);
            let expected = call_traced(
                &op,
                &args,
                &alu(),
                bits,
                view.trace_bits,
                Some(&owner),
                &mut a,
            );
            let actual = view.call(
                &op,
                &args,
                &mut b,
                |addr| owner.load(addr).ok().cloned(),
                &|| false,
            );
            assert_eq!(expected.err(), actual.err());
            assert_eq!(a.used, b.used);
        }
    }
}

#[test]
fn flat_value_projection_shares_the_traversal_boundaries() {
    let op = ops::quot_mod();
    for x in [-17, 0, 1, 27] {
        for y in [-3, 0, 2] {
            for budget in 0..=4 {
                for traces in [1, 64, 512, 65536] {
                    let mut a = Work::new(budget);
                    let mut b = Work::new(budget);
                    let args = [int(x), int(y)];
                    let expected = call_traced(
                        &op,
                        &args,
                        &alu(),
                        VIEW.limits.store_bits,
                        traces,
                        None,
                        &mut a,
                    )
                    .unwrap();
                    let p = Projection {
                        trace_bits: traces,
                        ..VIEW
                    };
                    let got = p.call_pure(&op, &args, &mut b, &|| false).unwrap();
                    assert_eq!(a.used, b.used);
                    assert_eq!(got.trace, expected.trace);
                    assert_eq!(got.outcome, expected.outcome.map_err(Failure::Execution));
                }
            }
        }
    }
    let mut w = Work::new(5);
    assert!(matches!(
        VIEW.call_pure(&get(Memory::ReadOnly), &[int(0)], &mut w, &|| false),
        Err(ExecError::Operation)
    ));
    assert_eq!(w.used, 0);
    let at = std::cell::Cell::new(0);
    let x = VIEW
        .call_pure(&op, &[int(17), int(3)], &mut w, &|| {
            at.set(at.get() + 1);
            at.get() >= 2
        })
        .unwrap();
    assert_eq!(x.outcome, Err(Failure::Cancelled));
    assert_eq!(w.used, 1);
}
