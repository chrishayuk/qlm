use qlm_alu::{Alu, AluError, AluOp, Limits, NodeId, SymbolId, Value};
use qlm_program::step::{
    parse_instr, replay, snapshot, Budget, Instr, Machine, Operand, ParseLimits, StepError, Target,
};

/// Trace budget for tests that do not exercise it.
const TRACE: u64 = 1 << 40;
const PL: ParseLimits = ParseLimits {
    max_literal_chars: 64,
};
use qlm_program::store::{Address, Capacity, Location, Reg, Store, StoreError, Write};

const CAP: Capacity = Capacity {
    cells: 64,
    bits: 1 << 16,
};

fn r(i: usize) -> Operand {
    Operand::Reg(Reg(i))
}
fn lit(v: i64) -> Operand {
    Operand::Lit(Value::int(v))
}
fn machine(regs: Vec<i64>, steps: u64) -> Machine {
    let store = Store::new(regs.into_iter().map(Value::int).collect(), CAP).unwrap();
    Machine::new(
        store,
        Alu::new(Limits::bounded(4096, 8192)),
        Budget {
            steps,
            trace_bits: TRACE,
        },
    )
}

#[test]
fn each_instruction_does_exactly_what_it_says() {
    let mut m = machine(vec![0, 7, 3], 10);
    m.step(&Instr::Apply {
        op: AluOp::Add,
        dst: Reg(0),
        args: vec![r(1), r(2)],
    })
    .unwrap();
    assert_eq!(m.store().reg(Reg(0)), Ok(&Value::int(10)));
    m.step(&Instr::Write {
        target: Target::Mem(lit(5)),
        src: r(0),
    })
    .unwrap();
    assert_eq!(
        m.store().load(&Address::Index(5.into())),
        Ok(&Value::int(10))
    );
    m.step(&Instr::Write {
        target: Target::Reg(Reg(2)),
        src: lit(5),
    })
    .unwrap();
    m.step(&Instr::Read {
        dst: Reg(1),
        addr: r(2),
    })
    .unwrap();
    assert_eq!(m.store().reg(Reg(1)), Ok(&Value::int(10)));
    m.step(&Instr::Write {
        target: Target::Mem(Operand::Lit(Value::Ref(NodeId(3)))),
        src: Operand::Lit(Value::Bool(true)),
    })
    .unwrap();
    assert_eq!(
        m.store().load(&Address::Node(NodeId(3))),
        Ok(&Value::Bool(true))
    );
    m.step(&Instr::Halt).unwrap();
    assert!(m.halted());
    assert_eq!(m.step(&Instr::Halt), Err(StepError::Halted));
    assert_eq!(m.steps_used(), 6);
}

#[test]
fn every_kind_of_failure_leaves_the_store_unchanged() {
    let m = machine(vec![1, 0, 2], 100);
    let mut s = m.store().clone();
    s.protect(Reg(2)).unwrap();
    let mut m = Machine::new(
        s,
        Alu::new(Limits::bounded(64, 64)),
        Budget {
            steps: 100,
            trace_bits: TRACE,
        },
    );
    let before = m.store().clone();
    let failing = [
        (
            Instr::Apply {
                op: AluOp::Div,
                dst: Reg(0),
                args: vec![r(0), r(1)],
            },
            "division",
        ),
        (
            Instr::Apply {
                op: AluOp::Add,
                dst: Reg(0),
                args: vec![r(0), Operand::Lit(Value::Unknown(SymbolId(1)))],
            },
            "unknown",
        ),
        (
            Instr::Apply {
                op: AluOp::Add,
                dst: Reg(0),
                args: vec![r(0)],
            },
            "arity",
        ),
        (
            Instr::Apply {
                op: AluOp::Add,
                dst: Reg(2),
                args: vec![r(0), r(0)],
            },
            "read-only",
        ),
        (
            Instr::Apply {
                op: AluOp::Add,
                dst: Reg(9),
                args: vec![r(0), r(0)],
            },
            "no register",
        ),
        (
            Instr::Apply {
                op: AluOp::Mul,
                dst: Reg(0),
                args: vec![
                    Operand::Lit(Value::Int(qlm_alu::BigInt::from(1u8) << 60)),
                    Operand::Lit(Value::Int(qlm_alu::BigInt::from(1u8) << 60)),
                ],
            },
            "work",
        ),
        (
            Instr::Read {
                dst: Reg(0),
                addr: lit(4),
            },
            "unset",
        ),
        (
            Instr::Read {
                dst: Reg(0),
                addr: Operand::Lit(Value::Bool(true)),
            },
            "not an address",
        ),
        (
            Instr::Write {
                target: Target::Mem(Operand::Lit(Value::ratio(1, 2).unwrap())),
                src: r(0),
            },
            "not an address",
        ),
        (
            Instr::Write {
                target: Target::Reg(Reg(2)),
                src: r(0),
            },
            "read-only",
        ),
    ];
    for (i, kind) in &failing {
        assert!(m.step(i).is_err(), "{kind}: {i}");
        assert_eq!(m.store(), &before, "{kind}: store changed");
        assert!(m.trace().last().unwrap().writes.is_empty());
    }
    assert_eq!(m.steps_used(), failing.len() as u64);
    // The typed errors come through.
    assert!(matches!(
        m.trace()[0].error,
        Some(StepError::Alu(AluError::DivisionByZero { .. }))
    ));
    assert!(matches!(
        m.trace()[3].error,
        Some(StepError::Store(StoreError::ReadOnly { .. }))
    ));
}

#[test]
fn budget_counts_every_attempt_and_stops_before_reading() {
    let mut m = machine(vec![1, 0], 3);
    assert!(m
        .step(&Instr::Apply {
            op: AluOp::Div,
            dst: Reg(0),
            args: vec![r(0), r(1)]
        })
        .is_err());
    m.step(&Instr::Apply {
        op: AluOp::Add,
        dst: Reg(0),
        args: vec![r(0), r(0)],
    })
    .unwrap();
    m.step(&Instr::Apply {
        op: AluOp::Add,
        dst: Reg(0),
        args: vec![r(0), r(0)],
    })
    .unwrap();
    let before = m.store().clone();
    assert_eq!(
        m.step(&Instr::Apply {
            op: AluOp::Add,
            dst: Reg(0),
            args: vec![r(0), r(0)]
        }),
        Err(StepError::BudgetExhausted { steps: 3 })
    );
    assert_eq!(m.store(), &before);
    assert_eq!(m.trace().len(), 3);
}

/// A driver written HERE (in the test) decides which instruction runs next. The machine has no
/// control flow: this checks that a loop driven from outside computes exactly.
fn driven_factorial(n: i64) -> (Machine, Value) {
    let store = Store::new(
        vec![Value::int(1), Value::int(n), Value::int(0), Value::int(0)],
        Capacity {
            cells: 0,
            bits: 1 << 20,
        },
    )
    .unwrap();
    let mut m = Machine::new(
        store,
        Alu::new(Limits::bounded(1 << 16, 1 << 17)),
        Budget {
            steps: 10_000,
            trace_bits: TRACE,
        },
    );
    loop {
        m.step(&Instr::Apply {
            op: AluOp::Gt,
            dst: Reg(2),
            args: vec![r(1), lit(0)],
        })
        .unwrap();
        if m.store().reg(Reg(2)) != Ok(&Value::Bool(true)) {
            m.step(&Instr::Halt).unwrap();
            break;
        }
        m.step(&Instr::Apply {
            op: AluOp::Mul,
            dst: Reg(0),
            args: vec![r(0), r(1)],
        })
        .unwrap();
        m.step(&Instr::Apply {
            op: AluOp::Sub,
            dst: Reg(1),
            args: vec![r(1), lit(1)],
        })
        .unwrap();
    }
    let v = m.store().reg(Reg(0)).unwrap().clone();
    (m, v)
}

#[test]
fn externally_driven_loop_is_exact_and_deterministic() {
    let (m1, v) = driven_factorial(60);
    let mut f = qlm_alu::BigInt::from(1u8);
    for k in 1..=60u32 {
        f *= k;
    }
    assert_eq!(v, Value::Int(f));
    let (m2, _) = driven_factorial(60);
    let t1: Vec<String> = m1.trace().iter().map(|r| r.to_string()).collect();
    let t2: Vec<String> = m2.trace().iter().map(|r| r.to_string()).collect();
    assert_eq!(t1, t2);
    assert_eq!(snapshot(m1.store()), snapshot(m2.store()));
}

#[test]
fn replay_reproduces_and_detects_tampering() {
    let initial = Store::new(
        vec![Value::int(1), Value::int(12), Value::int(0), Value::int(0)],
        Capacity {
            cells: 0,
            bits: 1 << 20,
        },
    )
    .unwrap();
    let alu = Alu::new(Limits::bounded(1 << 16, 1 << 17));
    let (m, _) = driven_factorial(12);
    let fin = replay(initial.clone(), alu, m.trace()).unwrap();
    assert_eq!(snapshot(&fin), snapshot(m.store()));
    // Tamper with one recorded write: replay must report that step.
    let mut t = m.trace().to_vec();
    t[4].writes = vec![Write {
        to: Location::Reg(Reg(0)),
        value: Value::int(999),
    }];
    let err = replay(initial.clone(), alu, &t).unwrap_err();
    assert_eq!(err.index, 4);
    // A failed step is replayed as a failure too.
    let mut m2 = Machine::new(
        initial.clone(),
        alu,
        Budget {
            steps: 5,
            trace_bits: TRACE,
        },
    );
    let _ = m2.step(&Instr::Read {
        dst: Reg(0),
        addr: lit(3),
    });
    m2.step(&Instr::Halt).unwrap();
    assert!(replay(initial, alu, m2.trace()).is_ok());
}

/// A drained segment of a trace replays from the store at its first step (review F7b): indices
/// count from the segment's first record, and a gap or a tampered index is still a mismatch.
#[test]
fn replay_verifies_a_drained_segment() {
    let store = Store::new(
        vec![Value::int(1), Value::int(2), Value::int(0)],
        Capacity {
            cells: 0,
            bits: 1 << 16,
        },
    )
    .unwrap();
    let alu = Alu::new(Limits::bounded(1024, 4096));
    let mut m = Machine::new(
        store,
        alu,
        Budget {
            steps: 10,
            trace_bits: TRACE,
        },
    );
    let add = Instr::Apply {
        op: AluOp::Add,
        dst: Reg(2),
        args: vec![r(0), r(2)],
    };
    m.step(&add).unwrap();
    let first = m.take_trace();
    let mid = m.store().clone();
    m.step(&add).unwrap();
    m.step(&add).unwrap();
    let seg = m.take_trace();
    assert_eq!((first[0].index, seg[0].index), (0, 1));
    let fin = replay(mid.clone(), alu, &seg).unwrap();
    assert_eq!(snapshot(&fin), snapshot(m.store()));
    let mut gap = seg.clone();
    gap[1].index = 3;
    assert_eq!(replay(mid, alu, &gap).unwrap_err().index, 3);
}

#[test]
fn instruction_text_round_trips_and_rejects_non_canonical() {
    let instrs = vec![
        Instr::Halt,
        Instr::Read {
            dst: Reg(3),
            addr: r(1),
        },
        Instr::Read {
            dst: Reg(0),
            addr: Operand::Lit(Value::Ref(NodeId(9))),
        },
        Instr::Write {
            target: Target::Reg(Reg(2)),
            src: Operand::Lit(Value::ratio(-7, 3).unwrap()),
        },
        Instr::Write {
            target: Target::Mem(lit(12)),
            src: r(0),
        },
        Instr::Apply {
            op: AluOp::Mod,
            dst: Reg(2),
            args: vec![r(0), r(1)],
        },
        Instr::Apply {
            op: AluOp::Not,
            dst: Reg(4),
            args: vec![Operand::Lit(Value::Bool(false))],
        },
        Instr::Apply {
            op: AluOp::Eq,
            dst: Reg(1),
            args: vec![r(0), Operand::Lit(Value::Unknown(SymbolId(2)))],
        },
    ];
    for i in instrs {
        let t = i.to_string();
        assert_eq!(parse_instr(&t, PL), Ok(i), "{t}");
    }
    for bad in [
        "halt",
        "HALT ",
        "READ r01 r1",
        "READ r1 #4/2",
        "APPLY add r0 r1 r2",
        "APPLY FACT r0 r1",
        "WRITE [r1 r0",
        "WRITE r1  r0",
        "JUMP 3",
        "",
    ] {
        assert!(parse_instr(bad, PL).is_err(), "{bad:?}");
    }
}

#[test]
fn snapshot_is_canonical() {
    let mut s = Store::new(vec![Value::int(0), Value::int(1)], CAP).unwrap();
    s.protect(Reg(1)).unwrap();
    s.commit(&[
        Write {
            to: Location::Mem(Address::Index(5.into())),
            value: Value::int(2),
        },
        Write {
            to: Location::Mem(Address::Index((-1).into())),
            value: Value::Bool(true),
        },
        Write {
            to: Location::Mem(Address::Node(NodeId(2))),
            value: Value::ratio(1, 3).unwrap(),
        },
    ])
    .unwrap();
    assert_eq!(snapshot(&s), "r0=0 r1!=1\n[-1]=true\n[5]=2\n[@2]=1/3");
}

#[test]
fn trace_memory_is_bounded_and_refusal_changes_nothing() {
    let store = Store::new(vec![Value::int(1), Value::int(2)], CAP).unwrap();
    let add = Instr::Apply {
        op: AluOp::Add,
        dst: Reg(0),
        args: vec![r(0), r(1)],
    };
    // Each record of this step reads two small registers and writes one: measure one record.
    let mut probe = Machine::new(
        store.clone(),
        Alu::new(Limits::bounded(4096, 8192)),
        Budget {
            steps: 10,
            trace_bits: TRACE,
        },
    );
    probe.step(&add).unwrap();
    let one = probe.trace_bits_used();
    assert_eq!(
        one,
        qlm_program::step::record_bits(&probe.trace()[0].reads, &probe.trace()[0].writes)
    );
    // Room for exactly three records.
    let mut m = Machine::new(
        store,
        Alu::new(Limits::bounded(4096, 8192)),
        Budget {
            steps: 100,
            trace_bits: 3 * one + one / 2,
        },
    );
    for _ in 0..3 {
        m.step(&add).unwrap();
    }
    let before = m.store().clone();
    assert_eq!(
        m.step(&add),
        Err(StepError::TraceFull {
            bits: 3 * one + one / 2
        })
    );
    assert_eq!(m.store(), &before, "a refused step changes nothing");
    assert_eq!(m.steps_used(), 3, "a refused step uses no step budget");
    assert_eq!(m.trace().len(), 3);
    // Draining frees the space.
    let drained = m.take_trace();
    assert_eq!(drained.len(), 3);
    assert_eq!(m.trace_bits_used(), 0);
    m.step(&add).unwrap();
    assert_eq!(m.trace()[0].index, 3, "indices keep counting after a drain");
}
