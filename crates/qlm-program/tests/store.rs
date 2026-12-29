use qlm_alu::{NodeId, SymbolId, Value};
use qlm_program::store::{Address, Capacity, Location, Reg, Store, StoreError, Write};

const ROOMY: u64 = 1 << 20;

fn store(regs: Vec<Value>, cells: usize) -> Store {
    Store::new(regs, Capacity { cells, bits: ROOMY }).unwrap()
}

fn w_reg(r: usize, v: i64) -> Write {
    Write {
        to: Location::Reg(Reg(r)),
        value: Value::int(v),
    }
}
fn w_mem(a: i64, v: i64) -> Write {
    Write {
        to: Location::Mem(Address::Index(a.into())),
        value: Value::int(v),
    }
}

#[test]
fn register_count_is_configurable_and_initial_values_are_explicit() {
    for n in [0usize, 1, 3, 17] {
        let s = store((0..n as i64).map(Value::int).collect(), 0);
        assert_eq!(s.registers(), n);
        for i in 0..n {
            assert_eq!(s.reg(Reg(i)), Ok(&Value::int(i as i64)));
        }
        assert_eq!(
            s.reg(Reg(n)),
            Err(StoreError::NoRegister {
                reg: Reg(n),
                registers: n
            })
        );
    }
}

#[test]
fn read_only_registers_reject_writes_and_the_batch_is_atomic() {
    let mut s = store(vec![Value::int(0), Value::int(1), Value::int(5)], 4);
    s.protect(Reg(1)).unwrap();
    let before = s.clone();
    // A valid write followed by a write to a read-only register: nothing applies.
    let err = s.commit(&[w_reg(0, 9), w_mem(0, 7), w_reg(1, 2)]);
    assert_eq!(err, Err(StoreError::ReadOnly { reg: Reg(1) }));
    assert_eq!(s, before);
    // Nonexistent register: nothing applies.
    assert!(matches!(
        s.commit(&[w_reg(0, 9), w_reg(3, 1)]),
        Err(StoreError::NoRegister { .. })
    ));
    assert_eq!(s, before);
    // A valid batch applies in order (later writes to the same place win).
    s.commit(&[w_reg(0, 9), w_reg(0, 10), w_mem(2, 4)]).unwrap();
    assert_eq!(s.reg(Reg(0)), Ok(&Value::int(10)));
    assert_eq!(s.load(&Address::Index(2.into())), Ok(&Value::int(4)));
    assert_eq!(s.reg(Reg(1)), Ok(&Value::int(1)));
}

#[test]
fn memory_capacity_is_enforced_atomically() {
    let mut s = store(vec![], 2);
    s.commit(&[w_mem(0, 1), w_mem(1, 2)]).unwrap();
    let before = s.clone();
    // Overwriting existing cells uses no capacity; a third new cell does.
    s.commit(&[w_mem(0, 5), w_mem(1, 6)]).unwrap();
    let before2 = s.clone();
    assert_eq!(
        s.commit(&[w_mem(0, 7), w_mem(2, 3)]),
        Err(StoreError::CapacityExceeded {
            cells: 3,
            capacity: 2
        })
    );
    assert_eq!(s, before2);
    assert_ne!(before, before2);
    // The same new cell twice in one batch counts once.
    let mut t = store(vec![], 1);
    t.commit(&[w_mem(9, 1), w_mem(9, 2)]).unwrap();
    assert_eq!(t.cells(), 1);
    assert_eq!(t.load(&Address::Index(9.into())), Ok(&Value::int(2)));
}

#[test]
fn unset_cells_are_distinct_from_unknown_values() {
    let mut s = store(vec![], 4);
    let a = Address::Index(3.into());
    assert_eq!(s.load(&a), Err(StoreError::Unset { address: a.clone() }));
    s.commit(&[Write {
        to: Location::Mem(a.clone()),
        value: Value::Unknown(SymbolId(1)),
    }])
    .unwrap();
    assert_eq!(s.load(&a), Ok(&Value::Unknown(SymbolId(1))));
}

#[test]
fn addresses_are_integers_or_nodes_only() {
    let mut s = store(vec![], 4);
    let node = Address::Node(NodeId(7));
    s.commit(&[Write {
        to: Location::Mem(node.clone()),
        value: Value::Bool(true),
    }])
    .unwrap();
    assert_eq!(s.load_at(&Value::Ref(NodeId(7))), Ok(&Value::Bool(true)));
    // Integer 7 and node 7 are different addresses.
    assert!(matches!(
        s.load_at(&Value::int(7)),
        Err(StoreError::Unset { .. })
    ));
    for v in [
        Value::Bool(true),
        Value::ratio(1, 2).unwrap(),
        Value::Unknown(SymbolId(0)),
    ] {
        assert_eq!(
            s.load_at(&v),
            Err(StoreError::NotAnAddress { value: v.clone() })
        );
    }
    // Negative and huge integer addresses are ordinary addresses.
    let huge = Address::Index(qlm_alu::BigInt::from(10u8).pow(30));
    s.commit(&[
        Write {
            to: Location::Mem(huge.clone()),
            value: Value::int(1),
        },
        w_mem(-5, 2),
    ])
    .unwrap();
    assert_eq!(s.load(&huge), Ok(&Value::int(1)));
    assert_eq!(s.load(&Address::Index((-5).into())), Ok(&Value::int(2)));
}

#[test]
fn randomised_batches_match_a_reference_model() {
    // Reference: plain vectors and a sorted association list, with the same atomic rule written out.
    let mut seed = 0x5eed_u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed >> 33
    };
    for _ in 0..200 {
        let n = (next() % 6) as usize;
        let cap = (next() % 6) as usize;
        let mut s = store((0..n).map(|i| Value::int(i as i64)).collect(), cap);
        let ro: Vec<bool> = (0..n).map(|_| next() % 4 == 0).collect();
        for (i, &r) in ro.iter().enumerate() {
            if r {
                s.protect(Reg(i)).unwrap();
            }
        }
        let mut regs: Vec<i64> = (0..n as i64).collect();
        let mut mem: Vec<(i64, i64)> = vec![];
        for _ in 0..30 {
            let batch: Vec<Write> = (0..(next() % 4))
                .map(|_| {
                    if next() % 2 == 0 {
                        w_reg((next() % (n as u64 + 2)) as usize, (next() % 100) as i64)
                    } else {
                        w_mem((next() % 8) as i64, (next() % 100) as i64)
                    }
                })
                .collect();
            // reference validity
            let mut ok = true;
            let mut new: Vec<i64> = vec![];
            for w in &batch {
                match &w.to {
                    Location::Reg(r) => ok &= r.0 < n && !ro[r.0],
                    Location::Mem(Address::Index(a)) => {
                        let a: i64 = a.try_into().unwrap();
                        if !mem.iter().any(|(k, _)| *k == a) && !new.contains(&a) {
                            new.push(a);
                        }
                    }
                    _ => unreachable!(),
                }
            }
            ok &= mem.len() + new.len() <= cap;
            let res = s.commit(&batch);
            assert_eq!(res.is_ok(), ok);
            if ok {
                for w in &batch {
                    let v: i64 = match &w.value {
                        Value::Int(i) => i.try_into().unwrap(),
                        _ => unreachable!(),
                    };
                    match &w.to {
                        Location::Reg(r) => regs[r.0] = v,
                        Location::Mem(Address::Index(a)) => {
                            let a: i64 = a.try_into().unwrap();
                            match mem.iter_mut().find(|(k, _)| *k == a) {
                                Some(c) => c.1 = v,
                                None => mem.push((a, v)),
                            }
                        }
                        _ => unreachable!(),
                    }
                }
            }
            let got: Vec<i64> = s
                .register_values()
                .iter()
                .map(|v| {
                    if let Value::Int(i) = v {
                        i.try_into().unwrap()
                    } else {
                        unreachable!()
                    }
                })
                .collect();
            assert_eq!(got, regs);
            let mut m = mem.clone();
            m.sort();
            let gm: Vec<(i64, i64)> = s
                .memory()
                .map(|(a, v)| match (a, v) {
                    (Address::Index(a), Value::Int(v)) => {
                        (a.try_into().unwrap(), v.try_into().unwrap())
                    }
                    _ => unreachable!(),
                })
                .collect();
            assert_eq!(gm, m);
        }
    }
}

#[test]
fn total_size_is_bounded_and_accounted_exactly() {
    let big = Value::Int(qlm_alu::BigInt::from(1u8) << 1000);
    // Registers alone over the bit capacity: refused at construction.
    assert!(matches!(
        Store::new(
            vec![big.clone()],
            Capacity {
                cells: 4,
                bits: 100
            }
        ),
        Err(StoreError::SizeExceeded { .. })
    ));
    let mut s = Store::new(
        vec![Value::int(1)],
        Capacity {
            cells: 100,
            bits: 1100,
        },
    )
    .unwrap();
    assert_eq!(s.size(), 1);
    // One huge value fits; a second does not, and the failed batch changes nothing.
    s.commit(&[Write {
        to: Location::Mem(Address::Index(0.into())),
        value: big.clone(),
    }])
    .unwrap();
    assert_eq!(s.size(), 1 + 1 + 1001);
    let before = s.clone();
    assert!(matches!(
        s.commit(&[Write {
            to: Location::Reg(Reg(0)),
            value: big.clone()
        }]),
        Err(StoreError::SizeExceeded { .. })
    ));
    assert_eq!(s, before);
    // A huge address costs its own size.
    let mut t = Store::new(
        vec![],
        Capacity {
            cells: 10,
            bits: 500,
        },
    )
    .unwrap();
    let far = Address::Index(qlm_alu::BigInt::from(1u8) << 600);
    assert!(matches!(
        t.commit(&[Write {
            to: Location::Mem(far),
            value: Value::Bool(true)
        }]),
        Err(StoreError::SizeExceeded { .. })
    ));
    // Overwriting with a smaller value frees size.
    s.commit(&[Write {
        to: Location::Mem(Address::Index(0.into())),
        value: Value::int(3),
    }])
    .unwrap();
    assert_eq!(s.size(), s.recount());
    assert_eq!(s.size(), 1 + 1 + 2);
}
