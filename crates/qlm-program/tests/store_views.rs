//! A store may view another's memory, read-only, without copying it.

use qlm_alu::{BigInt, Value};
use qlm_program::store::{Address, Capacity, Location, Reg, Store, StoreError, Write};

fn int(v: i64) -> Value {
    Value::Int(BigInt::from(v))
}

fn cell(i: i64, v: i64) -> Write {
    Write {
        to: Location::Mem(Address::Index(i.into())),
        value: int(v),
    }
}

fn owner() -> Store {
    let cap = Capacity {
        cells: 1000,
        bits: 1 << 20,
    };
    let mut s = Store::new(vec![int(0)], cap).unwrap();
    s.commit(&(0..1000).map(|i| cell(i, i * 7)).collect::<Vec<_>>())
        .unwrap();
    s
}

#[test]
fn a_view_reads_its_owners_memory_and_writes_none() {
    let o = owner();
    let mut v = Store::viewing(&o, vec![int(1), int(2)], 64).unwrap();
    assert_eq!(v.load_at(&int(999)).unwrap(), &int(6993));
    assert!(matches!(
        v.load_at(&int(1000)),
        Err(StoreError::Unset { .. })
    ));
    // the viewed values are the owner's own: nothing is copied, nothing counted
    assert!(std::ptr::eq(
        v.load_at(&int(5)).unwrap(),
        o.load_at(&int(5)).unwrap()
    ));
    assert_eq!(v.size(), v.recount());
    for i in [5, 1000] {
        assert_eq!(v.commit(&[cell(i, 1)]), Err(StoreError::ReadOnlyMemory));
    }
    // a batch that also writes a register applies nothing
    let reg = Write {
        to: Location::Reg(Reg(0)),
        value: int(9),
    };
    assert!(v.commit(&[reg.clone(), cell(5, 1)]).is_err());
    assert_eq!(v.reg(Reg(0)).unwrap(), &int(1));
    v.commit(&[reg]).unwrap();
    assert_eq!(v.reg(Reg(0)).unwrap(), &int(9));
    assert_eq!(o.load_at(&int(5)).unwrap(), &int(35));
}

#[test]
fn an_owner_written_later_does_not_change_the_view() {
    let mut o = owner();
    let v = Store::viewing(&o, vec![int(1)], 64).unwrap();
    o.commit(&[cell(5, -1)]).unwrap();
    assert_eq!(v.load_at(&int(5)).unwrap(), &int(35));
    assert_eq!(o.load_at(&int(5)).unwrap(), &int(-1));
    assert_eq!(o.size(), o.recount());
}
