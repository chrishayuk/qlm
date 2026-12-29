//! A view may be confined to a window of its owner's memory: the cells `base + stride * i`,
//! `0 <= i < len`, at address `i`, and nothing else; windows nest, each checking its own bound.

use qlm_alu::{BigInt, NodeId, Value};
use qlm_program::store::{Address, Capacity, Location, Reg, Store, StoreError, Window, Write};

fn int(v: i64) -> Value {
    Value::Int(BigInt::from(v))
}

fn at(i: i64) -> Address {
    Address::Index(i.into())
}

fn window(base: i64, stride: i64, len: i64) -> Window {
    Window {
        base: base.into(),
        stride: stride.into(),
        len: len.into(),
    }
}

/// Cells 0..20 holding `10 * address`, except cell 7, never written; one node cell.
fn owner() -> Store {
    let cap = Capacity {
        cells: 100,
        bits: 1 << 20,
    };
    let mut s = Store::new(vec![int(0)], cap).unwrap();
    let mut cells: Vec<Write> = (0..20)
        .filter(|i| *i != 7)
        .map(|i| Write {
            to: Location::Mem(at(i)),
            value: int(10 * i),
        })
        .collect();
    cells.push(Write {
        to: Location::Mem(Address::Node(NodeId(3))),
        value: int(-1),
    });
    s.commit(&cells).unwrap();
    s
}

const BITS: u64 = 1 << 12;

fn outside(s: &Store, a: Address) -> bool {
    s.load(&a) == Err(StoreError::OutsideWindow { address: a })
}

#[test]
fn a_window_is_the_cells_base_plus_stride_times_index_and_nothing_else() {
    let o = owner();
    let v = Store::viewing_window(&o, window(1, 2, 5), vec![int(0)], BITS).unwrap();
    // index i is the owner's cell 1 + 2i: 1, 3, 5, 7, 9
    for i in [0, 1, 2, 4] {
        assert_eq!(v.load(&at(i)).unwrap(), &int(10 * (1 + 2 * i)));
        // the owner's own value: nothing is copied
        assert!(std::ptr::eq(
            v.load(&at(i)).unwrap(),
            o.load(&at(1 + 2 * i)).unwrap()
        ));
    }
    // a cell the owner never wrote is unset, as anywhere, at the address the reader used
    assert_eq!(v.load(&at(3)), Err(StoreError::Unset { address: at(3) }));
    // outside 0..len: an error, never the owner's cell of that address (cells 5 and 11 exist)
    for i in [-1, 5, 6, 1000] {
        assert!(outside(&v, at(i)), "{i}");
    }
    // a graph-node address is not a window address, though the owner has that cell
    assert!(o.load(&Address::Node(NodeId(3))).is_ok());
    assert!(outside(&v, Address::Node(NodeId(3))));
    assert_eq!(v.load_at(&int(1)).unwrap(), &int(30));
    assert_eq!(v.windows(), &[window(1, 2, 5)]);
    assert!(o.windows().is_empty());
}

#[test]
fn strides_may_be_zero_or_negative_and_a_window_may_be_empty() {
    let o = owner();
    let back = Store::viewing_window(&o, window(9, -3, 4), vec![], BITS).unwrap();
    for (i, cell) in [(0, 9), (1, 6), (2, 3), (3, 0)] {
        assert_eq!(back.load(&at(i)).unwrap(), &int(10 * cell));
    }
    assert!(outside(&back, at(4)));
    let same = Store::viewing_window(&o, window(4, 0, 3), vec![], BITS).unwrap();
    for i in 0..3 {
        assert_eq!(same.load(&at(i)).unwrap(), &int(40));
    }
    assert!(outside(&same, at(3)));
    let empty = Store::viewing_window(&o, window(4, 1, 0), vec![], BITS).unwrap();
    assert!(outside(&empty, at(0)));
    // a window may lie where the owner has nothing: its cells are unset, not outside
    let beyond = Store::viewing_window(&o, window(-5, 1, 3), vec![], BITS).unwrap();
    assert_eq!(
        beyond.load(&at(0)),
        Err(StoreError::Unset { address: at(0) })
    );
}

#[test]
fn a_negative_length_is_refused() {
    let o = owner();
    assert_eq!(
        Store::viewing_window(&o, window(0, 1, -1), vec![], BITS).err(),
        Some(StoreError::WindowLength {
            len: BigInt::from(-1)
        })
    );
}

#[test]
fn nothing_is_written_through_a_window() {
    let o = owner();
    let mut v = Store::viewing_window(&o, window(0, 1, 5), vec![int(1)], BITS).unwrap();
    for i in [0, 3, 99] {
        let w = Write {
            to: Location::Mem(at(i)),
            value: int(1),
        };
        assert_eq!(v.commit(&[w]), Err(StoreError::ReadOnlyMemory));
    }
    let reg = Write {
        to: Location::Reg(Reg(0)),
        value: int(77),
    };
    v.commit(&[reg]).unwrap();
    assert_eq!(v.reg(Reg(0)).unwrap(), &int(77));
    assert_eq!(o.load(&at(0)).unwrap(), &int(0));
}

#[test]
fn windows_nest_and_every_level_checks_its_bound() {
    let o = owner();
    // outer: cells 2, 5, 8, 11, 14, 17
    let outer = Store::viewing_window(&o, window(2, 3, 6), vec![], BITS).unwrap();
    // inner: outer indices 1, 3, 5, 7: the last is outside the OUTER window
    let inner = Store::viewing_window(&outer, window(1, 2, 4), vec![], BITS).unwrap();
    assert_eq!(inner.windows(), &[window(2, 3, 6), window(1, 2, 4)]);
    for (i, cell) in [(0, 5), (1, 11), (2, 17)] {
        assert_eq!(inner.load(&at(i)).unwrap(), &int(10 * cell));
    }
    // inside the inner bound, its image outside the outer one: refused, though the owner would
    // have a cell wherever an unchecked map led
    assert!(outside(&inner, at(3)));
    // outside the inner bound, though its image would be inside the outer one
    let low = Store::viewing_window(&outer, window(2, 1, 2), vec![], BITS).unwrap();
    assert_eq!(low.load(&at(1)).unwrap(), &int(110));
    assert!(outside(&low, at(2)));
    assert!(outside(&low, at(-1)));
    // three levels: an affine map of an affine map of an affine map
    let third = Store::viewing_window(&inner, window(2, -1, 3), vec![], BITS).unwrap();
    for (i, cell) in [(0, 17), (1, 11), (2, 5)] {
        assert_eq!(third.load(&at(i)).unwrap(), &int(10 * cell));
    }
    assert!(outside(&third, at(3)));
}

#[test]
fn a_view_of_a_windowed_view_sees_what_it_sees() {
    let o = owner();
    let windowed = Store::viewing_window(&o, window(10, 1, 3), vec![], BITS).unwrap();
    let passed_on = Store::viewing(&windowed, vec![int(5)], BITS).unwrap();
    assert_eq!(passed_on.windows(), windowed.windows());
    assert_eq!(passed_on.load(&at(2)).unwrap(), &int(120));
    // never the owner's whole memory
    assert!(outside(&passed_on, at(3)));
    assert!(outside(&passed_on, at(15)));
    // and a plain view of the owner still sees everything
    assert_eq!(
        Store::viewing(&o, vec![], BITS)
            .unwrap()
            .load(&at(15))
            .unwrap(),
        &int(150)
    );
}

#[test]
fn the_windows_a_view_holds_are_counted_and_bounded() {
    let o = owner();
    // registers: 1 and 255 (1 + 8 bits); window 16, 3, 100 (5 + 2 + 7 bits)
    let regs = || vec![int(1), int(255)];
    let v = Store::viewing_window(&o, window(16, 3, 100), regs(), BITS).unwrap();
    assert_eq!(v.size(), 9 + 14);
    assert_eq!(v.size(), v.recount());
    assert_eq!(window(16, 3, 100).bits(), 14);
    // the viewed memory is the owner's: not counted
    assert!(o.size() > 100);
    // exactly enough, and one bit short
    assert!(Store::viewing_window(&o, window(16, 3, 100), regs(), 23).is_ok());
    assert_eq!(
        Store::viewing_window(&o, window(16, 3, 100), regs(), 22).err(),
        Some(StoreError::SizeExceeded {
            bits: 23,
            capacity: 22
        })
    );
    // a nested view holds every level; a view of it holds them too
    let inner = Store::viewing_window(&v, window(0, 1, 2), vec![], BITS).unwrap();
    assert_eq!(inner.size(), 14 + 4);
    let passed_on = Store::viewing(&inner, vec![int(0)], BITS).unwrap();
    assert_eq!(passed_on.size(), 14 + 4 + 1);
    assert_eq!(
        Store::viewing(&inner, vec![int(0)], 18).err(),
        Some(StoreError::SizeExceeded {
            bits: 19,
            capacity: 18
        })
    );
    // register writes keep the count exact
    let mut w = v;
    w.commit(&[Write {
        to: Location::Reg(Reg(0)),
        value: int(1 << 20),
    }])
    .unwrap();
    assert_eq!(w.size(), w.recount());
    assert_eq!(w.size(), 21 + 8 + 14);
}

#[test]
fn an_owner_written_later_does_not_change_a_window() {
    let mut o = owner();
    let v = Store::viewing_window(&o, window(0, 1, 3), vec![], BITS).unwrap();
    o.commit(&[Write {
        to: Location::Mem(at(1)),
        value: int(999),
    }])
    .unwrap();
    assert_eq!(v.load(&at(1)).unwrap(), &int(10));
    assert_eq!(o.load(&at(1)).unwrap(), &int(999));
}
