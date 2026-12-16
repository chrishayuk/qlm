//! T1.2a: the supplied operations as one set of library entries, built once, with Results naming their entry.

use qlm_alu::AluOp;
use qlm_block::quantity::supplied::{set, supplied};

#[test]
fn the_set_holds_every_binary_operation_once_by_content_id() {
    let s = set().unwrap();
    let ops: Vec<AluOp> = s.ops().collect();
    let binary: Vec<AluOp> = AluOp::ALL.into_iter().filter(|o| o.arity() == 2).collect();
    assert_eq!(ops, binary);
    for op in binary {
        let e = s.get(op).unwrap();
        // the entry is the program built afresh: same content id
        assert_eq!(e.id, supplied(op).unwrap().id, "{}", op.name());
        assert_eq!(s.op_of(&e.id.bytes()), Some(op));
    }
    // a unary operation is not in the set
    for op in AluOp::ALL.into_iter().filter(|o| o.arity() != 2) {
        assert!(s.get(op).is_none(), "{}", op.name());
    }
    assert_eq!(s.op_of(&[0u8; 32]), None);
}

#[test]
fn the_set_is_built_once_and_its_id_is_stable() {
    let (a, b) = (set().unwrap(), set().unwrap());
    assert!(std::ptr::eq(a, b), "one set per process");
    assert_eq!(a.id().len(), 64);
    // the id is the hash of the entries' ids in operation order
    let bytes: Vec<u8> = a
        .ops()
        .flat_map(|op| a.get(op).unwrap().id.bytes())
        .collect();
    assert_eq!(a.id(), qlm_format::sha256_hex(&bytes));
}
