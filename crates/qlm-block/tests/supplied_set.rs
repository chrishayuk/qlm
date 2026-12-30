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
    assert_eq!(a.id(), qlm_block::canonical::sha256_hex(&bytes));
}

/// The supplied entries' ids are content ids, the same in every process and build of this program semantics: one
/// pinned as a literal, and the set's.
#[test]
fn the_entry_ids_are_pinned() {
    let s = set().unwrap();
    let add = s.get(AluOp::Add).unwrap().id.to_string();
    assert_eq!(add, GOLDEN_ADD);
    assert_eq!(s.id(), GOLDEN_SET);
}

const GOLDEN_ADD: &str = "22d7919030f6d2c12e9d1e22723ca943b1f6fe394e2c846de6abf7fa1a60f3aa";
const GOLDEN_SET: &str = "ea3d0595ebb218282e8d29f0f8b0ce874e39f5cea3db61fa16600cc116f166de";

/// The per-read cost T1.2a removed: building every supplied program (as each read did before) against looking the
/// built set up. A measurement, not a check: `cargo test --release --test supplied_set -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement, not a check"]
fn build_cost_before_and_after() {
    const READS: u32 = 2000;
    let ops: Vec<AluOp> = AluOp::ALL.into_iter().filter(|o| o.arity() == 2).collect();
    let t = std::time::Instant::now();
    for _ in 0..READS {
        for &op in &ops {
            std::hint::black_box(supplied(op).unwrap());
        }
    }
    let before = t.elapsed() / READS;
    let s = set().unwrap();
    let t = std::time::Instant::now();
    for _ in 0..READS {
        for &op in &ops {
            std::hint::black_box(s.get(op).unwrap());
        }
    }
    let after = t.elapsed() / READS;
    eprintln!(
        "BUILD-COST per read: before {before:?} (build {} programs), after {after:?} (look up)",
        ops.len()
    );
}
