//! Importing MID-CURRICULUM-001's frozen library (fixtures/curriculum001-library.json, exported by
//! q-lm-arch v6/integ/library.py; sha256 af675208…) into the canonical store: every capability keeps
//! its behaviour, and identities are content identities.

use qlm_alu::{Alu, BigInt, Limits, Value};
use qlm_program::capability;
use qlm_program::exec::{call, Work};
use qlm_synth::import::library_from_export;
use qlm_synth::json::operation_from_json;

fn export() -> serde_json::Value {
    serde_json::from_str(include_str!("fixtures/curriculum001-library.json")).unwrap()
}

fn args_for(types: &[String], k: usize, seed: u64) -> Vec<Value> {
    (0..k)
        .map(|j| {
            let x = (seed * 7919 + j as u64 * 104_729) % 97;
            if types.get(j).is_some_and(|t| t == "bool") {
                // The export's Booleans are the integers 0 and 1 (its operations compare and add them).
                Value::Int(BigInt::from(x % 2))
            } else {
                Value::Int(BigInt::from(x % 23))
            }
        })
        .collect()
}

#[test]
fn imports_every_capability_with_its_provenance() {
    let (lib, caps, src) = library_from_export(&export()).unwrap();
    assert_eq!(caps.len(), 42);
    assert!(lib.len() <= 42 && !lib.is_empty());
    assert_eq!(
        src.source_sha256,
        "9b743beae843b2679634fb7f29a06e61f1add5a9f2acc3921f70da5b8fd497c3"
    );
    assert_eq!(caps.iter().filter(|c| c.reads_memory).count(), 9);
    let jos = caps.iter().find(|c| c.name == "program.josephus").unwrap();
    assert_eq!(jos.calls, ["arithmetic.mod_add"]);
    // Identity is the content: importing again gives the same ids, and an id is the operation's own.
    let (_, again, _) = library_from_export(&export()).unwrap();
    assert_eq!(caps, again);
    let add = caps.iter().find(|c| c.name == "arithmetic.add").unwrap();
    let op = operation_from_json(&export()["capabilities"]["arithmetic.add"]["operation"]).unwrap();
    assert_eq!(capability::id(&op).unwrap(), add.id);
}

#[test]
fn the_canonical_library_executes_exactly_as_the_export() {
    let v = export();
    let (lib, caps, _) = library_from_export(&v).unwrap();
    let alu = Alu::new(Limits::bounded(4096, 8192));
    let mut checked = 0;
    let mut ok: std::collections::BTreeMap<String, usize> = Default::default();
    for c in caps.iter().filter(|c| !c.reads_memory) {
        let original = operation_from_json(&v["capabilities"][&c.name]["operation"]).unwrap();
        let stored = lib.get(c.id).unwrap();
        let k = original.inputs.len();
        for seed in 0..40 {
            let args = args_for(&c.types, k, seed);
            let (mut w1, mut w2) = (Work::new(1 << 20), Work::new(1 << 20));
            let a = call(&original, &args, &alu, 1 << 16, None, &mut w1);
            let b = call(&stored, &args, &alu, 1 << 16, None, &mut w2);
            assert_eq!(a, b, "{} on {args:?}", c.name);
            if a.is_ok() {
                *ok.entry(c.name.clone()).or_insert(0) += 1;
            }
            assert_eq!(w1.used, w2.used, "{} work on {args:?}", c.name);
            checked += 1;
        }
    }
    assert_eq!(checked, 33 * 40);
    // Identical refusals do not count as parity: every capability returns values, and the only
    // refusals are inputs outside its domain (a zero divisor or modulus, n = 0, clamp with lo > hi):
    // 41 of the 1,320 calls.
    assert_eq!(ok.len(), 33, "every capability returns a value");
    assert!(ok.values().all(|&n| n >= 10), "{ok:?}");
    assert_eq!(ok.values().sum::<usize>(), 33 * 40 - 41);
}

#[test]
fn refuses_malformed_exports() {
    assert!(library_from_export(&serde_json::json!({})).is_err());
    let bad = serde_json::json!({"capabilities": {"x": {"types": ["int"]}}});
    assert!(library_from_export(&bad)
        .unwrap_err()
        .contains("no operation"));
}
