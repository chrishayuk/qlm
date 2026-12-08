//! The canonical library form (`qlm_program::capability::json`), moved here from `qlm-synth`: every library
//! fixture reads and writes back byte-identically, merges give the recorded documents, ids are verified, and the
//! promoted operations of a library execute as stored.

use qlm_program::capability::json::{capabilities, capabilities_json, merge, operation_json};
use qlm_program::capability::json::{operation_from_json, Frame, MAX_REGISTERS};
use qlm_program::capability::Library;
use serde_json::{json, Value};

fn fixture(name: &str) -> Value {
    let path = format!(
        "{}/../qlm-synth/tests/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Reads the store `doc` and writes it back: the same JSON text.
fn round_trip(doc: &Value) -> usize {
    let lib = capabilities(doc).unwrap();
    let back = capabilities_json(&lib).unwrap();
    assert_eq!(
        serde_json::to_string(&back).unwrap(),
        serde_json::to_string(&doc["capabilities"]).unwrap()
    );
    assert_eq!(capabilities(&json!({ "capabilities": back })).unwrap(), lib);
    lib.len()
}

/// MID-CURRICULUM-001's export (names beside promoted operations): each operation reads and writes back as the
/// same entry, byte for byte; their library is a store that round-trips.
fn curriculum() -> Library {
    let export = fixture("curriculum001-library.json");
    let mut lib = Library::new();
    for (name, c) in export["capabilities"].as_object().unwrap() {
        let entry = &c["operation"];
        let op = operation_from_json(entry).unwrap();
        assert_eq!(
            serde_json::to_string(&operation_json(&op).unwrap()).unwrap(),
            serde_json::to_string(entry).unwrap(),
            "{name}"
        );
        lib.insert(&op).unwrap();
    }
    lib
}

fn curriculum_store() -> Value {
    json!({"capabilities": capabilities_json(&curriculum()).unwrap()})
}

#[test]
fn every_library_fixture_reads_and_writes_back_byte_identically() {
    // 42 names, 39 distinct programs (names with the same program share one id)
    assert_eq!(round_trip(&curriculum_store()), 39);
    assert!(round_trip(&fixture("modes_parity.json")) > 0);
    assert!(round_trip(&fixture("rows_parity.json")) > 0);
    let requests = fixture("requests.json");
    let mut n = 0;
    for r in requests["requests"].as_array().unwrap() {
        if r["request"].get("capabilities").is_some() {
            round_trip(&r["request"]);
            n += 1;
        }
    }
    for m in requests["merges"].as_array().unwrap() {
        round_trip(&m["expected"]);
        let docs = m["documents"].as_array().unwrap();
        for d in docs.iter().filter(|d| d.get("capabilities").is_some()) {
            round_trip(d);
        }
        // a merge gives the recorded document, byte for byte
        let got = merge(docs).unwrap();
        assert_eq!(
            serde_json::to_string(&got).unwrap(),
            serde_json::to_string(&m["expected"]).unwrap()
        );
        n += 1;
    }
    assert!(n >= 3);
}

#[test]
fn a_stored_operation_round_trips_as_an_entry() {
    let lib = curriculum();
    for (id, _) in lib.entries() {
        let op = lib.get(id).unwrap();
        let back = operation_from_json(&operation_json(&op).unwrap()).unwrap();
        assert_eq!(qlm_program::capability::id(&back).unwrap(), id);
    }
}

#[test]
fn a_tampered_capability_is_refused() {
    let mut doc = curriculum_store();
    let caps = doc["capabilities"].as_object_mut().unwrap();
    let first = caps.keys().next().unwrap().clone();
    // the same entry under another id
    let entry = caps[&first].clone();
    let other = "0".repeat(64);
    caps.insert(other, entry);
    let e = capabilities(&doc).unwrap_err();
    assert!(e.contains("Mismatch"), "{e}");
    // a changed step allowance changes the content, not the id it is stored under
    let mut doc = curriculum_store();
    let e = &mut doc["capabilities"][&first]["interface"]["steps"]["max"];
    *e = json!(e.as_u64().unwrap() + 1);
    assert!(capabilities(&doc).unwrap_err().contains("Mismatch"));
    // malformed: an unknown field, a bad id
    let mut doc = curriculum_store();
    doc["capabilities"][&first]["extra"] = json!(1);
    assert!(capabilities(&doc).unwrap_err().contains("unknown field"));
    let doc = json!({"capabilities": {"xyz": {}}});
    assert!(capabilities(&doc).is_err());
    // absent: an empty library
    assert!(capabilities(&json!({})).unwrap().is_empty());
}

#[test]
fn frames_are_bounded() {
    let f = Frame {
        data: 2,
        constants: vec![0, 7],
    };
    assert_eq!(
        (f.registers(), f.constant(3), f.constant(1)),
        (4, Some(7), None)
    );
    let big = json!({"frame": {"data": MAX_REGISTERS, "constants": [0]},
        "nodes": [["ADD", 0, 1, 2, 0, 0, [1, 1, 1]]], "operations": []});
    let e = qlm_program::capability::json::program(&big).unwrap_err();
    assert!(e.contains("frame too large"), "{e}");
}
