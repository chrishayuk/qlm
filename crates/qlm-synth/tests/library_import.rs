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

// Intervene on an already acquired relationship. Do not run search or
// promote the counterfactual. The fixture, action rows and inputs stay fixed.
#[test]
fn authority_rewire_a_learned_successor_with_the_binary_fixed() {
    use qlm_program::capability::json::{operation_from_json, operation_json};
    use qlm_program::exec::ExecError;
    use qlm_program::graph::{Control, Next};
    use qlm_synth::eval;

    let (library, caps, _) = library_from_export(&export()).unwrap();
    let key = caps
        .iter()
        .find(|c| c.name == "arithmetic.max2")
        .unwrap()
        .id;
    let base = library.get(key).unwrap();
    let edit = |edge| {
        let mut op = base.clone();
        let Control::Compare { cells, .. } = &mut op.graph.nodes[0].control else {
            panic!("expected learned comparison")
        };
        assert_eq!(cells[0], Some(Next::Node(1)));
        cells[0] = edge;
        let mut scratch = capability::Library::new();
        let id = scratch.insert(&op).unwrap();
        assert_ne!(id, key);
        let stored = scratch.get(id).unwrap();
        let reopened = operation_from_json(&operation_json(&stored).unwrap()).unwrap();
        assert_eq!(capability::id(&reopened).unwrap(), id);
        reopened
    };
    let early = edit(Some(Next::Halt));
    let missing = edit(None);
    let restored = library.get(key).unwrap();
    let int = |v: i64| Value::Int(BigInt::from(v));
    let alu = Alu::new(Limits::bounded(4096, 8192));
    let mut changed = 0;
    for x in 0..16 {
        for y in 0..16 {
            let run = |op: &qlm_program::graph::Operation| {
                let mut work = Work::new(80);
                let answer = call(op, &[int(x), int(y)], &alu, 1 << 16, None, &mut work);
                let mut fast = Work::new(80);
                let value = eval::call_one(op, &[x, y], &[], &mut fast);
                assert_eq!(value.map(int), answer.as_ref().ok().map(|v| v[0].clone()));
                assert_eq!(fast.used, work.used);
                (answer, work.used)
            };
            let expected = run(&base);
            assert_eq!(
                expected,
                (
                    Ok(vec![int(x.max(y))]),
                    1 + y.saturating_sub(x).max(0) as u64
                )
            );
            let observed = run(&early);
            assert_eq!(observed, (Ok(vec![int(x)]), 1));
            if x < y {
                changed += 1;
                assert_ne!(observed.0, expected.0);
                assert_eq!(run(&missing), (Err(ExecError::NoRule { node: 0 }), 1));
            } else {
                assert_eq!(observed, expected);
                assert_eq!(run(&missing), expected);
            }
            assert_eq!(run(&restored), expected);
        }
    }
    assert_eq!(changed, 120);
}

// Exercise all 42 exported names, including memory readers. For each
// successful input, removing a reached control edge must stop that call.
// An unvisited cell must leave both the result and charged work intact.
#[test]
fn authority_remove_each_populated_control_cell_in_the_frozen_library() {
    use qlm_program::exec::{caller_memory, ExecError};
    use qlm_program::graph::Control;
    let (library, caps, _) = library_from_export(&export()).unwrap();
    let alu = Alu::new(Limits::bounded(4096, 8192));
    let cells: Vec<_> = (0i64..32)
        .map(|n| Value::Int(BigInt::from(n / 2)))
        .collect();
    let memory = caller_memory(&cells, None, 1 << 16).unwrap();
    assert_eq!(caps.len(), 42);
    let mut record = qlm_program::template::ContentHasher::new("control-removal/1");
    for cap in caps {
        record.text(&cap.name);
        record.id(cap.id);
        let base = library.get(cap.id).unwrap();
        let mut removals = vec![];
        for (i, node) in base.graph.nodes.iter().enumerate() {
            for (c, next) in node.cells().into_iter().enumerate() {
                if next.is_none() {
                    continue;
                }
                let mut op = base.clone();
                match &mut op.graph.nodes[i].control {
                    Control::Always(edge) => *edge = None,
                    Control::Compare { cells, .. } => cells[c] = None,
                }
                removals.push((i, op));
            }
        }
        let (mut valid, mut refused, mut same) = (0, 0, 0);
        for seed in 0..40 {
            let args = args_for(&cap.types, base.inputs.len(), seed);
            let run = |op| {
                let mut work = Work::new(1 << 20);
                (
                    call(op, &args, &alu, 1 << 16, Some(&memory), &mut work),
                    work.used,
                )
            };
            let original = run(&base);
            record.n(seed);
            record.n(original.1);
            let Ok(values) = &original.0 else {
                record.n(0);
                continue;
            };
            record.n(values.len() as u64);
            for value in values {
                let Value::Int(n) = value else {
                    panic!("expected integer fixture")
                };
                record.text(&n.to_string());
            }
            valid += 1;
            let mut stopped = false;
            for (node, edited) in &removals {
                let result = run(edited);
                record.n(result.1);
                record.n(u64::from(result.0.is_ok()));
                if result.0 == Err(ExecError::NoRule { node: *node }) {
                    assert!(result.1 <= original.1);
                    stopped = true;
                    refused += 1;
                } else {
                    assert_eq!(result, original, "{} seed {seed}, node {node}", cap.name);
                    same += 1;
                }
            }
            assert!(stopped, "{} seed {seed}: no dependency", cap.name);
            assert_eq!(run(&base), original);
        }
        assert!(valid > 0, "{} lacks a successful baseline", cap.name);
        eprintln!(
            "deletion {} {} {valid} {refused} {same}",
            cap.name,
            removals.len()
        );
    }
    // Pinned on e65c4d5d with separate exact and fast control loops.
    assert_eq!(
        record.finish().to_string(),
        "577d78ef6c7f667e7d00f996f1548acd29c4e892432bc4d71135759eeb58d2c8"
    );
}
