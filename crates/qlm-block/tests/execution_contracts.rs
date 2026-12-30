//! Execution contracts as checkpoint data (`qlm_block::execution_contracts`): the section's JSON form reads and
//! writes back, every id is verified, every contract resolves against the capability library, and qualification
//! for delivery is told apart from being loadable.

use qlm_block::canonical::{canonical, sha256_hex};
use qlm_block::execution_contracts::{ExecutionContracts, EVIDENCE_FORMAT};
use qlm_block::ModelLibrary;
use qlm_program::capability::json::operation_from_json;
use qlm_program::capability::{Id, Library};
use serde_json::{json, Value};

fn file(path: &str) -> Value {
    let path = format!("{}/{path}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The curriculum's programs named, as a library, with their ids.
fn library(names: &[&str]) -> (ModelLibrary, Vec<Id>) {
    let export = file("../qlm-synth/tests/fixtures/curriculum001-library.json");
    let mut l = Library::new();
    let ids = (names.iter())
        .map(|n| {
            l.insert(&operation_from_json(&export["capabilities"][n]["operation"]).unwrap())
                .unwrap()
        })
        .collect();
    (ModelLibrary::new(l).unwrap(), ids)
}

fn id_of(v: &Value) -> String {
    sha256_hex(canonical(v).unwrap().as_bytes())
}

fn evidence(contract: &str, enforcement: &str, failures: u64, explanation: &str) -> Value {
    json!({"format": EVIDENCE_FORMAT, "contract": contract, "coverage": "every input", "cases": "40200",
        "right": (40200 - failures).to_string(), "failures": (0..failures).map(|i| json!({"input": [i.to_string()]})).collect::<Vec<_>>(),
        "failure_count": failures.to_string(), "failure_explanation": explanation, "reference": "Python integers",
        "data": "0".repeat(64), "drawn": "all inputs of the box", "most_steps": "401", "most_steps_at": ["200", "1"],
        "nested": "none", "engine": "test", "enforcement": enforcement})
}

/// Mid-training's draft contracts for `quotient` and `multiply` (first box each), with one evidence record each.
fn section(enforcement: &str) -> (Value, ModelLibrary, Vec<Id>) {
    let (lib, ids) = library(&["arithmetic.quotient", "arithmetic.multiply"]);
    let records = file("../qlm-program/tests/fixtures/execution-contracts-v1.json");
    let pick = |name: &str| {
        let r = (records["records"].as_array().unwrap().iter())
            .find(|r| r["name"] == name)
            .unwrap();
        (
            r["contract_id"].as_str().unwrap().to_string(),
            r["contract"].clone(),
        )
    };
    let (q, m) = (pick("quotient"), pick("multiply"));
    let (eq, em) = (
        evidence(&q.0, enforcement, 0, ""),
        evidence(&m.0, enforcement, 0, ""),
    );
    let v = json!({"version": 1, "policy": "execution-qualification/1",
        "top": {ids[0].to_string(): q.0, ids[1].to_string(): m.0},
        "contracts": {q.0.clone(): q.1, m.0.clone(): m.1},
        "evidence": {id_of(&eq): eq, id_of(&em): em}});
    (v, lib, ids)
}

#[test]
fn the_section_reads_writes_back_and_resolves_every_contract() {
    let (v, lib, ids) = section("checked");
    let c = ExecutionContracts::from_json(&v, &lib).unwrap();
    assert_eq!(c.to_json(), v);
    assert_eq!(
        ExecutionContracts::from_json(&c.to_json(), &lib).unwrap(),
        c
    );
    assert_eq!(
        (c.policy(), c.contracts().len(), c.top().len()),
        ("execution-qualification/1", 2, 2)
    );
    for id in &ids {
        let plan = c.plan(*id).unwrap();
        assert_eq!((plan.id, plan.contract.program), (c.top()[id], *id));
        assert_eq!(c.evidence(plan.id).count(), 1);
    }
    // a program of the library with no contract has no plan: there is no default
    let (wider, more) = library(&[
        "arithmetic.quotient",
        "arithmetic.multiply",
        "arithmetic.add",
    ]);
    let c = ExecutionContracts::from_json(&v, &wider).unwrap();
    assert!(c.plan(more[2]).is_none());
    assert!(c.unqualified().is_empty());
}

#[test]
fn every_id_and_every_reference_is_verified() {
    let (v, lib, ids) = section("checked");
    let refused = |f: &dyn Fn(&mut Value), what: &str| {
        let mut w = v.clone();
        f(&mut w);
        let e = ExecutionContracts::from_json(&w, &lib).unwrap_err();
        assert!(e.contains(what), "{e} / {what}");
    };
    let (q, m) = (
        v["top"][ids[0].to_string()].as_str().unwrap().to_string(),
        v["top"][ids[1].to_string()].as_str().unwrap().to_string(),
    );
    // a changed bound is no longer the contract stored under that id
    refused(
        &|w| w["contracts"][&q]["inputs"][0]["max"] = json!("201"),
        "not stored under its id",
    );
    // a contract for another program than the one `top` gives it to
    refused(
        &|w| {
            w["top"][ids[0].to_string()] = json!(m);
            w["contracts"].as_object_mut().unwrap().remove(&q);
            w["evidence"]
                .as_object_mut()
                .unwrap()
                .retain(|_, e| e["contract"] != q.as_str());
        },
        "Program",
    );
    // `top` names a contract the section does not hold
    refused(
        &|w| drop(w["contracts"].as_object_mut().unwrap().remove(&q)),
        "Unresolved",
    );
    // a contract nothing uses
    refused(
        &|w| {
            drop(
                w["top"]
                    .as_object_mut()
                    .unwrap()
                    .remove(&ids[0].to_string()),
            )
        },
        "used by no program",
    );
    // a program that is not in the library
    let (small, _) = library(&["arithmetic.multiply"]);
    assert!(ExecutionContracts::from_json(&v, &small)
        .unwrap_err()
        .contains("not in the capabilities section"));
    // evidence: changed after it was hashed, an unknown or missing field, a contract not in the section
    let first = v["evidence"]
        .as_object()
        .unwrap()
        .keys()
        .next()
        .unwrap()
        .clone();
    refused(
        &|w| w["evidence"][&first]["right"] = json!("1"),
        "not stored under its id",
    );
    refused(
        &|w| w["evidence"][&first]["note"] = json!("x"),
        "unknown field",
    );
    refused(
        &|w| {
            drop(
                w["evidence"][&first]
                    .as_object_mut()
                    .unwrap()
                    .remove("drawn"),
            )
        },
        "lacks drawn",
    );
    let stray = evidence(&"1".repeat(64), "checked", 0, "");
    refused(
        &|w| w["evidence"][id_of(&stray)] = stray.clone(),
        "is not in the section",
    );
    let implied = {
        let mut e = evidence(&q, "checked", 0, "");
        e["coverage"] = json!("most inputs");
        e
    };
    refused(
        &|w| w["evidence"][id_of(&implied)] = implied.clone(),
        "coverage",
    );
    // the section itself
    refused(&|w| w["version"] = json!(2), "version");
    refused(&|w| w["extra"] = json!(1), "unknown field");
    refused(
        &|w| drop(w.as_object_mut().unwrap().remove("policy")),
        "lacks policy",
    );
    refused(&|w| w["policy"] = json!(""), "no qualification policy");
    refused(
        &|w| {
            w["top"] = json!({});
            w["contracts"] = json!({});
            w["evidence"] = json!({});
        },
        "no program has a contract",
    );
}

#[test]
fn loadable_is_not_qualified_for_delivery() {
    // gathered before the engine checked bounds: loads, and is reported as not qualified
    let (v, lib, _) =
        section("limits enforced by call_operation; bounds not yet checked by the engine");
    let c = ExecutionContracts::from_json(&v, &lib).unwrap();
    let why: Vec<_> = c.unqualified().into_iter().map(|u| u.1).collect();
    assert_eq!(why, ["no evidence gathered under checked execution"; 2]);

    let (mut v, lib, ids) = section("checked");
    let q = v["top"][ids[0].to_string()].as_str().unwrap().to_string();
    // no evidence at all for one contract
    let mut none = v.clone();
    none["evidence"]
        .as_object_mut()
        .unwrap()
        .retain(|_, e| e["contract"] != q.as_str());
    let c = ExecutionContracts::from_json(&none, &lib).unwrap();
    assert_eq!(c.unqualified(), [(q.parse().unwrap(), "no evidence")]);
    // failures with no explanation do not qualify; explained, they do; so does a second, clean record
    v["evidence"]
        .as_object_mut()
        .unwrap()
        .retain(|_, e| e["contract"] != q.as_str());
    let failed = evidence(&q, "checked", 3, "");
    let k = id_of(&failed);
    v["evidence"][k] = failed;
    let c = ExecutionContracts::from_json(&v, &lib).unwrap();
    assert_eq!(
        c.unqualified(),
        [(q.parse().unwrap(), "unexplained failures")]
    );
    let explained = evidence(
        &q,
        "checked",
        3,
        "the three cases exceed result_bits; see DOMAINS.md",
    );
    let mut w = v.clone();
    let k = id_of(&explained);
    w["evidence"][k] = explained;
    assert!(ExecutionContracts::from_json(&w, &lib)
        .unwrap()
        .unqualified()
        .is_empty());
    // more evidence changes no contract id
    assert_eq!(w["contracts"], v["contracts"]);
}

/// A contract that only another contract calls is used, and one that nothing calls is not.
#[test]
fn a_contract_reached_only_through_a_call_is_used() {
    use qlm_alu::BigInt;
    use qlm_program::contract::{Contract, Contracts, Input, Limits, Type};
    use qlm_program::graph::Operation;
    use std::collections::BTreeMap;

    let (lib, ids) = library(&["program.josephus"]);
    let outer = lib.get(ids[0]).unwrap().clone();
    let inner = outer.graph.operations[0].clone();
    let contract = |op: &Operation, max: i64, calls: BTreeMap<_, _>| Contract {
        program: qlm_program::capability::id(op).unwrap(),
        inputs: vec![
            Input {
                kind: Type::Integer,
                min: BigInt::from(0),
                max: BigInt::from(max),
            };
            op.inputs.len()
        ],
        outputs: vec![Type::Integer; op.outputs.len()],
        limits: Limits {
            total_steps: 1000,
            result_bits: 256,
            work_bits: 1024,
            store_bits: 4096,
        },
        calls,
    };
    let mut held = Contracts::new();
    let called = held.insert(contract(&inner, 9, BTreeMap::new())).unwrap();
    let calls = [(held.get(called).unwrap().program, called)].into();
    let top = held.insert(contract(&outer, 9, calls)).unwrap();
    let load = |held: &Contracts| {
        let top = [(ids[0], top)].into();
        ExecutionContracts::new(&lib, "test".into(), held.clone(), top, BTreeMap::new())
    };
    let loaded = load(&held).unwrap();
    assert_eq!(loaded.contracts().len(), 2);
    assert_eq!(loaded.plan(ids[0]).unwrap().nested[0].id, called);

    // another contract for the called program, which no caller names
    let stray = held.insert(contract(&inner, 8, BTreeMap::new())).unwrap();
    let refusal = load(&held).unwrap_err();
    assert!(refusal.contains("used by no program") && refusal.contains(&stray.to_string()));
}
