//! A checkpoint's capabilities are held to its execution contracts wherever they are offered: the composition's
//! numeric read, the library ([`ModelLibrary::invocable`]) and the Capability nodes the cycle and `invoke` address
//! ([`capability_candidates`]). One rule ([`ExecutionContracts::hold`]): a capability with a contract runs in the
//! checked executor; one without is refused by name, never run on its declared domain. Without contracts nothing
//! changes (unchecked, on the declared domain).
mod cycle_support;
use cycle_support::*;
use qlm_alu::{Alu, Value};
use qlm_block::canonical::{canonical, sha256_hex};
use qlm_block::capability_address::capability_candidates;
use qlm_block::execution_contracts::{ExecutionContracts, EVIDENCE_FORMAT};
use qlm_block::{Domain, ModelLibrary};
use qlm_program::capability::json::operation_from_json;
use qlm_program::capability::{Id, Library};
use qlm_program::contract::Outcome;
use serde_json::{json, Value as Json};

fn file(path: &str) -> Json {
    let path = format!("{}/{path}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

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

/// Contracts for quotient and multiply (inputs 0..=200, divisor from 1), none for add.
fn contracts(lib: &ModelLibrary, ids: &[Id]) -> ExecutionContracts {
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
    let ev = |c: &str| {
        json!({"format": EVIDENCE_FORMAT, "contract": c, "coverage": "every input", "cases": "1", "right": "1",
            "failures": [], "failure_count": "0", "failure_explanation": "", "reference": "test", "data": "0".repeat(64),
            "drawn": "all inputs of the box", "most_steps": "1", "most_steps_at": ["0", "1"], "nested": "none",
            "engine": "test", "enforcement": "checked"})
    };
    let id = |v: &Json| sha256_hex(canonical(v).unwrap().as_bytes());
    let (eq, em) = (ev(&q.0), ev(&m.0));
    let v = json!({"version": 1, "policy": "execution-qualification/1",
        "top": {ids[0].to_string(): q.0, ids[1].to_string(): m.0},
        "contracts": {q.0.clone(): q.1, m.0.clone(): m.1},
        "evidence": {id(&eq): eq, id(&em): em}});
    ExecutionContracts::from_json(&v, lib).unwrap()
}

fn int(v: i64) -> Value {
    Value::Int(v.into())
}

#[test]
fn the_library_offers_every_capability_under_its_contract_or_refuses_it() {
    let names = [
        "arithmetic.quotient",
        "arithmetic.multiply",
        "arithmetic.add",
    ];
    let (lib, ids) = library(&names);
    let alu = Alu::new(qlm_alu::Limits::bounded(4096, 65536));
    // without contracts: unchanged, unchecked on the declared domain
    let m = lib
        .invocable(
            ids[1],
            "multiply",
            Domain::NonNegativeIntegers,
            1 << 16,
            1 << 12,
        )
        .unwrap();
    assert!(m.contract.is_none());
    assert!(lib.execution_contracts().is_none());
    let unchecked = m.apply_outcome(&[int(300), int(2)], &alu, u64::MAX);
    assert_eq!(
        (unchecked.outcome, unchecked.contract),
        (Outcome::Success(vec![int(600)]), None)
    );

    let c = contracts(&lib, &ids);
    let held = lib.clone().with_execution_contracts(c.clone()).unwrap();
    for (i, n) in names.iter().enumerate().take(2) {
        let cap = held
            .invocable(ids[i], n, Domain::Any, 1 << 16, 1 << 12)
            .unwrap();
        assert_eq!(cap.contract.as_ref().map(|p| p.id), Some(c.top()[&ids[i]]));
    }
    // the same call is now checked: 300 is outside multiply's contract box (0..=200); the declared domain is not
    // consulted
    let m = held
        .invocable(ids[1], "multiply", Domain::Any, 1 << 16, 1 << 12)
        .unwrap();
    let checked = m.apply_outcome(&[int(300), int(2)], &alu, u64::MAX);
    assert!(
        matches!(checked.outcome, Outcome::OutsideDomain { .. }),
        "{:?}",
        checked.outcome
    );
    assert_eq!(checked.contract, Some(c.top()[&ids[1]]));
    // what the cycle and invoke call (`apply_within`) is the same checked application: no value
    assert_eq!(m.apply_within(&[int(300), int(2)], &alu, u64::MAX).0, None);
    assert_eq!(
        m.apply_within(&[int(30), int(2)], &alu, u64::MAX).0,
        Some(int(60))
    );
    // a capability the contracts do not cover is refused by name, never offered unchecked
    let e = held
        .invocable(ids[2], "add", Domain::Any, 1 << 16, 1 << 12)
        .unwrap_err();
    assert!(e.contains("has no execution contract"), "{e}");
}

#[test]
fn contracts_for_programs_the_library_does_not_hold_are_refused() {
    let (lib, ids) = library(&["arithmetic.quotient", "arithmetic.multiply"]);
    let c = contracts(&lib, &ids);
    let (other, _) = library(&["arithmetic.add"]);
    let e = other.with_execution_contracts(c).unwrap_err();
    assert!(e.contains("is not in this library"), "{e}");
}

/// The Capability nodes the cycle and `invoke` address: callable ones carry their contracts; a capability the
/// contracts do not cover is not callable, with the reason (named, not dropped).
#[test]
fn capability_nodes_are_held_to_their_contracts() {
    let names = [
        "arithmetic.quotient",
        "arithmetic.multiply",
        "arithmetic.add",
    ];
    let (lib, ids) = library(&names);
    let c = contracts(&lib, &ids);
    let held = lib.clone().with_execution_contracts(c.clone()).unwrap();
    let (mut g, _) = graph();
    let nodes = held.write_nodes(&mut g).unwrap();
    let plain = capability_candidates(&g, &lib, None, Domain::Any, 1 << 16, 1 << 12).unwrap();
    assert!(plain.caps.iter().all(|c| c.contract.is_none()));
    assert!(plain
        .not_callable
        .iter()
        .all(|(_, e)| !e.contains("execution contract")));
    let cands = capability_candidates(&g, &held, None, Domain::Any, 1 << 16, 1 << 12).unwrap();
    for cap in &cands.caps {
        assert_eq!(
            cap.contract.as_ref().map(|p| p.id),
            c.top().get(&cap.id).copied()
        );
        assert!(cap.contract.is_some());
    }
    let add = (nodes.iter().copied())
        .find(|&n| g.model_ref(n) == Some(qlm_block::model_library::model_ref(ids[2])))
        .unwrap();
    assert!(plain.nodes.contains(&add), "callable without contracts");
    assert!(!cands.nodes.contains(&add));
    assert!(cands
        .not_callable
        .iter()
        .any(|(n, e)| *n == add && e.contains("has no execution contract")));
    assert_eq!(cands.caps.len(), 2);
}

/// `Sections::library` is the library as executed: held to the checkpoint's contracts when it has them.
#[test]
fn the_checkpoint_library_as_executed_is_held() {
    let (lib, ids) = library(&["arithmetic.quotient", "arithmetic.multiply"]);
    let c = contracts(&lib, &ids);
    let s = qlm_block::Sections {
        capabilities: Some(lib.clone()),
        execution_contracts: Some(c.clone()),
        ..Default::default()
    };
    let l = s.library().unwrap().unwrap();
    assert_eq!(l.execution_contracts().map(|x| (**x).clone()), Some(c));
    let s = qlm_block::Sections {
        capabilities: Some(lib),
        ..Default::default()
    };
    assert!(s
        .library()
        .unwrap()
        .unwrap()
        .execution_contracts()
        .is_none());
}
