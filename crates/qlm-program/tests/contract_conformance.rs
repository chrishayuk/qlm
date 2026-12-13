//! The shared conformance cases for execution contracts, part A (`tests/fixtures/execution-contract-conformance-v1.json`):
//! reading, identity and the check of a call's arguments. The file is written in Python from the written rules,
//! with no engine in the loop, and is the same file other readers of the contract (LARQL, VINDEX) are held to.

use qlm_alu::{BigInt, Value};
use qlm_program::contract::json::contract;
use qlm_program::contract::{ContractError, Malformed, Outcome};
use serde_json::Value as Json;

fn cases() -> Json {
    let path = format!(
        "{}/tests/fixtures/execution-contract-conformance-v1.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The kind of refusal the file's `why` names.
fn why(e: &ContractError) -> &'static str {
    match e {
        ContractError::Shape(m) if m.ends_with("must be a string") => "integer text",
        ContractError::Shape(_) => "shape",
        ContractError::UnknownField(_) => "unknown field",
        ContractError::MissingField(_) => "missing field",
        ContractError::Format(_) => "format",
        ContractError::Integer { .. } => "integer text",
        ContractError::LimitTooLarge { .. } => "limit too large",
        ContractError::BadId(_) => "id",
        ContractError::Type(_) => "type",
        ContractError::EmptyRange { .. } => "empty range",
        _ => "other",
    }
}

#[test]
fn every_record_is_read_or_refused_as_the_shared_cases_say() {
    let file = cases();
    assert_eq!(file["format"], "execution-contract-conformance/1");
    let records = file["records"].as_array().unwrap();
    assert!(records.len() >= 50);
    for r in records {
        let name = r["name"].as_str().unwrap();
        let read = contract(&r["record"], 64);
        match r["read"].as_str().unwrap() {
            "ok" => {
                let c = read.unwrap_or_else(|e| panic!("{name}: {e:?}"));
                assert_eq!(c.id().to_string(), r["id"].as_str().unwrap(), "{name}");
                assert_eq!(c.canonical(), r["canonical"].as_str().unwrap(), "{name}");
            }
            "refused" => {
                let e = read.expect_err(name);
                assert_eq!(why(&e), r["why"].as_str().unwrap(), "{name}: {e:?}");
            }
            other => panic!("{name}: {other}"),
        }
    }
}

fn value(v: &Json) -> Value {
    let int = |s: &Json| s.as_str().unwrap().parse::<BigInt>().unwrap();
    if let Some(i) = v.get("integer") {
        Value::Int(int(i))
    } else if let Some(b) = v.get("truth") {
        Value::Bool(b.as_bool().unwrap())
    } else {
        let r = v["rational"].as_array().unwrap();
        Value::from_ratio(qlm_alu::BigRational::new(int(&r[0]), int(&r[1])))
    }
}

#[test]
fn every_call_is_admitted_or_refused_as_the_shared_cases_say() {
    let file = cases();
    let calls = file["calls"].as_array().unwrap();
    assert!(calls.len() >= 20);
    for c in calls {
        let name = c["name"].as_str().unwrap();
        let k = contract(&c["contract"], 64).unwrap();
        assert_eq!(
            k.id().to_string(),
            c["contract_id"].as_str().unwrap(),
            "{name}"
        );
        let args: Vec<Value> = c["args"].as_array().unwrap().iter().map(value).collect();
        let got = match k.admit(&args) {
            Ok(()) => serde_json::json!("ok"),
            Err(Outcome::OutsideDomain { argument }) => {
                serde_json::json!({"outside domain": argument})
            }
            Err(Outcome::Malformed(Malformed::Arity { .. })) => {
                serde_json::json!({"malformed call": "arity"})
            }
            Err(Outcome::Malformed(Malformed::NotInteger { argument })) => {
                serde_json::json!({"malformed call": {"not integer": argument}})
            }
            Err(other) => panic!("{name}: {other:?}"),
        };
        assert_eq!(got, c["admit"], "{name}");
    }
}
