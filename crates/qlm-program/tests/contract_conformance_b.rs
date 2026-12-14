//! The shared conformance cases for execution contracts, part B
//! (`tests/fixtures/execution-contract-conformance-b-v1.json`): limits, nested refusals and remembered results. The
//! file is written in Python from the written rules (DOMAIN-CONTRACT-DRAFT.md sections 2, 3 and 6) with no engine in
//! the loop. Its budgets are relative to T, a call's logical steps when run fresh with ample limits, which this
//! reader measures with the engine's executor; bit limits are relative to the contract's. So no verdict assumes the
//! engine's step or bit accounting, and the same file holds any reader of the contract (LARQL, VINDEX).

use qlm_alu::{BigInt, Value};
use qlm_program::capability::id;
use qlm_program::capability::json::operation_from_json;
use qlm_program::contract::json::contract;
use qlm_program::contract::plan::Plan;
use qlm_program::contract::{ContractId, Contracts, Outcome};
use qlm_program::exec::{call_checked_under, BitLimits, Receipt, Remembered, Work};
use qlm_program::graph::Operation;
use serde_json::{json, Value as Json};
use std::collections::HashMap;

fn file(path: &str) -> Json {
    let path = format!("{}/{path}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// A scenario's contracts, resolved: each label's operation, plan and `total_steps`.
struct Resolved {
    ops: HashMap<String, Operation>,
    plans: HashMap<String, Plan>,
    total: HashMap<String, u64>,
}

fn resolve(contracts: &Json, library: &Json) -> Resolved {
    let specs = contracts.as_object().unwrap();
    let (mut ids, mut ops) = (HashMap::<String, ContractId>::new(), HashMap::new());
    let mut all = Contracts::new();
    // a contract after the contracts its `calls` name
    while ids.len() < specs.len() {
        let before = ids.len();
        for (label, spec) in specs {
            let ready = (spec["calls"].as_object().unwrap().values())
                .all(|l| ids.contains_key(l.as_str().unwrap()));
            if ids.contains_key(label) || !ready {
                continue;
            }
            let name = spec["program"].as_str().unwrap();
            let op = operation_from_json(&library["capabilities"][name]["operation"]).unwrap();
            let mut record = spec.clone();
            record["format"] = json!("execution-contract/1");
            record["program"] = json!(id(&op).unwrap().to_string());
            let calls: serde_json::Map<String, Json> = (spec["calls"].as_object().unwrap().iter())
                .map(|(p, l)| {
                    let inner =
                        operation_from_json(&library["capabilities"][p]["operation"]).unwrap();
                    (
                        id(&inner).unwrap().to_string(),
                        json!(ids[l.as_str().unwrap()].to_string()),
                    )
                })
                .collect();
            record["calls"] = Json::Object(calls);
            let c = contract(&record, 64).unwrap_or_else(|e| panic!("{label}: {e:?}"));
            ids.insert(label.clone(), all.insert(c).unwrap());
            ops.insert(label.clone(), op);
        }
        assert!(ids.len() > before, "the contracts' calls form a cycle");
    }
    let mut out = Resolved {
        ops,
        plans: HashMap::new(),
        total: HashMap::new(),
    };
    for (label, cid) in &ids {
        let plan = Plan::new(&all, *cid, &out.ops[label]).unwrap();
        out.total
            .insert(label.clone(), plan.contract.limits.total_steps);
        out.plans.insert(label.clone(), plan);
    }
    out
}

fn args(v: &Json) -> Vec<Value> {
    (v.as_array().unwrap().iter())
        .map(|a| Value::Int(a.as_str().unwrap().parse::<BigInt>().unwrap()))
        .collect()
}

impl Resolved {
    fn call(
        &self,
        label: &str,
        a: &[Value],
        bits: BitLimits,
        m: &mut Remembered,
        w: &mut Work,
    ) -> Receipt {
        call_checked_under(&self.ops[label], &self.plans[label], a, bits, m, w)
    }

    /// T: the logical steps of a fresh call with ample limits (it must succeed).
    fn t(&self, label: &str, a: &[Value]) -> u64 {
        let mut w = Work::new(self.total[label]);
        let r = self.call(label, a, BitLimits::NONE, &mut Remembered::new(0), &mut w);
        assert_eq!(
            r.outcome.name(),
            "success",
            "T of {label} {a:?}: {:?}",
            r.outcome
        );
        r.logical_steps
    }

    fn budget(&self, b: &Json, first: &str) -> u64 {
        if b.get("ample").is_some() {
            return self.total[first];
        }
        let ts: u64 = (b["t"].as_array().unwrap().iter())
            .map(|t| self.t(t[0].as_str().unwrap(), &args(&t[1])))
            .sum();
        let plus: i64 = b["plus"].as_str().unwrap().parse().unwrap();
        (ts as i64 + plus) as u64
    }
}

fn bits(v: Option<&Json>) -> BitLimits {
    let get = |k: &str| {
        (v.and_then(|v| v.get(k))).map_or(u64::MAX, |x| x.as_str().unwrap().parse().unwrap())
    };
    BitLimits {
        result_bits: get("result_bits"),
        work_bits: get("work_bits"),
        store_bits: get("store_bits"),
    }
}

#[test]
fn every_call_has_the_outcome_the_shared_cases_say() {
    let file_b = file("tests/fixtures/execution-contract-conformance-b-v1.json");
    let library = file("../qlm-synth/tests/fixtures/curriculum001-library.json");
    assert_eq!(file_b["format"], "execution-contract-conformance/1");
    let scenarios = file_b["scenarios"].as_array().unwrap();
    assert!(scenarios.len() >= 10);
    let mut checked = 0;
    for s in scenarios {
        let name = s["name"].as_str().unwrap();
        let r = resolve(&s["contracts"], &library);
        let mut memory = Remembered::new(64);
        let mut works: HashMap<String, Work> = HashMap::new();
        for (k, st) in s["steps"].as_array().unwrap().iter().enumerate() {
            let at = format!("{name}, step {k}");
            let label = st["call"].as_str().unwrap();
            let a = args(&st["args"]);
            let wname = st["work"].as_str().unwrap();
            if !works.contains_key(wname) {
                let limit = r.budget(&s["works"][wname], label);
                works.insert(wname.to_string(), Work::new(limit));
            }
            // T is a success's measure: taken only where the expectation uses it
            let fresh_t = (st["expect"]["logical"] == "T").then(|| r.t(label, &a).to_string());
            let got = r.call(
                label,
                &a,
                bits(st.get("caller_bits")),
                &mut memory,
                works.get_mut(wname).unwrap(),
            );
            let e = &st["expect"];
            assert_eq!(
                got.outcome.name(),
                e["outcome"].as_str().unwrap(),
                "{at}: {:?}",
                got.outcome
            );
            if let Some(l) = e.get("limit") {
                let Outcome::Exhausted(limit) = got.outcome else {
                    unreachable!()
                };
                assert_eq!(limit.name(), l.as_str().unwrap(), "{at}");
            }
            if let Some(i) = e.get("argument") {
                let arg = match got.outcome {
                    Outcome::OutsideDomain { argument } => argument,
                    _ => unreachable!(),
                };
                assert_eq!(arg as u64, i.as_u64().unwrap(), "{at}");
            }
            if let Some(rem) = e.get("remembered") {
                assert_eq!(got.remembered, rem.as_bool().unwrap(), "{at}");
            }
            if let Some(l) = e.get("logical") {
                let want = if l == "T" {
                    fresh_t.clone().unwrap()
                } else {
                    l.as_str().unwrap().to_string()
                };
                assert_eq!(got.logical_steps.to_string(), want, "{at}: logical steps");
            }
            if let Some(x) = e.get("executed") {
                assert_eq!(
                    got.executed_steps.to_string(),
                    x.as_str().unwrap(),
                    "{at}: executed steps"
                );
            }
            match e.get("path").and_then(Json::as_str) {
                Some("nonempty") => assert!(!got.path.is_empty(), "{at}: no path"),
                Some(other) => panic!("{at}: path {other}"),
                None => assert!(got.path.is_empty(), "{at}: path {:?}", got.path),
            }
            checked += 1;
        }
    }
    assert!(checked >= 30, "{checked}");
}
