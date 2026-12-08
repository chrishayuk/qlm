//! `json::run_request` is the binary's path: on the recorded requests of `fixtures/requests.json`
//! (graph search, calls, the capability store, a spent budget, term search, stages) its result equals
//! what the binary printed before the function existed, and what the binary prints now, apart from
//! the wall-clock field `secs`. `json::merge` likewise equals `qlm-synth merge FILE...`. A malformed
//! request is an error; a spent budget or a cancellation is a result that says so.

use qlm_synth::json::{merge, run_request};
use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/requests.json")).unwrap()
}

fn no_secs(v: &Value) -> Value {
    match v {
        Value::Object(m) => (m.iter())
            .filter(|(k, _)| k.as_str() != "secs")
            .map(|(k, x)| (k.clone(), no_secs(x)))
            .collect::<serde_json::Map<_, _>>()
            .into(),
        Value::Array(a) => a.iter().map(no_secs).collect(),
        _ => v.clone(),
    }
}

fn binary(args: &[&str], stdin: &str) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_qlm-synth"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    input.write_all(stdin.as_bytes()).unwrap();
    drop(input);
    let o = child.wait_with_output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8(o.stdout).unwrap()
}

fn run(request: &Value) -> Result<Value, String> {
    run_request(request, Arc::new(AtomicBool::new(false)))
}

#[test]
fn run_request_equals_the_recorded_binary_output() {
    let doc = fixture();
    let requests = doc["requests"].as_array().unwrap();
    assert_eq!(requests.len(), 7);
    for r in requests {
        let got = run(&r["request"]).unwrap();
        assert!(got["secs"].as_f64().is_some(), "{}", r["name"]);
        assert_eq!(no_secs(&got), r["expected"], "{}", r["name"]);
    }
}

#[test]
fn the_binary_prints_what_run_request_returns() {
    for r in fixture()["requests"].as_array().unwrap() {
        let text = binary(&["-"], &r["request"].to_string());
        let printed: Value = serde_json::from_str(&text).unwrap();
        let mut got = run(&r["request"]).unwrap();
        // the same text apart from the wall-clock field
        got["secs"] = printed["secs"].clone();
        assert_eq!(text, format!("{got}\n"), "{}", r["name"]);
    }
}

#[test]
fn merge_equals_the_recorded_and_the_live_binary() {
    let dir = std::env::temp_dir().join(format!("qlm-synth-merge-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (i, m) in fixture()["merges"].as_array().unwrap().iter().enumerate() {
        let docs = m["documents"].as_array().unwrap();
        let got = merge(docs).unwrap();
        assert_eq!(got, m["expected"]);
        let files: Vec<String> = (docs.iter().enumerate())
            .map(|(j, d)| {
                let f = dir.join(format!("{i}-{j}.json"));
                std::fs::write(&f, d.to_string()).unwrap();
                f.to_string_lossy().into_owned()
            })
            .collect();
        let mut args = vec!["merge"];
        args.extend(files.iter().map(String::as_str));
        assert_eq!(binary(&args, ""), format!("{got}\n"));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_malformed_request_is_an_error() {
    let good = fixture()["requests"][0]["request"].clone();
    let mut unknown = good.clone();
    unknown["surprise"] = json!(1);
    let mut no_plan = good.clone();
    no_plan.as_object_mut().unwrap().remove("plan");
    let mut bad_op = good.clone();
    bad_op["ops"] = json!(["NOPE"]);
    let mut bad_time = good.clone();
    bad_time["time_limit_secs"] = json!(-1);
    for (what, r) in [
        ("not an object", json!([1, 2])),
        ("an unknown field", unknown),
        ("no plan", no_plan),
        ("an unknown operation", bad_op),
        ("a negative time limit", bad_time),
    ] {
        let e = run(&r).expect_err(what);
        assert!(!e.is_empty(), "{what}");
    }
    let e = merge(&[json!({"library": [{"frame": {}}]})]).expect_err("a malformed entry");
    assert!(!e.is_empty());
}

#[test]
fn an_exceeded_budget_is_a_result_that_says_so() {
    let r = (fixture()["requests"].as_array().unwrap().iter())
        .find(|r| r["name"] == "graph_out_of_budget")
        .unwrap()["request"]
        .clone();
    let got = run(&r).unwrap();
    assert_eq!(got["found"], json!(false));
    assert_eq!(got["program"], Value::Null);
    let queries = got["queries"].as_array().unwrap();
    assert!(!queries.is_empty());
    assert!(queries.iter().all(|q| q["status"] == "out_of_budget"));
}

#[test]
fn a_cancellation_is_a_result_that_says_so() {
    let doc = fixture();
    let by = |n: &str| {
        (doc["requests"].as_array().unwrap().iter())
            .find(|r| r["name"] == n)
            .unwrap()["request"]
            .clone()
    };
    // cancelled by the caller before it starts
    let cancelled = || Arc::new(AtomicBool::new(true));
    let g = run_request(&by("graph"), cancelled()).unwrap();
    assert_eq!(g["found"], json!(false));
    assert_eq!(g["queries"][0]["status"], "cancelled");
    // by its own time limit, on a search that would otherwise run for a very long time: the flag
    // passed in is set
    let mut long = by("graph");
    long["plan"]["max_nodes"] = json!(9);
    long["plan"]["max_expansions_per_query"] = json!(1u64 << 50);
    long["plan"]["max_steps_per_query"] = json!(1u64 << 60);
    for (i, e) in (long["pool"].as_array_mut().unwrap().iter_mut()).enumerate() {
        e["output"] = json!(7919 * (i as i64 + 3) * (i as i64 + 5) - 1);
    }
    long["time_limit_secs"] = json!(0.05);
    let flag = Arc::new(AtomicBool::new(false));
    let g = run_request(&long, Arc::clone(&flag)).unwrap();
    assert_eq!(g["found"], json!(false));
    assert_eq!(
        g["queries"].as_array().unwrap().last().unwrap()["status"],
        "cancelled"
    );
    assert!(flag.load(Ordering::Relaxed));
    // a time limit not reached leaves the flag alone
    let flag = Arc::new(AtomicBool::new(false));
    let g = run_request(&by("graph_reuse_first_timed"), Arc::clone(&flag)).unwrap();
    assert_eq!(g["found"], json!(true));
    assert!(!flag.load(Ordering::Relaxed));
}
