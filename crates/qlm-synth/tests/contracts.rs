//! The request contracts of the `qlm-synth` binary, tested from outside: a bad request is refused
//! with an explicit error (exit code 1 and a message), never a panic, never a silent default.

use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Output, Stdio};

fn ex(inputs: Value, output: i64) -> Value {
    json!({"inputs": inputs, "memory": [], "output": output, "budget": 8, "size": 1})
}

/// r0 = r1 + r2 + 1, solvable in two nodes.
fn request() -> Value {
    let f = |a: i64, b: i64| ex(json!([[1, a], [2, b]]), a + b + 1);
    json!({
        "frame": {"data": 3, "constants": [0, 1]}, "ops": ["ADD", "SUB"], "read": false, "output": 0,
        "initial": [f(1, 2), f(5, 0)], "pool": [f(0, 7), f(3, 3), f(9, 4)],
        "plan": {"max_nodes": 3, "max_expansions_per_query": 1_000_000, "max_steps_per_query": 100_000_000,
                 "max_rounds": 10, "result_bits": 1024, "work_bits": 2048, "order": "halt_first"}
    })
}

fn run(request: &Value) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_qlm-synth"))
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(request.to_string().as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn solved(request: &Value) -> Value {
    let o = run(request);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let v: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["found"], json!(true), "{v}");
    v
}

/// Refused explicitly: exit code 1, a `qlm-synth:` message, no panic.
fn refused(request: &Value, what: &str) {
    let o = run(request);
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "{what}: {err}");
    assert!(err.starts_with("qlm-synth: "), "{what}: {err}");
    assert!(!err.contains("panicked"), "{what}: {err}");
}

fn with(path: &str, v: Value) -> Value {
    let mut r = request();
    *r.pointer_mut(path).unwrap() = v;
    r
}

fn with_library(entry: Value) -> Value {
    let mut r = request();
    r["library"] = json!([entry]);
    r
}

const STEPS: fn() -> Value = || json!({"base": 6, "per_unit": 4, "max": 1000});

#[test]
fn the_unmodified_request_is_accepted() {
    solved(&request());
}

// Finding 1
#[test]
fn a_library_entry_naming_a_register_outside_its_frame_is_refused() {
    for node in [
        json!(["ADD", 0, 0, 5, 0, 0, [1, 1, 1]]),    // an operand
        json!(["ADD", 5, 0, 0, 0, 0, [1, 1, 1]]),    // the destination
        json!(["ADD", 0, 0, 0, 0, 5, [1, 1, null]]), // a comparison
    ] {
        let frame = json!({"data": 1, "constants": []});
        refused(
            &with_library(json!({"frame": frame, "nodes": [node]})),
            "block",
        );
        refused(
            &with_library(json!({"frame": frame, "nodes": [node],
                "interface": {"inputs": [0], "output": 0, "steps": STEPS(), "memory": "none"}})),
            "operation",
        );
    }
}

// Finding 2
#[test]
fn an_example_input_must_be_a_data_register() {
    for (r, what) in [(7, "past the end"), (3, "a constant"), (-1, "negative")] {
        for set in ["initial", "pool"] {
            let mut q = request();
            q[set][0]["inputs"] = json!([[r, 5]]);
            refused(&q, what);
        }
    }
    refused(
        &with("/initial/0/inputs", json!([[1, 5], [1, 6]])),
        "the same register twice",
    );
}

// Finding 3, at the interface (the evaluators themselves: tests/call_parity.rs)
#[test]
fn a_library_program_that_writes_a_constant_is_refused() {
    let nodes = json!([["ADD", 1, 0, 1, 0, 0, [1, 1, 1]]]);
    let frame = json!({"data": 1, "constants": [1]});
    refused(
        &with_library(json!({"frame": frame, "nodes": nodes})),
        "block",
    );
    refused(
        &with_library(json!({"frame": frame, "nodes": nodes,
            "interface": {"inputs": [0], "output": 0, "steps": STEPS(), "memory": "none"}})),
        "operation",
    );
}

// Finding 6
#[test]
fn a_time_limit_must_be_a_finite_non_negative_number() {
    for bad in [json!(-1), json!(1e300), json!("600"), json!(null)] {
        let mut r = request();
        r["time_limit_secs"] = bad.clone();
        refused(&r, &bad.to_string());
    }
    for good in [json!(0.5), json!(600)] {
        let mut r = request();
        r["time_limit_secs"] = good;
        assert!(run(&r).status.success());
    }
}

#[test]
fn resource_limits_are_positive_and_representable() {
    for k in [
        "max_nodes",
        "max_expansions_per_query",
        "max_steps_per_query",
        "max_rounds",
        "result_bits",
        "work_bits",
    ] {
        refused(&with(&format!("/plan/{k}"), json!(0)), k);
    }
    refused(
        &with("/initial/0/budget", json!(u64::MAX)),
        "budget + 1 overflows",
    );
    refused(&with("/frame/data", json!(1u64 << 40)), "a frame too large");
    refused(&with("/frame/data", json!(0)), "no data register");
    refused(&with("/output", json!(3)), "output is a constant");
    refused(&with("/initial", json!([])), "no example");
}

#[test]
fn an_unknown_field_is_refused() {
    let mut r = request();
    r["libary"] = json!([]);
    refused(&r, "request");
    let mut r = request();
    r["plan"]["max_step_per_query"] = json!(1);
    refused(&r, "plan");
    let mut r = request();
    r["initial"][0]["step_budget"] = json!(1);
    refused(&r, "example");
}

/// L(x) = x + x, acquired form: one argument.
fn double() -> Value {
    json!({"frame": {"data": 2, "constants": [0, 1]}, "nodes": [["ADD", 0, 1, 1, 2, 2, [1, 1, 1]]],
           "interface": {"inputs": [1], "output": 0, "steps": STEPS(), "memory": "none"}})
}

/// L(x, y) = x + y + 1.
fn plus() -> Value {
    json!({"frame": {"data": 3, "constants": [0, 1]},
           "nodes": [["ADD", 0, 1, 2, 3, 3, [1, 1, 1]], ["ADD", 0, 0, 4, 3, 3, [2, 2, 2]]],
           "interface": {"inputs": [1, 2], "output": 0, "steps": STEPS(), "memory": "none"}})
}

/// A task acquired in one node by calling `op`: `out` of the inputs r1, r2, r3.
fn calling(op: Value, nodes: u64, out: fn(i64, i64, i64) -> i64) -> Value {
    let f = |a: i64, b: i64, c: i64| ex(json!([[1, a], [2, b], [3, c]]), out(a, b, c));
    let mut r = request();
    r["frame"] = json!({"data": 4, "constants": [0, 1]});
    r["ops"] = json!([]); // calls only: every answer comes through the library
    r["initial"] = json!([f(3, 5, 2), f(11, 2, 7), f(4, 9, 1)]);
    r["pool"] = json!([f(8, 1, 3), f(6, 6, 20), f(0, 13, 5)]);
    r["plan"]["max_nodes"] = json!(nodes);
    r["library"] = json!([op]);
    r
}

fn called(v: &Value) -> bool {
    v["program"]["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .any(|n| n[0] == json!("L0"))
}

/// The acquired program of `v` as a library entry with this interface.
fn as_entry(v: &Value, inputs: Value) -> Value {
    let mut e = v["program"].clone();
    e["interface"] = json!({"inputs": inputs, "output": 0, "steps": STEPS(), "memory": "none"});
    e
}

// Finding 4: an acquired program, with what it depends on, is a library entry as it stands.
#[test]
fn a_program_with_a_one_argument_call_reloads() {
    let a = solved(&calling(double(), 1, |x, _, _| 2 * x));
    assert!(called(&a));
    let b = solved(&calling(as_entry(&a, json!([1])), 1, |_, y, _| 2 * y));
    assert!(called(&b));
}

#[test]
fn a_program_with_a_two_argument_call_reloads() {
    let a = solved(&calling(plus(), 1, |x, y, _| x + y + 1));
    assert!(called(&a));
    let b = solved(&calling(as_entry(&a, json!([1, 2])), 1, |x, y, z| {
        let _ = x;
        y + z + 1
    }));
    assert!(called(&b));
}

#[test]
fn nested_calls_reload_through_four_levels() {
    // 2x, then 4x by calling it twice, then 16x, then 256x: four levels of acquired programs
    let a = solved(&calling(double(), 1, |x, _, _| 2 * x));
    let b = solved(&calling(as_entry(&a, json!([1])), 2, |x, _, _| 4 * x));
    let c = solved(&calling(as_entry(&b, json!([1])), 2, |x, _, _| 16 * x));
    let d = solved(&calling(as_entry(&c, json!([1])), 2, |x, _, _| 256 * x));
    assert!(called(&b) && called(&c) && called(&d));
}

#[test]
fn a_composed_program_is_reusable_as_a_block() {
    // a program that calls, offered as structure to copy (no interface): its operation comes too
    let a = solved(&calling(plus(), 1, |x, y, _| x + y + 1));
    let mut r = calling(a["program"].clone(), 1, |x, y, _| x + y + 1);
    r["plan"]["max_nodes"] = json!(1);
    let b = solved(&r);
    assert!(!b["program"]["operations"].as_array().unwrap().is_empty());
}

#[test]
fn a_call_without_its_operation_is_refused() {
    let nodes = json!([["L0", 0, 1, 2, 3, 3, [1, 1, 1]]]);
    refused(
        &with_library(json!({"frame": {"data": 3, "constants": [0, 1]}, "nodes": nodes})),
        "dangling call",
    );
    let a = solved(&calling(plus(), 1, |x, y, _| x + y + 1));
    let mut e = as_entry(&a, json!([1, 2]));
    e["operations"] = json!([double()]); // one argument, called with two
    refused(&with_library(e), "wrong argument count");
}

// Found while matching numerical domains: acceptance gave every register of a task without memory
// 64 bits in total, so larger values were refused (or the run panicked) though the search has them.
#[test]
fn acceptance_holds_every_value_the_search_can_hold() {
    let big = 1i64 << 40;
    let f = |a: i64, b: i64| ex(json!([[1, a], [2, b]]), a + b + 1);
    let mut r = request();
    r["initial"] = json!([f(big, 2), f(5, big)]);
    r["pool"] = json!([f(big, big), f(3, i64::MAX - 10), f(-big, 7), f(i64::MIN, 1)]);
    solved(&r);
}

#[test]
fn arithmetic_limits_cover_what_the_search_computes() {
    refused(&with("/plan/result_bits", json!(63)), "results of 64 bits");
    refused(
        &with("/plan/work_bits", json!(127)),
        "products of 64-bit values",
    );
    let mut r = request();
    r["plan"]["result_bits"] = json!(64);
    r["plan"]["work_bits"] = json!(128);
    solved(&r);
}

/// Two libraries whose programs both call their own "L0": merged, each keeps its own operation.
#[test]
fn merging_libraries_does_not_rebind_calls() {
    let a = solved(&calling(double(), 1, |x, _, _| 2 * x)); // its L0 is double
    let b = solved(&calling(plus(), 1, |x, y, _| x + y + 1)); // its L0 is plus
    for flip in [false, true] {
        let (p, q) = (a["program"].clone(), b["program"].clone());
        let library = if flip { json!([q, p]) } else { json!([p, q]) };
        // as blocks: one node budgeted, so each answer must come from the right block
        for out in [(|x, _, _| 2 * x) as fn(i64, i64, i64) -> i64, |x, y, _| {
            x + y + 1
        }] {
            let mut r = calling(double(), 1, out);
            r["library"] = library.clone();
            solved(&r);
        }
    }
    // as operations, in both orders: 2x needs a's, x + y + 1 needs b's
    let (p, q) = (as_entry(&a, json!([1])), as_entry(&b, json!([1, 2])));
    for library in [json!([p, q]), json!([q, p])] {
        for out in [(|x, _, _| 2 * x) as fn(i64, i64, i64) -> i64, |x, y, _| {
            x + y + 1
        }] {
            let mut r = calling(double(), 1, out);
            r["library"] = library.clone();
            solved(&r);
        }
    }
}

fn wrap(inner: Value) -> Value {
    json!({"frame": {"data": 2, "constants": []}, "nodes": [["L0", 0, [1], null, 0, 0, [1, 1, 1]]],
           "operations": [inner], "interface": {"inputs": [1], "output": 0, "steps": STEPS(), "memory": "none"}})
}

/// Nesting is bounded explicitly: accepted to a depth, then refused, never a stack overflow.
#[test]
fn nesting_depth_is_bounded() {
    let mut e = double();
    for _ in 0..8 {
        e = wrap(e);
    }
    solved(&calling(e, 1, |x, _, _| 2 * x));
    let mut e = double();
    for _ in 0..100 {
        e = wrap(e); // beyond what the JSON reader or the engine accepts
    }
    refused(&with_library(e), "too deep");
}

/// L(s, k): the cell reached from s after k reads; declares that it reads memory.
fn hops() -> Value {
    json!({"frame": {"data": 3, "constants": [0, 1]},
           "nodes": [["LOAD", 0, 1, 1, 2, 3, [null, 2, 1]], ["SUB", 2, 2, 4, 2, 3, [null, 3, 2]],
                     ["ADD", 1, 0, 3, 2, 3, [null, 3, 0]]],
           "interface": {"inputs": [1, 2], "output": 0, "steps": STEPS(), "memory": "read_only"}})
}

#[test]
fn memory_access_survives_reload_and_must_be_declared() {
    let f = |s: i64, k: i64, memory: Value, out: i64| json!({"inputs": [[1, s], [2, k]], "memory": memory, "output": out, "budget": 8, "size": 1});
    let m = || json!([3, 0, 4, 2, 1]); // 0 -> 3 -> 2 -> 4 -> 1 -> 0
    let mut r = calling(hops(), 1, |_, _, _| 0);
    r["read"] = json!(true);
    r["initial"] = json!([f(0, 2, m(), 2), f(3, 2, m(), 4), f(4, 3, m(), 3)]);
    r["pool"] = json!([f(1, 1, m(), 0), f(2, 4, m(), 3)]);
    let a = solved(&r);
    assert!(called(&a));
    let saved = &a["program"]["operations"][0]["interface"]["memory"];
    assert_eq!(saved, &json!("read_only"));
    // the acquired program, reloaded as an operation that declares its transitive access
    let mut e = as_entry(&a, json!([1, 2]));
    let mut again = r.clone();
    again["library"] = json!([e]);
    refused(&again, "calls a reader without declaring it");
    e["interface"]["memory"] = json!("read_only");
    again["library"] = json!([e]);
    assert!(called(&solved(&again)));
    // undeclared, unknown, and a task that may not read
    let mut bad = hops();
    bad["interface"]["memory"] = json!("none");
    again["library"] = json!([bad]);
    refused(&again, "reads without declaring it");
    bad["interface"]["memory"] = json!("write");
    again["library"] = json!([bad]);
    refused(&again, "unknown access");
    r["read"] = json!(false);
    refused(&r, "a task that may not read");
}

/// Libraries made by different learners, merged as files: reloaded whole, and used from the store.
#[test]
fn capabilities_merge_and_are_used_from_the_store() {
    use qlm_synth::json::{capabilities, merge};
    let a = solved(&calling(plus(), 1, |x, y, _| x + y + 1));
    let lib = |v: Vec<Value>| json!({"library": v});
    let m1 = merge(&[lib(vec![double()])]).unwrap();
    let m2 = merge(&[lib(vec![as_entry(&a, json!([1, 2])), plus()])]).unwrap();
    let store = |m: &Value| json!({"capabilities": m["capabilities"]});
    let ab = merge(&[store(&m1), store(&m2)]).unwrap();
    let ba = merge(&[store(&m2), store(&m1), store(&m2)]).unwrap();
    assert_eq!(ab["capabilities"], ba["capabilities"]);
    assert_eq!(ab["capabilities"].as_object().unwrap().len(), 3); // double, plus, the program over plus
    assert_eq!(capabilities(&ab).unwrap(), capabilities(&ba).unwrap());
    // the text form carries the same identities
    let text: Value = serde_json::from_str(&ab.to_string()).unwrap();
    assert_eq!(capabilities(&text).unwrap(), capabilities(&ab).unwrap());
    let ids = [&m1["ids"][0], &m2["ids"][0], &m2["ids"][1]];
    for (id, out) in [
        (ids[0], (|x, _, _| 2 * x) as fn(i64, i64, i64) -> i64),
        (ids[1], |x, y, _| x + y + 1),
        (ids[2], |x, y, _| x + y + 1),
    ] {
        let mut r = calling(json!({"capability": id}), 1, out);
        r["capabilities"] = ab["capabilities"].clone();
        assert!(called(&solved(&r)));
    }
    let mut r = calling(json!({"capability": "0".repeat(64)}), 1, |x, _, _| x);
    r["capabilities"] = ab["capabilities"].clone();
    refused(&r, "unresolved");
    let mut broken = ab["capabilities"].clone();
    let dep = m2["ids"][1].as_str().unwrap();
    broken.as_object_mut().unwrap().remove(dep);
    r["capabilities"] = broken;
    refused(&r, "a dependency is missing");
}
