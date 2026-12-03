//! The JSON interface: requests are parsed strictly, results carry the program and the queries.

use qlm_synth::json::{node_json, parse_request, result_json};
use qlm_synth::refine::acquire;
use qlm_synth::space::Space;
use serde_json::{json, Value};

fn ex(a: i64, b: i64) -> Value {
    json!({"inputs": [[1, a], [2, b]], "memory": [], "output": a + b + 1, "budget": 8, "size": 1})
}

fn request() -> Value {
    json!({
        "frame": {"data": 3, "constants": [0, 1]}, "ops": ["ADD", "SUB"], "read": false, "output": 0,
        "initial": [ex(1, 2), ex(5, 0)], "pool": [ex(0, 7), ex(3, 3), ex(9, 4)],
        "plan": {"max_nodes": 3, "max_expansions_per_query": 10_000_000, "max_steps_per_query": 1_000_000_000, "max_rounds": 10,
                 "result_bits": 1024, "work_bits": 2048, "order": "halt_first"}
    })
}

#[test]
fn round_trip() {
    let req = parse_request(&request()).unwrap();
    assert_eq!(req.time_limit, None);
    let space = Space::new(&req.task).unwrap();
    let a = acquire(&req.task, &space, &req.initial, &req.pool, req.plan, None).unwrap();
    let out = result_json(&req.task, &a, 0.5).unwrap();
    assert_eq!(out["found"], json!(true));
    let nodes = out["program"]["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), a.program.as_ref().unwrap().nodes.len());
    assert_eq!(
        out["program"]["nodes"],
        node_json(a.program.as_ref().unwrap(), &req.task.frame).unwrap()
    );
    assert!(out["program"]["rules"][0]
        .as_str()
        .unwrap()
        .starts_with("IF start THEN"));
    assert!(out["queries"]
        .as_array()
        .unwrap()
        .iter()
        .all(|q| q["expansions"].as_u64().is_some()));
}

#[test]
fn strict_parsing() {
    for (path, bad) in [
        ("ops", json!(["ADD", "FROB"])),
        ("output", json!(-1)),
        ("read", json!("yes")),
        (
            "initial",
            json!([{"inputs": [[1]], "memory": [], "output": 0, "budget": 1, "size": 1}]),
        ),
    ] {
        let mut r = request();
        r[path] = bad;
        assert!(parse_request(&r).is_err(), "{path}");
    }
    let mut r = request();
    r.as_object_mut().unwrap().remove("plan");
    assert!(parse_request(&r).unwrap_err().contains("plan"));
}
