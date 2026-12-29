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
    let out = result_json(&req.task, &space, &a, 0.5).unwrap();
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
    // the size of the space searched: here instructions only
    assert_eq!(
        out["space"],
        json!({"actions": space.actions.len(), "controls": space.controls.len(),
               "blocks": 0, "calls": 0, "windowed_calls": 0})
    );
    // and a result holds nothing else but what it did
    let mut keys: Vec<&str> = (out.as_object().unwrap().keys())
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    let known = [
        "examples_used",
        "found",
        "program",
        "queries",
        "secs",
        "space",
    ];
    assert_eq!(keys, known);
}

#[test]
fn the_result_gives_the_size_of_the_space_searched() {
    // a promoted reader of one cell, offered with windows, restricted and not: the result's
    // `space` is what the space holds, and differs by exactly the windowed calls removed
    let reader = json!({
        "frame": {"data": 2, "constants": []},
        "nodes": [["LOAD", 1, 0, 0, 0, 0, [1, 1, 1]]],
        "interface": {"inputs": [0], "output": 1, "steps": {"base": 4, "per_unit": 0, "max": 4},
                      "memory": "read_only"}
    });
    let sizes = |windows: Value| {
        let mut r = request();
        r["read"] = json!(true);
        r["library"] = json!([reader]);
        r["calls"] = json!({ "windows": windows });
        r["plan"]["max_nodes"] = json!(1);
        let req = parse_request(&r).unwrap();
        let (library, operations) = (&req.library, &req.operations);
        let space =
            Space::build_within(&req.task, library, operations, req.offer, &req.windows).unwrap();
        let a = acquire(&req.task, &space, &req.initial, &req.pool, req.plan, None).unwrap();
        let out = result_json(&req.task, &space, &a, 0.0).unwrap();
        assert_eq!(out["space"]["actions"], json!(space.actions.len()));
        assert_eq!(out["space"]["controls"], json!(space.controls.len()));
        assert_eq!(out["space"]["blocks"], json!(0));
        let count = |key: &str| out["space"][key].as_u64().unwrap();
        (count("actions"), count("calls"), count("windowed_calls"))
    };
    // 3 data registers, 2 constants; one result, one argument: 15 calls for each window
    let (none, plain, zero) = sizes(json!(false));
    assert_eq!((plain, zero), (15, 0));
    let (all, plain, windowed) = sizes(json!(true));
    assert_eq!((plain, windowed), (15, 15 * 125));
    assert_eq!(all, none + 15 * 125);
    // the examples set r1 and r2: two registers for the length
    let tight = json!({"base": "constants", "stride": "constants", "len": "inputs"});
    let (kept, plain, windowed) = sizes(tight);
    assert_eq!((plain, windowed), (15, 15 * 2 * 2 * 2));
    assert_eq!(kept, none + 15 * 8);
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

/// A node naming an operation that is not binary is refused when read, not when run (review F7d).
#[test]
fn a_node_naming_a_unary_operation_is_refused() {
    let doc = |op: &str| {
        json!({
            "frame": {"data": 2, "constants": []},
            "nodes": [[op, 1, 0, 0, 0, 0, [1, 1, 1]]],
            "interface": {"inputs": [0], "output": 1, "steps": {"base": 4, "per_unit": 0, "max": 4}}
        })
    };
    assert!(qlm_synth::json::operation_from_json(&doc("ADD")).is_ok());
    for op in ["NEG", "NOT"] {
        let e = qlm_synth::json::operation_from_json(&doc(op)).unwrap_err();
        assert!(e.contains("not a binary operation"), "{e}");
    }
}

/// `[p, p, [t, t, t]]` is the JSON form of `Always(t)`. A data register compared with itself with
/// three equal cells fails where `Always` does not, so it has no JSON form; any other comparison
/// round-trips (review F1).
#[test]
fn a_data_register_compared_with_itself_has_no_always_form() {
    use qlm_program::graph::{Control, GraphNode, Next, ProgramGraph};
    use qlm_synth::json::parse_nodes;
    use qlm_synth::task::Frame;
    let frame = Frame {
        data: 2,
        constants: vec![1],
    };
    let node = |a: usize, cells: [Option<Next>; 3]| {
        let n = parse_nodes(&json!([["ADD", 1, 0, 0, 0, 0, [1, 1, 1]]])).unwrap();
        GraphNode {
            control: Control::Compare {
                a: qlm_program::store::Reg(a),
                b: qlm_program::store::Reg(a),
                cells,
            },
            ..n[0].clone()
        }
    };
    let halt = Some(Next::Halt);
    let refused = ProgramGraph::new(vec![node(0, [halt; 3])]);
    let e = node_json(&refused, &frame).unwrap_err();
    assert!(e.contains("no JSON form"), "{e}");
    // other cells, or a constant register: written, and read back to the same behaviour
    let kept = ProgramGraph::new(vec![node(0, [None, halt, halt])]);
    let back = parse_nodes(&node_json(&kept, &frame).unwrap()).unwrap();
    assert_eq!(back, kept.nodes);
    let constant = ProgramGraph::new(vec![node(2, [halt; 3])]);
    let back = parse_nodes(&node_json(&constant, &frame).unwrap()).unwrap();
    assert_eq!(back[0].control, Control::Always(halt));
}
