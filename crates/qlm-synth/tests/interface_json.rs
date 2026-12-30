//! The JSON forms with several results and windows: written only where used, so every document
//! written before reads and writes back unchanged; read back exactly; refused where malformed.

mod ops;

use ops::{call, count, quot_mod, then, through, window, STEPS};
use qlm_program::capability::Library;
use qlm_program::graph::{Memory, Next, Operation, ProgramGraph};
use qlm_program::store::Reg;
use qlm_synth::json::{capabilities, capabilities_json, merge, parse_nodes, parse_request};
use qlm_synth::space::{Offer, WindowLen, WindowReg, Windows};
use serde_json::{json, Value};

fn fixtures() -> [Value; 2] {
    [
        include_str!("fixtures/modes_parity.json"),
        include_str!("fixtures/rows_parity.json"),
    ]
    .map(|s| serde_json::from_str(s).unwrap())
}

#[test]
fn existing_capability_files_read_and_write_back_unchanged() {
    let mut stored = 0;
    for doc in fixtures() {
        let library = capabilities(&doc).unwrap();
        // every id is the one the file was written under
        let ids: Vec<String> = library.entries().map(|(id, _)| id.to_string()).collect();
        let mut keys: Vec<&String> = doc["capabilities"].as_object().unwrap().keys().collect();
        keys.sort();
        assert_eq!(ids.iter().collect::<Vec<_>>(), keys);
        // and the JSON written from what was read is the JSON that was read
        assert_eq!(capabilities_json(&library).unwrap(), doc["capabilities"]);
        // no field that did not exist appears
        let text = capabilities_json(&library).unwrap().to_string();
        for new in ["outputs", "window", "further"] {
            assert!(!text.contains(new), "{new}");
        }
        for (_, c) in library.entries() {
            assert_eq!(c.outputs.len(), 1);
            stored += 1;
        }
        // merging the document with itself gives the same capabilities
        let merged = merge(&[json!({"capabilities": doc["capabilities"]})]).unwrap();
        assert_eq!(merged["capabilities"], doc["capabilities"]);
    }
    assert_eq!(stored, 9);
}

/// `(v, n, base) -> (count of v in the column at base with stride 2, n quot 2, n mod 2)`.
fn uses_everything() -> Operation {
    Operation {
        graph: ProgramGraph {
            nodes: vec![
                then(call(0, &[3], &[0, 1], window(2, 6, 1)), Next::Node(1)),
                then(call(1, &[5, 4], &[1, 6], None), Next::Halt),
            ],
            operations: vec![count(Memory::Window), quot_mod()],
        },
        data: 6,
        constants: vec![ops::int(2)],
        inputs: vec![Reg(0), Reg(1), Reg(2)],
        outputs: vec![Reg(3), Reg(5), Reg(4)],
        steps: STEPS,
        memory: Memory::ReadOnly,
    }
}

#[test]
fn several_results_and_windows_are_written_where_used_and_read_back() {
    let mut library = Library::new();
    let id = library.insert(&uses_everything()).unwrap();
    library
        .insert(&through(count(Memory::ReadOnly), false, Memory::ReadOnly))
        .unwrap();
    let doc = json!({"capabilities": capabilities_json(&library).unwrap()});
    assert_eq!(capabilities(&doc).unwrap(), library);
    let c = &doc["capabilities"];
    let top = &c[id.to_string()];
    // several outputs in place of one; canonical numbering: arguments, then outputs in order
    assert_eq!(top["interface"]["outputs"], json!([3, 4, 5]));
    assert!(top["interface"].get("output").is_none());
    assert_eq!(top["interface"]["memory"], json!("read_only"));
    // the windowed call: one destination as ever, and an eighth field of three registers
    let nodes = top["nodes"].as_array().unwrap();
    assert_eq!(nodes[0].as_array().unwrap().len(), 8);
    assert_eq!(nodes[0][1], json!(3));
    assert_eq!(nodes[0][7], json!([2, 6, 1]));
    // the call with two results: the list of destinations, and no window field
    assert_eq!(nodes[1].as_array().unwrap().len(), 7);
    assert_eq!(nodes[1][1], json!([4, 5]));
    // the dependencies: one declares a window, one has two outputs; the rest is as it was
    let entries = c.as_object().unwrap();
    let declared: Vec<&str> = (entries.values())
        .map(|e| e["interface"]["memory"].as_str().unwrap())
        .collect();
    assert_eq!(declared.iter().filter(|m| **m == "window").count(), 1);
    for e in entries.values() {
        let i = &e["interface"];
        assert!(i.get("output").is_some() != i.get("outputs").is_some());
        if i.get("output").is_some() && e["dependencies"] == json!([]) {
            assert!(e["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .all(|n| { n.as_array().unwrap().len() == 7 && n[1].is_u64() }));
        }
    }
    // a merge of the document carries all of it
    let merged = merge(&[doc.clone(), doc.clone()]).unwrap();
    assert_eq!(merged["capabilities"], doc["capabilities"]);
}

#[test]
fn a_promoted_entry_with_several_results_is_read() {
    let entry = json!({
        "frame": {"data": 4, "constants": []},
        "nodes": [["QUOT", 2, 0, 1, 0, 0, [1, 1, 1]], ["MOD", 3, 0, 1, 0, 0, [2, 2, 2]]],
        "interface": {"inputs": [0, 1], "outputs": [2, 3],
                      "steps": {"base": 400, "per_unit": 0, "max": 400}, "memory": "none"}
    });
    let merged = merge(&[json!({"library": [entry]})]).unwrap();
    let mut library = Library::new();
    let id = library.insert(&quot_mod()).unwrap();
    assert_eq!(merged["ids"], json!([id.to_string()]));
    assert_eq!(capabilities(&merged).unwrap(), library);
}

#[test]
fn malformed_forms_are_refused() {
    let steps = json!({"base": 4, "per_unit": 0, "max": 4});
    let entry = |interface: Value, nodes: Value| {
        let e = json!({"frame": {"data": 4, "constants": [1]}, "nodes": nodes,
                       "interface": interface});
        merge(&[json!({"library": [e]})])
    };
    let nodes = || json!([["ADD", 2, 0, 1, 0, 0, [1, 1, 1]]]);
    let ok = json!({"inputs": [0, 1], "output": 2, "steps": steps, "memory": "none"});
    assert!(entry(ok, nodes()).is_ok());
    for (what, interface) in [
        (
            "both",
            json!({"inputs": [0, 1], "output": 2, "outputs": [2, 3], "steps": steps, "memory": "none"}),
        ),
        (
            "no word on memory",
            json!({"inputs": [0, 1], "output": 2, "steps": steps}),
        ),
        (
            "neither",
            json!({"inputs": [0, 1], "steps": steps, "memory": "none"}),
        ),
        (
            "a list of one",
            json!({"inputs": [0, 1], "outputs": [2], "steps": steps, "memory": "none"}),
        ),
        (
            "an empty list",
            json!({"inputs": [0, 1], "outputs": [], "steps": steps, "memory": "none"}),
        ),
        (
            "not a list",
            json!({"inputs": [0, 1], "outputs": 2, "steps": steps, "memory": "none"}),
        ),
        (
            "twice",
            json!({"inputs": [0, 1], "outputs": [2, 2], "steps": steps, "memory": "none"}),
        ),
        (
            "a constant",
            json!({"inputs": [0, 1], "outputs": [2, 4], "steps": steps, "memory": "none"}),
        ),
        (
            "memory",
            json!({"inputs": [0, 1], "output": 2, "steps": steps, "memory": "all"}),
        ),
        // a window that nothing reads is allowed, but the word must be one of the three
        (
            "memory",
            json!({"inputs": [0, 1], "output": 2, "steps": steps, "memory": true}),
        ),
    ] {
        assert!(entry(interface, nodes()).is_err(), "{what}");
    }
    for (what, nodes) in [
        (
            "a window on an instruction",
            json!([["ADD", 2, 0, 1, 0, 0, [1, 1, 1], [0, 1, 1]]]),
        ),
        (
            "destinations on an instruction",
            json!([["ADD", [2, 3], 0, 1, 0, 0, [1, 1, 1]]]),
        ),
        (
            "a window of two",
            json!([["L0", 2, 0, 1, 0, 0, [1, 1, 1], [0, 1]]]),
        ),
        (
            "a window of four",
            json!([["L0", 2, 0, 1, 0, 0, [1, 1, 1], [0, 1, 1, 1]]]),
        ),
        (
            "a window that is no list",
            json!([["L0", 2, 0, 1, 0, 0, [1, 1, 1], 3]]),
        ),
        (
            "a list of one destination",
            json!([["L0", [2], 0, 1, 0, 0, [1, 1, 1]]]),
        ),
        (
            "nine fields",
            json!([["L0", 2, 0, 1, 0, 0, [1, 1, 1], [0, 1, 1], 0]]),
        ),
    ] {
        assert!(parse_nodes(&nodes).is_err(), "{what}");
    }
    // well formed as nodes, refused against the operation called: a window for an operation
    // that declares no memory, and two destinations for one result
    let inner = json!({"frame": {"data": 4, "constants": [1]}, "nodes": nodes(),
                       "interface": {"inputs": [0, 1], "output": 2, "steps": steps, "memory": "none"}});
    let outer = |node: Value| {
        let e = json!({"frame": {"data": 4, "constants": [1]}, "nodes": [node],
            "operations": [inner], "interface": {"inputs": [0, 1], "output": 2, "steps": steps, "memory": "none"}});
        merge(&[json!({"library": [e]})])
    };
    assert!(outer(json!(["L0", 2, 0, 1, 0, 0, [1, 1, 1]])).is_ok());
    assert!(outer(json!(["L0", 2, 0, 1, 0, 0, [1, 1, 1], [0, 1, 4]])).is_err());
    assert!(outer(json!(["L0", [2, 3], 0, 1, 0, 0, [1, 1, 1]])).is_err());
}

fn request() -> Value {
    let ex = |a: i64, b: i64| {
        json!({"inputs": [[1, a], [2, b]], "memory": [], "output": a + b,
                                     "budget": 8, "size": 1})
    };
    json!({
        "frame": {"data": 3, "constants": [0, 1]}, "ops": ["ADD", "SUB"], "read": false, "output": 0,
        "initial": [ex(1, 2)], "pool": [ex(0, 7)],
        "plan": {"max_nodes": 3, "max_expansions_per_query": 1000, "max_steps_per_query": 1000,
                 "max_rounds": 10, "result_bits": 1024, "work_bits": 2048, "order": "halt_first"}
    })
}

#[test]
fn requests_with_several_outputs_and_offered_calls() {
    // absent: one output, nothing further offered, as ever
    let plain = parse_request(&request()).unwrap();
    assert!(plain.task.further.is_empty());
    assert!(plain.initial[0].further.is_empty());
    assert_eq!(plain.offer, Offer::default());
    assert_eq!(
        plain.offer,
        Offer {
            several_results: false,
            windows: false
        }
    );
    // present
    let mut r = request();
    r["further_outputs"] = json!([2, 1]);
    r["calls"] = json!({"windows": true});
    for e in ["initial", "pool"] {
        r[e][0]["further_outputs"] = json!([-5, 9]);
    }
    let req = parse_request(&r).unwrap();
    assert_eq!((req.task.output, &req.task.further), (0, &vec![2, 1]));
    assert_eq!(req.initial[0].further, vec![-5, 9]);
    assert_eq!(
        req.offer,
        Offer {
            several_results: false,
            windows: true
        }
    );
    r["calls"] = json!({"several_results": true, "windows": false});
    assert_eq!(
        parse_request(&r).unwrap().offer,
        Offer {
            several_results: true,
            windows: false
        }
    );
    // refused
    let bad = |path: &str, v: Value| {
        let mut r = r.clone();
        *r.pointer_mut(path).unwrap() = v;
        assert!(parse_request(&r).is_err(), "{path}");
    };
    bad("/further_outputs", json!([0]));
    bad("/further_outputs", json!([1, 1]));
    bad("/further_outputs", json!([3, 1]));
    bad("/further_outputs", json!([-1, 1]));
    bad("/further_outputs", json!(1));
    bad("/initial/0/further_outputs", json!([1]));
    bad("/pool/0/further_outputs", json!([1, 2, 3]));
    bad("/pool/0/further_outputs", json!(["x", 2]));
    bad("/calls", json!({"windows": 1}));
    bad("/calls", json!({"window": true}));
    bad("/calls", json!(true));
    // an example that gives further answers to a task with one output
    let mut r = request();
    r["pool"][0]["further_outputs"] = json!([1]);
    assert!(parse_request(&r).is_err());
}

#[test]
fn requests_that_restrict_the_windows_offered() {
    let windows = |w: Value| {
        let mut r = request();
        r["calls"] = json!({ "windows": w });
        parse_request(&r).map(|q| (q.offer.windows, q.windows))
    };
    // absent, and the two booleans: as ever, nothing restricted
    let plain = parse_request(&request()).unwrap();
    assert_eq!((plain.offer.windows, plain.windows), (false, Windows::ALL));
    assert_eq!(windows(json!(false)).unwrap(), (false, Windows::ALL));
    assert_eq!(windows(json!(true)).unwrap(), (true, Windows::ALL));
    // an object offers windows; a field absent from it restricts nothing
    assert_eq!(windows(json!({})).unwrap(), (true, Windows::ALL));
    let written = json!({"declared_only": false, "base": "any", "stride": "any", "len": "any"});
    assert_eq!(windows(written).unwrap(), (true, Windows::ALL));
    // each option alone
    let only = |w: Value| windows(w).unwrap().1;
    assert_eq!(
        only(json!({"declared_only": true})),
        Windows {
            declared_only: true,
            ..Windows::ALL
        }
    );
    assert_eq!(
        only(json!({"base": "constants"})),
        Windows {
            base: WindowReg::Constants,
            ..Windows::ALL
        }
    );
    assert_eq!(
        only(json!({"stride": "constants"})),
        Windows {
            stride: WindowReg::Constants,
            ..Windows::ALL
        }
    );
    assert_eq!(
        only(json!({"len": "data"})),
        Windows {
            len: WindowLen::Data,
            ..Windows::ALL
        }
    );
    // the inputs are the registers the examples set (here r1 and r2, in both), ascending
    assert_eq!(
        only(json!({"len": "inputs"})),
        Windows {
            len: WindowLen::Inputs(vec![1, 2]),
            ..Windows::ALL
        }
    );
    // all together, beside the other form of call
    let mut r = request();
    r["pool"][0]["inputs"] = json!([[2, 7], [0, 0]]);
    r["calls"] = json!({"several_results": true, "windows": {"declared_only": true,
        "base": "constants", "stride": "constants", "len": "inputs"}});
    let q = parse_request(&r).unwrap();
    assert_eq!(
        q.offer,
        Offer {
            several_results: true,
            windows: true
        }
    );
    assert_eq!(
        q.windows,
        Windows {
            declared_only: true,
            base: WindowReg::Constants,
            stride: WindowReg::Constants,
            len: WindowLen::Inputs(vec![0, 1, 2]),
        }
    );
    // refused, never ignored: unknown options, unknown values, wrong types
    for bad in [
        json!({"declared": true}),
        json!({"length": "data"}),
        json!({"declared_only": "yes"}),
        json!({"declared_only": 1}),
        json!({"base": "data"}),
        json!({"base": "inputs"}),
        json!({"base": true}),
        json!({"stride": "constant"}),
        json!({"stride": 3}),
        json!({"len": "constants"}),
        json!({"len": "input"}),
        json!({"len": [1, 2]}),
        json!({"len": null}),
        json!("all"),
        json!(1),
        json!(null),
        json!([]),
    ] {
        assert!(windows(bad.clone()).is_err(), "{bad}");
    }
}
