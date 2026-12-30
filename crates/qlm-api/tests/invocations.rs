//! Exercise the public request boundary with the same model as the Rust engine tests.
use qlm_api::Engine;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};

#[path = "../../qlm-block/tests/common/joined.rs"]
mod joined;
#[path = "../../qlm-block/tests/common/plain.rs"]
#[allow(dead_code)] // the read forms are the block tests' own
mod plain;

fn open(n: usize) -> Engine {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let next = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("qlm-invocations-{}-{next}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let (data, at) = (joined::data(), dir.join("model"));
    let made = joined::calling(&data["library"], &data["graph_calls"]).unwrap();
    made.save(&at, plain::MAKER).unwrap();
    let engine = Engine::open(at.to_str().unwrap(), n).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    engine
}
/// Programs with nothing that runs them: what graph calls are composed over, and no model to run.
#[test]
fn a_model_of_programs_alone_does_not_run() {
    let at = std::env::temp_dir().join(format!("qlm-programs-alone-{}", std::process::id()));
    let made = joined::programs(&joined::data()["library"]);
    qlm_block::saved::Made::over(&made)
        .save(&at, plain::MAKER)
        .unwrap();
    let said = Engine::open(at.to_str().unwrap(), 24).err().unwrap();
    std::fs::remove_file(at).unwrap();
    assert!(
        said.to_string()
            .contains("the model has no composition section"),
        "{said}"
    );
}
fn call(engine: &mut Engine, id: u64, reads: u64, scratch: u64, bytes: u64) -> Value {
    let req = json!({"jsonrpc":"2.0","id":1,"method":"graph.invocations",
                    "params":{"session":id,"max_reads":reads,"max_scratch":scratch,"max_evidence_bytes":bytes}});
    engine.rpc(&req.to_string()).unwrap()
}
#[test]
fn exposes_effective_document_capacity() {
    for n in [13, 24, 128] {
        let engine = open(n);
        let info = engine.info();
        assert_eq!(info["capabilities"]["invocations"], "graph-calls/1");
        assert_eq!(info["max_tokens"], n.min(24));
        assert!(engine
            .run(&json!({"prompt":"B","max_tokens":n.min(24)+1}))
            .is_err());
    }
}
#[test]
fn pending_and_completed_invocations_have_independent_inspection_budgets() {
    let mut engine = open(128);
    for (i, suffix) in ["", " D F F C"].iter().enumerate() {
        let prompt = format!("B holds D . A holds B . final A holds{suffix}");
        let answer = engine
            .open_session(&json!({"prompt":prompt,"max_tokens":0}))
            .unwrap();
        let id = answer["session"].as_u64().unwrap();
        let report = call(&mut engine, id, 1000000, 1000000, 1000000);
        let row = &report["result"];
        assert_eq!(row["evidence"]["model"], engine.id(), "{report}");
        let demands = row["evidence"]["status"]["demands"].as_array().unwrap();
        assert_eq!(demands.is_empty(), i != 0);
        let calls = row["evidence"]["calls"].as_array().unwrap();
        assert_eq!(calls.len(), 6);
        assert!(calls[0]["attempts"][0]["lookups"].as_array().unwrap().len() >= 2);
        assert!(!calls[1]["attempts"][0]["pins"].is_null());
        let reads = row["inspection"]["reads"].as_u64().unwrap();
        let scratch = row["inspection"]["peak_scratch"].as_u64().unwrap();
        let bytes = row["inspection"]["evidence_bytes"].as_u64().unwrap();
        assert_eq!(
            serde_json::to_vec(&row["evidence"]).unwrap().len() as u64,
            bytes
        );
        for (session, r, h, b) in [
            (id, reads - 1, scratch, bytes),
            (id, reads, scratch - 1, bytes),
            (id, reads, scratch, bytes - 1),
            (id - 1, reads, scratch, bytes),
        ] {
            let refused = call(&mut engine, session, r, h, b);
            assert!(refused.get("error").is_some());
            assert!(refused.get("result").is_none());
        }
        // The status must be read before sizing the envelope. Once that
        // envelope cannot fit, no later graph budget is consumed.
        let short = call(&mut engine, id, reads - 1, scratch, 1);
        assert_eq!(
            short["error"]["message"],
            "invocation evidence exceeds byte limit"
        );
        assert!(short.get("result").is_none());
        let first = call(&mut engine, id, 0, scratch, 1);
        assert_eq!(first["error"]["message"], "Budget");
        assert!(first.get("result").is_none());
        assert_eq!(call(&mut engine, id, reads, scratch, bytes), report);
        assert!(engine
            .session(id)
            .unwrap()
            .replay_difference()
            .unwrap()
            .is_none());
    }
}

#[test]
fn delivery_and_graph_limits_report_the_first_exhausted_resource() {
    let mut engine = open(24);
    for prompt in ["", "B", "B holds D . A holds B . final A holds D F F C"] {
        let answer = engine
            .open_session(&json!({"prompt":prompt,"max_tokens":0}))
            .unwrap();
        let id = answer["session"].as_u64().unwrap();
        let full = call(&mut engine, id, 100_000, 4096, 100_000);
        let mut envelope = full["result"]["evidence"].clone();
        assert!(!envelope["calls"].as_array().unwrap().is_empty());
        envelope["calls"] = json!([]);
        let bytes = serde_json::to_vec(&envelope).unwrap().len() as u64;
        let mut status_reads = 0;
        qlm_block::invoke::scoped::status::inspect(engine.session(id).unwrap(), &mut |n, _| {
            status_reads += n;
            Ok(())
        })
        .unwrap();
        let zero = call(&mut engine, id, 0, 0, 0);
        let before = call(&mut engine, id, status_reads, 4096, bytes - 1);
        let exact = call(&mut engine, id, status_reads, 4096, bytes);
        let too_large = "invocation evidence exceeds byte limit";
        assert_eq!(
            zero["error"]["message"],
            if prompt.is_empty() {
                too_large
            } else {
                "Budget"
            }
        );
        assert_eq!(before["error"]["message"], too_large);
        assert_eq!(exact["error"]["message"], "Budget");
        for refusal in [zero, before, exact] {
            assert!(refusal.get("result").is_none());
            assert_eq!(refusal["error"]["code"], -32002);
        }
        assert_eq!(call(&mut engine, id, 100_000, 4096, 100_000), full);
    }
}
