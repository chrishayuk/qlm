use qlm_api::{Limits, Runner};
use serde_json::{json, Value};
use std::{env, fs, path::PathBuf};

fn run(r: &mut Runner, op: &str, input: Value) -> Value {
    r.execute(op, input, &|| false).unwrap()["result"].take()
}

#[test]
fn replay_is_pinned_to_source_bytes_and_scoring() {
    let dir = env::temp_dir().join(format!("qlm-drill-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let db = dir.join("model.db");
    let l = Limits {
        max_stories: 200,
        max_tokens: 50000,
        max_steps: 32,
        max_evidence: 1024,
    };
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/data");
    let docs = |name: &str| {
        fs::read_to_string(data.join(name))
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    let (mut a,fit)=Runner::train(&db,l.clone(),json!({"stories":docs("lesson.txt"),
        "capture":{"level":"SUMMARY","experiment":"train","request":"first","every":1,"max_events":1,"max_bytes":512}}),&||false).unwrap();
    let events = fit["telemetry"]["work"]["milestones"].as_array().unwrap();
    assert_eq!(events.len(), 3);
    assert_eq!(events[1]["event"]["stage"], "discovery");
    let stories = json!(["Jo has a red", "É  Jo\n\n \tJo\t has \t λ"]);
    let panel = run(&mut a, "model.evaluate", json!({"stories":stories}));
    let params =
        json!({"stories":stories,"report":panel,"story":1,"line":2,"slot":2,"offset":0,"limit":4});
    let row = run(&mut a, "benchmark.position", params.clone());
    assert_eq!(row["prompt"], "É  Jo\n\n \tJo\t has");
    assert_eq!(row["separator"], " \t ");
    assert_eq!(row["target"], "λ");
    assert_eq!(row["outcome"], 0);
    assert_eq!(row["credit"]["top10"], 0.0);
    assert_eq!(row["mass"], row["prediction"]["mass"][0]);
    for (key, value) in [
        ("stories", json!(["changed", "É  Jo\n\n \tJo\t has \t λ"])),
        ("limit", json!(1025)),
        ("line", json!(1)),
        ("slot", json!(0)),
        ("story", json!(20)),
        ("report", json!({})),
    ] {
        let mut bad = params.clone();
        bad[key] = value;
        assert!(a.execute("benchmark.position", bad, &|| false).is_err());
    }
    // Preserve byte offsets across CRLF and multibyte characters.
    let crlf = json!(["É Jo\r\n\r\nJo\thas  a\r\n"]);
    let scores = run(&mut a, "model.evaluate", json!({"stories":crlf}));
    let entry = run(
        &mut a,
        "benchmark.position",
        json!({
            "report":scores,"stories":crlf,"story":0,"line":2,"slot":2,"offset":0,"limit":1
        }),
    );
    let prefix = "É Jo\r\n\r\nJo\thas";
    assert_eq!(entry["prompt"], prefix);
    assert_eq!(
        entry["target_byte_range"],
        json!([prefix.len() + 2, prefix.len() + 3])
    );
    assert_eq!(entry["target"], "a");

    // An evaluable story can exceed the prediction context limit. Never
    // silently shorten the prompt to fit a position investigation.
    let long = json!([format!("{}Jo has", "Jo\n".repeat(4096))]);
    let scores = run(&mut a, "model.evaluate", json!({"stories":long}));
    let too_long = json!({"report":scores,"stories":long,"story":0,"line":4096,
        "slot":1,"offset":0,"limit":1});
    assert!(a
        .execute("benchmark.position", too_long, &|| false)
        .unwrap_err()
        .contains("bounds"));

    let mut head = Runner::open(db.to_str().unwrap(), l).unwrap();
    assert!(head
        .execute("benchmark.position", params.clone(), &|| false)
        .is_err());
    let previous = a.pin();
    let learning = run(&mut a, "model.learning", json!({}));
    assert!(learning["reused_programs"].is_null());
    let resources = run(&mut a, "model.resources", json!({}));
    assert_eq!(resources["pack_count"], 0);
    assert_eq!(resources["total_bytes"], db.metadata().unwrap().len());
    a.publish(
        "model.append",
        json!({"stories":docs("append.txt")}),
        &|| false,
    )
    .unwrap();
    assert!(a.execute("benchmark.position", params, &|| false).is_err());
    let footprint = run(&mut head, "model.resources", json!({}));
    assert_eq!(footprint["selected_pin"], previous);
    assert_eq!(footprint["head"], a.pin());
    assert_eq!(footprint["total_bytes"], db.metadata().unwrap().len());
    let right = run(&mut a, "model.evaluate", json!({"stories":stories}));
    let updated = run(&mut a, "model.learning", json!({}));
    let first = json!({"report":panel,"learning":learning});
    let last = json!({"report":right,"learning":updated});
    let curve = run(&mut a, "benchmark.curve", json!({"points":[first,last]}));
    assert_eq!(curve["points"][1]["stories"], 120);
    assert!(a
        .execute("benchmark.curve", json!({"points":[last,first]}), &|| false)
        .is_err());
    let mut input =
        json!({"previous_pin":previous,"prompt":"Jo has a red Jo has a","outcome":0,"limit":0});
    let small = run(&mut a, "experiment.evidence", input.clone());
    assert!(small["matched_uses"].is_null());
    assert_eq!(small["truncated"], true);
    input["outcome"] = small["forms"]
        .as_array()
        .unwrap()
        .iter()
        .position(|v| v == "red")
        .unwrap()
        .into();
    input["limit"] = json!(1024);
    let full = run(&mut a, "experiment.evidence", input.clone());
    assert_eq!(full["truncated"], false);
    assert_eq!(full["left"]["pin"], previous);
    assert_eq!(full["right"]["pin"], a.pin());
    assert!(full["pre_payload_reference"].is_null());
    assert!(full["matched_uses"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w["same_prompt_occurrence"] == true));
    input["previous_pin"] = json!("bad");
    assert!(a.execute("experiment.evidence", input, &|| false).is_err());
    assert!(a
        .execute(
            "model.evaluate",
            json!({"suite":"foundation.babi.prefix.v1","fixture":"tampered"}),
            &|| false
        )
        .is_err());
    drop(a);
    drop(head);
    fs::remove_dir_all(dir).unwrap();
}
