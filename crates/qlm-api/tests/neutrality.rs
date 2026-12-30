use qlm_api::{compare, Limits, Runner};
use serde_json::{json, Value};
use std::{env, fs, path::PathBuf, time::SystemTime};
fn limits() -> Limits {
    Limits {
        max_stories: 1000,
        max_tokens: 50000,
        max_steps: 16,
        max_evidence: 32,
    }
}
fn docs(name: &str) -> Vec<String> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
        .join("examples/data")
        .join(name);
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect()
}
fn capture(level: &str) -> Value {
    json!({"experiment":"neutral","request":"one","level":level,"max_bytes":262144,"max_events":128,"every":1})
}
fn with(mut p: Value, level: &str) -> Value {
    p["capture"] = capture(level);
    p
}
#[test]
fn capture_does_not_change_model_or_answers() {
    let dir = env::temp_dir().join(format!(
        "qlm-test-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let stop = || false;
    let mut control = None;
    for level in ["OFF", "SUMMARY", "PROFILE", "TRACE", "RESEARCH"] {
        let file = dir.join(level);
        let data = json!({"stories":docs("lesson.txt")});
        assert!(Runner::train(&file, limits(), data.clone(), &|| true).is_err());
        assert!(!file.exists());
        let (mut r, trained) = Runner::train(&file, limits(), with(data, level), &stop).unwrap();
        let original = r.pin();
        let params =
            json!({"prompt":"Jo has a","steps":6,"seed":7,"evidence_offset":0,"evidence_limit":32});
        let prediction = r
            .execute("model.run", with(params.clone(), level), &stop)
            .unwrap();
        let mut info = r.info();
        assert_eq!(original, trained["result"]["pin"]);
        let evaluation = json!({"stories":docs("held.txt")});
        let panel = r
            .execute("model.evaluate", with(evaluation, level), &stop)
            .unwrap();
        if level == "OFF" {
            assert!(prediction.get("telemetry").is_none())
        } else {
            let mut replay = json!({"telemetry":prediction["telemetry"],"input":params});
            assert!(r
                .execute("observation.verify", replay.clone(), &stop)
                .is_ok());
            replay["telemetry"]["result_sha256"] = json!("bad");
            assert!(r.execute("observation.verify", replay, &stop).is_err());
        }
        if level == "RESEARCH" {
            let mut p = with(params.clone(), level);
            p["capture"]["max_bytes"] = json!(1);
            let t = r.execute("model.run", p.clone(), &stop).unwrap();
            assert_eq!(t["result"], prediction["result"]);
            assert_eq!(t["telemetry"]["truncated"], true);
            assert_eq!(t["telemetry"]["events"], json!([]));
            p["capture"]["max_bytes"] = json!(0);
            assert!(r.execute("model.run", p, &stop).is_err());
            let mut p = with(params.clone(), level);
            p["capture"]["kinds"] = json!(["witness"]);
            p["capture"]["every"] = json!(2);
            let result = r.execute("model.run", p, &stop).unwrap();
            assert!(result["telemetry"]["sampled_out"].as_u64().unwrap() > 0);
            for (i, event) in result["telemetry"]["events"]
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
            {
                assert_eq!(event["kind"], "witness");
                assert_eq!(event["seq"], i * 2);
            }
        }
        assert!(r
            .publish("model.authority", json!({"enabled":false}), &|| true)
            .is_err());
        assert_eq!(r.pin(), original);
        let withdrawn = r
            .publish(
                "model.authority",
                with(json!({"enabled":false}), level),
                &stop,
            )
            .unwrap();
        let restore = r
            .publish(
                "model.authority",
                with(json!({"enabled":true}), level),
                &stop,
            )
            .unwrap();
        let mut after = r.execute("model.run", params.clone(), &stop).unwrap();
        after["result"]["pin"] = json!(original);
        assert_eq!(after["result"], prediction["result"]);
        let append = r
            .publish(
                "model.append",
                with(json!({"stories":docs("append.txt")}), level),
                &stop,
            )
            .unwrap();
        let mut old = Runner::open(&format!("{}@{}", file.display(), original), limits()).unwrap();
        assert_eq!(
            old.execute("model.run", params, &stop).unwrap()["result"],
            prediction["result"]
        );
        assert!(old
            .publish("model.authority", json!({"enabled":false}), &stop)
            .is_err());
        assert_eq!(
            compare(&panel["result"], &panel["result"]).unwrap()["unchanged"],
            panel["result"]["targets"]
        );
        info["results"] = json!([
            trained["result"],
            prediction["result"],
            panel["result"],
            withdrawn["result"],
            restore["result"],
            append["result"]
        ]);
        assert_eq!(&info, control.get_or_insert_with(|| info.clone()));
    }
    fs::remove_dir_all(dir).unwrap();
}
