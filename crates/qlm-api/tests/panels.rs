use qlm_api::{catalogue, compare, Limits, Runner};
use serde_json::json;
use std::{cell::Cell, collections::BTreeSet, env, fs};

#[test]
fn frozen_coverage_and_public_replay() {
    // Deliberately train on answers for a positive scorer control only.
    let dir = env::temp_dir().join(format!("qlm-panel-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("model.db");
    let l = Limits {
        max_stories: 1000,
        max_tokens: 100000,
        max_steps: 24,
        max_evidence: 1,
    };
    let text = "Who owns the ball? Lily\nhoney tiger milk silver snake\nAnswer: 48";
    let stop = || false;
    let (mut r, _) =
        Runner::train(&path, l.clone(), json!({"stories":vec![text;100]}), &stop).unwrap();
    let mut previous = None;
    let catalogue = catalogue().unwrap();
    for (suite, id, n, sha) in [
        (
            "foundation.lt.v1",
            "LT-001",
            82,
            "b90e6109c4cc14aecdf5b31a15d91eca8d633704dee50084ed17c37c59cfc7f8",
        ),
        (
            "foundation.cap.v1",
            "C001",
            3,
            "c2b20b9a781d53700fd5f9dd5bfe1e32bd8686e987b172388086da91821698dc",
        ),
        (
            "foundation.arithmetic.v1",
            "1dc-8",
            1000,
            "f0c64b53a97848c8b69a49198dedda2ded3964dfc7bf88ba70544380030eedcd",
        ),
    ] {
        let item = catalogue["entries"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["id"] == suite)
            .unwrap();
        assert_eq!(item["fixture_sha256"], sha);
        let params = json!({"suite":suite});
        let report = r.execute("model.evaluate", params.clone(), &stop).unwrap()["result"].clone();
        let rows = report["cases"].as_array().unwrap();
        assert_eq!(rows.len(), n);
        assert_eq!(
            rows.iter()
                .map(|v| v["id"].as_str().unwrap())
                .collect::<BTreeSet<_>>()
                .len(),
            n
        );
        let first = &rows[0];
        assert_eq!(first["id"], id);
        assert_eq!(first["hit"], true, "{first}");
        if n == 82 {
            assert_eq!(first["phrase_hit"], true);
        }
        if n == 3 {
            assert_eq!(first["rank"], 1);
            assert!(rows[1]["hit"].is_null());
            assert_eq!(report["summary"]["scored"], 1);
        }
        if n == 1000 {
            assert_eq!(rows[1]["hit"], false);
            assert_eq!(report["summary"]["scored"], 1000);
        }
        let mut single = json!({"suite":suite,"case_id":id});
        let input = single.clone();
        single["capture"] = json!({"level":"TRACE","experiment":"panel","request":"one","every":1,"max_bytes":2048,"max_events":4});
        let mut fresh = Runner::open(path.to_str().unwrap(), l.clone()).unwrap();
        let one = fresh.execute("model.evaluate", single, &stop).unwrap();
        assert_eq!(one["result"]["cases"][0], *first);
        assert_eq!(one["telemetry"]["progress_events"], 1);
        assert_eq!(
            fresh
                .execute(
                    "observation.verify",
                    json!({"input":input,"telemetry":one["telemetry"]}),
                    &stop
                )
                .unwrap()["result"]["verified"],
            true
        );
        let run = fresh
            .execute(
                "model.run",
                json!({"prompt":first["prompt"],"steps":0,"evidence_offset":0,"evidence_limit":0}),
                &stop,
            )
            .unwrap();
        assert_eq!(first["row_pin"], run["result"]["row_pin"]);
        let same = compare(&report, &report).unwrap();
        assert_eq!(same["unchanged"], report["summary"]["scored"]);
        assert_eq!(
            same["unscored"],
            n - report["summary"]["scored"].as_u64().unwrap() as usize
        );
        assert!(compare(&report, &one["result"]).is_err());
        if let Some(ref old) = previous {
            assert!(compare(&report, old).is_err());
        }
        previous = Some(report);
        for bad in [
            json!({"suite":suite,"case_id":"absent"}),
            json!({"suite":suite,"stories":[]}),
        ] {
            assert!(r.execute("model.evaluate", bad, &stop).is_err());
        }
    }
    let calls = Cell::new(0);
    assert_eq!(
        r.execute(
            "model.evaluate",
            json!({"suite":"foundation.arithmetic.v1"}),
            &|| {
                calls.set(calls.get() + 1);
                calls.get() > 10
            }
        )
        .unwrap_err(),
        "cancelled"
    );
    let mut small = Runner::open(
        path.to_str().unwrap(),
        Limits {
            max_steps: 1,
            max_stories: 100,
            ..l
        },
    )
    .unwrap();
    for suite in ["foundation.lt.v1", "foundation.arithmetic.v1"] {
        assert!(small
            .execute("model.evaluate", json!({"suite":suite}), &stop)
            .is_err());
    }
    drop(small);
    drop(r);
    fs::remove_dir_all(dir).unwrap();
}
