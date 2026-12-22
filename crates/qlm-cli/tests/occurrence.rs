use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};
fn engine(dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_qlm"));
    cmd.current_dir(dir).env_clear();
    cmd
}
fn reload(dir: &Path) -> Vec<Value> {
    let mut child = engine(dir)
        .args(["run", "model"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    for prompt in [
        "",
        "A",
        "A x",
        "A x A",
        "A x A x",
        "",
        "B",
        "B y",
        "B y B",
        "B y B y",
        "Zorvik Elmina Zorvik",
    ] {
        writeln!(
            input,
            "{}",
            json!({"prompt":prompt,"max_tokens":1,"distribution":true})
        )
        .unwrap();
    }
    drop(input);
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str::<Value>(s).unwrap())
        .filter_map(|v| v.get("distribution").cloned())
        .collect()
}
#[test]
fn cold_acquisition_retains_the_active_veto_and_training_loss() {
    let dir = std::env::temp_dir().join(format!("qlm-cold-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("train"), "A x A x\nB y B y\n".repeat(12)).unwrap();
    let acquire = |ledger: &str, trials: &str| {
        engine(&dir)
            .args([
                "acquire",
                "train",
                "model",
                ledger,
                "2026-12-20T00:00:00Z",
                "32",
                "64",
                "4096",
                trials,
                "31",
                "200",
                "20",
                "10000",
            ])
            .output()
            .unwrap()
    };
    let refused = acquire("partial", "1");
    assert!(
        !refused.status.success() && String::from_utf8_lossy(&refused.stderr).contains("trials")
    );
    assert!(!dir.join("model").exists());
    let result = acquire("ledger", "10000");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["stop"], "local_exhaustion");
    assert!(report["winner"]["policy"]["veto"].is_array());
    let ck = qlm_format::Checkpoint::open(dir.join("model")).unwrap();
    let read = qlm_block::Sections::from_checkpoint(&ck)
        .unwrap()
        .occurrences
        .unwrap();
    assert_eq!(
        serde_json::to_value(&read.rules().unwrap().policy).unwrap(),
        report["winner"]["policy"]
    );
    for path in ["train", "ledger", "partial"] {
        fs::remove_file(dir.join(path)).unwrap();
    }
    let rows = reload(&dir);
    assert_eq!(rows.len(), 11, "{rows:?}");
    assert_eq!(rows, reload(&dir));
    let path = |i: usize| &rows[i]["evidence"]["decisions"][0]["terms"]["paths"][0];
    assert_eq!(path(3)["mass"], 1.0);
    assert_eq!(path(4)["mass"], 0.0);
    assert_eq!(path(4)["veto"], path(4)["query"]);
    let novel = &rows[10];
    assert_eq!(novel["vocab"][4], "Elmina");
    assert_eq!(novel["vocab"][5], "Zorvik");
    let tokens = nodes(&dir, "Zorvik Elmina Zorvik");
    let words = [5, 4, 5];
    let expected: Vec<_> = tokens
        .iter()
        .zip(words)
        .map(|(n, w)| json!([n, w]))
        .collect();
    assert_eq!(novel["evidence"]["tokens"], json!(expected));
    assert_eq!(path(10)["destination"], tokens[1]);
    assert!(novel["log_probs"][4].as_f64().unwrap() > novel["log_probs"][5].as_f64().unwrap());
    let mut bits = 0.;
    for (row, target) in rows.iter().zip([0usize, 2, 0, 2, 5, 1, 3, 1, 3, 5]) {
        bits -= row["log_probs"][target].as_f64().unwrap() / std::f64::consts::LN_2;
    }
    assert!((12. * bits - report["winner"]["loss"].as_f64().unwrap()).abs() < 1e-10);
    transport_parity(&dir);
    interventions(&dir, "A x B y A", 2, 3);
    interventions(&dir, "Zorvik Elmina A Jasmin Zorvik", 4, 5);
    let mut invalid = ck;
    let typed = |c: &qlm_format::Checkpoint| {
        assert!(matches!(
            qlm_block::Sections::from_checkpoint(c),
            Err(qlm_format::Error::Native(
                qlm_format::NativeRefusal::Unadmitted(_)
            ))
        ))
    };
    let residual = invalid.vocab.pop().unwrap();
    invalid.vocab.push("wrong".into());
    typed(&invalid);
    *invalid.vocab.last_mut().unwrap() = residual;
    invalid.manifest["format_version"] = json!(2);
    typed(&invalid);
    invalid.manifest["format_version"] = json!(3);
    let saved = invalid.manifest["config"]["occurrence_read"].clone();
    for (name, bad) in [
        ("text", json!("unrecognized")),
        ("weights", json!(["0.0", "0.5", "0.75", "0.875"])),
    ] {
        invalid.manifest["config"]["occurrence_read"][name] = bad;
        typed(&invalid);
        invalid.manifest["config"]["occurrence_read"] = saved.clone();
    }
    let policy = &mut invalid.manifest["config"]["occurrence_read"]["policy"];
    policy["veto"][1]["symbol"] = json!(4);
    typed(&invalid);
    invalid.manifest["config"]["occurrence_read"]["policy"]
        .as_object_mut()
        .unwrap()
        .remove("veto");
    typed(&invalid);
    fs::remove_dir_all(dir).unwrap();
}

/// The Token nodes of `prompt`, in the order of its words.
fn nodes(dir: &Path, prompt: &str) -> Vec<usize> {
    let api = qlm_api::rpc::Engine::open(dir.join("model").to_str().unwrap(), 64).unwrap();
    let answer = api
        .run(&json!({"prompt":prompt,"max_tokens":0,"distribution":true}))
        .unwrap();
    let tokens = answer["distribution"]["evidence"]["tokens"].as_array();
    let id = |t: &Value| t[0].as_u64().unwrap() as usize;
    tokens.unwrap().iter().map(id).collect()
}

fn interventions(dir: &Path, prompt: &str, left: usize, right: usize) {
    let at = nodes(dir, prompt);
    let change = |source: usize, old: Option<usize>, new: Option<usize>| json!({"source":source,"old":old,"new":new});
    let pair = |a, b, c, d| json!({"distance":1,"changes":[change(at[0],a,b),change(at[2],c,d)]});
    let x = Some(at[1]);
    let y = Some(at[3]);
    let request = |edits: Vec<Value>| json!({"prompt":prompt,"distribution":true,"max_tokens":0,"edits":edits});
    let mut child = engine(dir)
        .args(["run", "model"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    writeln!(input, "{}", request(vec![pair(x, y, x, y)])).unwrap();
    writeln!(
        input,
        "{}",
        request(vec![
            json!({"from":at[0],"to":at[2]}),
            pair(x, y, y, x),
            pair(y, x, x, y),
            pair(x, None, y, None),
            pair(None, x, None, y)
        ])
    )
    .unwrap();
    drop(input);
    let out = child.wait_with_output().unwrap();
    let lines = String::from_utf8(out.stdout).unwrap();
    let rows: Vec<Value> = lines
        .lines()
        .skip(1)
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert!(
        rows[0]["error"].as_str().unwrap().contains("Stale"),
        "{rows:?}"
    );
    let original = &rows[1]["distribution"];
    let variants = rows[1]["interventions"]
        .as_array()
        .unwrap_or_else(|| panic!("{lines}"));
    let score = |r: &Value, t: usize| r["log_probs"][t].as_f64().unwrap();
    assert!(score(original, left) > score(original, right));
    assert!(score(&variants[1], left) < score(&variants[1], right));
    assert_eq!(score(&variants[3], left), score(&variants[3], right));
    for i in [0, 2, 4] {
        assert_eq!(variants[i]["replay_equal"], true);
        assert_eq!(original["links"], variants[i]["links"]);
        assert_eq!(original["log_probs"], variants[i]["log_probs"]);
        assert_eq!(
            original["evidence"]["decisions"],
            variants[i]["evidence"]["decisions"]
        );
    }
}

fn transport_parity(dir: &Path) {
    let at = nodes(dir, "A x B y A");
    let req = json!({"prompt":"A x B y A","max_tokens":1,"distribution":true,
        "sample":{"temperature":1.0,"top":2,"uniforms":[0.375]},
        "edits":[{"distance":1,"changes":[{"source":at[0],"old":at[1],"new":at[3]},{"source":at[2],"old":at[3],"new":at[1]}]}]});
    let api = qlm_api::rpc::Engine::open(dir.join("model").to_str().unwrap(), 64).unwrap();
    let expected = api.run(&req).unwrap();
    assert!(expected.get("error").is_none(), "{expected}");
    let invoke = |args: &[&str], lines: Vec<Value>| {
        let mut child = engine(dir)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        for line in lines {
            writeln!(stdin, "{line}").unwrap();
        }
        drop(stdin);
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(|s| serde_json::from_str::<Value>(s).unwrap())
            .collect::<Vec<_>>()
    };
    let cli = invoke(&["run", "model", "--max-tokens", "64"], vec![req.clone()]);
    let rpc = |id: usize, method: &str, params: Value| json!({"id":id,"method":method,"params":params,"jsonrpc":"2.0"});
    let rows = invoke(
        &["rpc", "model", "--max-tokens", "64"],
        vec![
            rpc(0, "model.info", json!({})),
            rpc(1, "model.run", req.clone()),
            rpc(2, "session.open", req),
            rpc(3, "graph.explain", json!({"session":1,"position":5})),
            rpc(4, "session.replay", json!({"session":1})),
            rpc(5, "session.close", json!({"session":1})),
            rpc(6, "session.replay", json!({"session":1})),
            rpc(7, "unknown", json!({})),
        ],
    );
    assert_eq!(rows.len(), 8);
    for (id, r) in rows.iter().enumerate() {
        assert_eq!(r["id"], id);
    }
    assert_eq!(rows[0]["result"]["checkpoint_id"], cli[0]["checkpoint_id"]);
    let normal: Value = serde_json::from_str(&expected.to_string()).unwrap();
    let mut legacy = normal.clone();
    let settings = legacy.as_object_mut().unwrap().remove("settings").unwrap();
    assert_eq!(
        settings,
        json!({"max_tokens":1,"ends":1,"close":false,"derivations":false,
                                "sample":{"temperature":1.0,"top":2}})
    );
    assert_eq!(cli[1], legacy);
    assert!(matches!(
        api.run(&json!({"prompt":3,"max_tokens":1})),
        Err(qlm_api::Refusal::Invalid(_))
    ));
    let defaulted = api
        .run(&json!({"prompt":"A x B y A","max_tokens":1,"sample":{"uniforms":[0.4]}}))
        .unwrap();
    assert_eq!(defaulted["settings"]["sample"]["temperature"], 1.0);
    assert_eq!(rows[1]["result"], normal);
    assert_eq!(rows[2]["result"]["answer"], normal);
    assert_eq!(rows[3]["result"]["position"], 5, "{}", rows[3]);
    assert_eq!(rows[4]["result"]["replay_equal"], true);
    assert_eq!(rows[6]["error"]["code"], -32001);
    assert_eq!(rows[7]["error"]["code"], -32601);
}
