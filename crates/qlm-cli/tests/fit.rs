//! `qlm fit` end to end on a small corpus without an unknown marker: fit, save, exit, then load in a new process.
use qlm_format::{sha256_hex, Checkpoint};
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const CREATED: &str = "2026-12-21T00:00:00Z";

struct Dir(PathBuf);
impl Drop for Dir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

fn qlm(dir: &Path, args: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_qlm"));
    command.current_dir(dir).env_clear().args(args);
    command.output().unwrap()
}

fn split(dir: &Path, name: &str, first: usize, stories: &[&str]) -> Value {
    let ids = |i: usize, s: &&str| vec![(first + i).to_string(); s.lines().count()].join("\n");
    let story: Vec<String> = stories.iter().enumerate().map(|(i, s)| ids(i, s)).collect();
    let write = |file: String, text: String| {
        std::fs::write(dir.join(file), &text).unwrap();
        sha256_hex(text.as_bytes())
    };
    json!({"text": name, "text_sha256": write(name.into(), stories.join("\n")),
        "story_ids_sha256": write(format!("{name}.story"), story.join("\n"))})
}

/// The corpus and its request. "plum" is seen once in the statistics, and "zorbin" only in the readout split.
fn corpus(tag: &str) -> (Dir, Value) {
    let dir = std::env::temp_dir().join(format!("qlm-fit-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let a = "the cat sat on the mat .\nthe cat ran to the dog .\na dog saw the cat .";
    let b = "a dog ran to the mat .\nthe dog sat on the cat .\nthe cat saw a dog .";
    let rare = "the plum sat on a mat .\nthe dog saw the mat .";
    let zorbin = "the zorbin sat on the mat .\na cat saw the zorbin .";
    let manifest = json!({
        "statistics": split(&dir, "stats.txt", 0, &[a, b, a, rare, b]),
        "readout": split(&dir, "read.txt", 10, &[b, zorbin, a]),
        "heldout": split(&dir, "held.txt", 20, &[a, b, zorbin, a]),
    })
    .to_string();
    std::fs::write(dir.join("population.json"), &manifest).unwrap();
    let source = |role: &str| json!({"manifest": "population.json", "sha256": sha256_hex(manifest.as_bytes()), "role": role});
    let limits = |positions: usize| {
        json!({"positions": positions, "values": 100_000, "iterations": 200, "trials": 32, "memory": 10,
            "ftol": 1e-9, "gtol": 1e-5, "at_limit": "fail"})
    };
    let request = json!({
        "statistics": source("statistics"), "readout": source("readout"), "heldout": source("heldout"),
        "min_count": 2,
        "embedding": {"offsets": [-2, -1, 1, 2], "alpha": 0.75, "dims": 4, "oversample": 4, "power_iters": 8,
            "seed": 0, "max_sweeps": 64},
        "relevance": {"dq": 2, "norm_floor": 1e-12, "map_ridge_scale": 1e-3, "fit_ridge_scale": 1e-3,
            "bands": [1, 3, 7]},
        "read": {"top": 4, "soft": 4, "attention": {"selection": "all", "temp": "1.0", "weighting": "softmax"}},
        "readout_fit": {"sentences": 100, "lam_w": 1e-3, "lam_b": 1e-3, "limits": limits(500)},
        "exact_memory": {"order": 3, "discount": 0.75, "floor": 0.01},
        "mixture": {"floor": 1e-30, "start": [1.0, 0.0], "limits": limits(45)},
    });
    (Dir(dir), request)
}

fn fit(dir: &Path, request: &Value, out: &str) -> Output {
    let name = format!("{out}.json");
    std::fs::write(dir.join(&name), request.to_string()).unwrap();
    qlm(
        dir,
        &["fit", &name, out, &format!("{out}.progress"), CREATED],
    )
}

fn progress(dir: &Path, out: &str) -> Vec<Value> {
    let text = std::fs::read_to_string(dir.join(format!("{out}.progress"))).unwrap();
    text.lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn answer(dir: &Path, model: &str) -> Vec<Value> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_qlm"))
        .current_dir(dir)
        .env_clear()
        .args(["run", model])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    for prompt in ["", "the cat", "the zorbin sat"] {
        let row = json!({"prompt": prompt, "max_tokens": 3, "distribution": true});
        writeln!(input, "{row}").unwrap();
    }
    drop(input);
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    // the first line is the header, which names the checkpoint
    text.lines()
        .skip(1)
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn a_corpus_becomes_a_checkpoint_that_a_new_process_reads() {
    let (dir, request) = corpus("ok");
    let dir = &dir.0;
    std::fs::write(dir.join("plan.json"), request.to_string()).unwrap();
    let plan = qlm(dir, &["fit", "plan.json", "--plan"]);
    let plan: Value = serde_json::from_slice(&plan.stdout).unwrap();
    assert_eq!(plan["statistics_unknown"], 1, "plum is the one rare word");

    let out = fit(dir, &request, "model");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["corpus"], plan);
    let stages: Vec<_> = report["stages"].as_array().unwrap().iter().collect();
    let names: Vec<_> = stages
        .iter()
        .map(|s| s["stage"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "embedding",
            "relevance",
            "exact_memory",
            "readout",
            "mixture"
        ]
    );
    assert!(stages
        .iter()
        .all(|s| s["process_peak_bytes"].as_u64().unwrap() > 0));
    let readout = &stages[3]["result"];
    // one end for each of the readout's eight sentences
    assert_eq!(
        (&readout["end_targets"], &readout["converged"]),
        (&json!(8), &json!(true))
    );

    let ck = Checkpoint::open(dir.join("model")).unwrap();
    assert_eq!(report["checkpoint_id"], ck.id);
    assert!(ck.vocab.iter().any(|w| w == "<unk>"));
    assert!(!ck.vocab.iter().any(|w| w == "plum" || w == "zorbin"));
    let settings = &ck.provenance()["model"]["settings"];
    assert_eq!(settings["min_count"], 2);
    let rows = &ck.provenance()["model"]["readout_rows"];
    assert_eq!(
        (&rows["sentences"], &rows["documents"]),
        (&json!(8), &json!(3))
    );
    assert_eq!(settings["readout"]["limits"]["at_limit"], "fail");

    let log = progress(dir, "model");
    let iterations = log
        .iter()
        .filter(|r| r["stage"] == "readout" && r["event"] == "iteration");
    assert_eq!(
        iterations.count() as u64,
        readout["iterations"].as_u64().unwrap() + 1
    );
    assert_eq!(log.last().unwrap()["event"], "saved");

    let rows = answer(dir, "model");
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|r| r["error"].is_null()), "{rows:?}");
    // the same request gives the same checkpoint
    let again = fit(dir, &request, "again");
    let again: Value = serde_json::from_slice(&again.stdout).unwrap();
    assert_eq!(again["checkpoint_id"], report["checkpoint_id"]);
}

#[test]
fn an_exhausted_fit_is_kept_only_when_asked_and_says_so() {
    let (dir, mut request) = corpus("limit");
    let dir = &dir.0;
    request["readout_fit"]["limits"]["iterations"] = json!(2);
    let out = fit(dir, &request, "refused");
    assert!(!out.status.success());
    assert!(!dir.join("refused").exists());
    assert_eq!(progress(dir, "refused").last().unwrap()["event"], "refused");

    request["readout_fit"]["limits"]["at_limit"] = json!("keep");
    let out = fit(dir, &request, "kept");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ck = Checkpoint::open(dir.join("kept")).unwrap();
    let recorded = &ck.provenance()["model"]["readout"];
    assert_eq!(
        (&recorded["converged"], &recorded["iterations"]),
        (&json!(false), &json!(2))
    );
    assert!(recorded["objective"].is_string() && recorded["gradient_inf"].is_string());
}

#[test]
fn an_undeclared_choice_or_changed_source_is_refused_before_a_fit() {
    let (dir, request) = corpus("refuse");
    let dir = &dir.0;
    let refused = |request: &Value, out: &str, says: &str| {
        let result = fit(dir, request, out);
        let error = String::from_utf8_lossy(&result.stderr).into_owned();
        assert!(!result.status.success() && error.contains(says), "{error}");
        assert!(!dir.join(out).exists());
    };
    let mut r = request.clone();
    r["readout_fit"]["limits"]
        .as_object_mut()
        .unwrap()
        .remove("at_limit");
    refused(&r, "no-choice", "at_limit");
    let mut r = request.clone();
    r["memory_budget"] = json!(1);
    refused(&r, "unknown-key", "memory_budget");
    let mut r = request.clone();
    r["min_count"] = json!(0);
    refused(&r, "no-count", "Limit");
    let mut r = request.clone();
    r["heldout"] = r["readout"].clone();
    refused(&r, "overlap", "Overlap");
    std::fs::write(dir.join("stats.txt"), "the cat .").unwrap();
    refused(&request, "changed", "Digest");
    // an existing output is never written over
    std::fs::create_dir(dir.join("taken")).unwrap();
    let result = fit(dir, &request, "taken");
    assert!(String::from_utf8_lossy(&result.stderr).contains("already exists"));
}
