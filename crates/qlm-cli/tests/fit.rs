//! `qlm fit` end to end on a small corpus without an unknown marker: fit, save, exit, then load in a new process.
use qlm_api::base::{fit as fit_model, request::Unbuildable, Prepared, Refusal, Stage};
use qlm_block::canonical::sha256_hex;
use qlm_block::fit::corpus;
use qlm_block::mix::ExactMix;
use qlm_block::saved;
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const CREATED: &str = "2026-12-21T00:00:00Z";

/// The model that a fit saved in the folder.
fn opened(dir: &Path, model: &str) -> saved::Opened {
    saved::find(dir.join(model).to_str().unwrap()).unwrap()
}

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
        "model": {"arm": "F1", "composition": ["exact_memory"]},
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
    // the first line is the header, which names the revision
    text.lines()
        .skip(1)
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn a_corpus_becomes_a_model_that_a_new_process_reads() {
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
    let measured = |s: &&Value| s["process_peak_bytes"].as_u64().is_some_and(|n| n > 0);
    assert!(!cfg!(unix) || stages.iter().all(measured));
    let readout = &stages[3]["result"];
    // one end for each of the readout's eight sentences
    assert_eq!(
        (&readout["end_targets"], &readout["converged"]),
        (&json!(8), &json!(true))
    );

    let ck = opened(dir, "model");
    assert_eq!(report["checkpoint_id"], ck.model.id);
    assert_eq!(ck.provenance.entry_point, "qlm fit");
    assert!(ck.words.iter().any(|w| w == "<unk>"));
    assert!(!ck.words.iter().any(|w| w == "plum" || w == "zorbin"));
    let base = &ck.provenance.records[saved::provenance::BASE].detail;
    let settings = &base["settings"];
    assert_eq!(settings["min_count"], 2);
    let read = std::fs::read(dir.join("model.json")).unwrap();
    assert_eq!(base["request_sha256"], sha256_hex(&read));
    assert_eq!(
        settings["model"],
        json!({"arm": "F1", "composition": ["exact_memory"]})
    );
    let counted = &ck.provenance.records["exact_memory"].detail["counted"];
    assert_eq!(counted["documents"], 8, "five statistics, three readout");
    assert!(counted["rule"].as_str().unwrap().contains("every document"));
    let rows = &base["readout_rows"];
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
    // the same request gives the same revision
    let again = fit(dir, &request, "again");
    let again: Value = serde_json::from_slice(&again.stdout).unwrap();
    assert_eq!(again["checkpoint_id"], report["checkpoint_id"]);
}

/// A fitted model pinned: what it learned (saved under a fixed record of where it comes from, since the real one names
/// the engine) and what it answers (without the engine revision and the model's name). A change to fitting, inference or
/// the saved form that moves either fails here; re-pin only with evidence that the change is intended.
const PINNED_CONTENT: &str = "05b0fc5db4f5889969d4d1897e0a1a6d826663fc823630f4f6cb3c004b631c5c";
const PINNED_ANSWERS: &str = "97018d3c15f00c963253bdb78d8d31828e0e89472baf60238cf04e907f1e0586";

/// Every `engine_revision` removed and the revision's name replaced, at any depth.
fn normalise(v: &mut Value, id: &str) {
    match v {
        Value::Object(m) => {
            m.remove("engine_revision");
            m.values_mut().for_each(|x| normalise(x, id));
        }
        Value::Array(a) => a.iter_mut().for_each(|x| normalise(x, id)),
        Value::String(s) if s == id => *s = "checkpoint".into(),
        _ => {}
    }
}

#[test]
fn a_fitted_model_and_its_answers_are_pinned() {
    let (dir, request) = corpus("pin");
    let dir = &dir.0;
    let out = fit(dir, &request, "model");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut ck = opened(dir, "model");
    let mut rows = json!(answer(dir, "model"));
    // what names the build or this revision is not what the model answers
    normalise(&mut rows, &ck.model.id);
    let from = &mut ck.provenance;
    from.engine_revision = "pinned".into();
    from.engine = [0; 32];
    for record in from.records.values_mut() {
        record.writer = "pinned".into();
        record.detail.clear();
    }
    let parts = saved::Parts {
        model: &ck.model,
        sections: &ck.sections,
        words: &ck.words,
        provenance: from,
    };
    let content = saved::of_commit(saved::commit(parts).unwrap()).unwrap();
    let got = (content.model.id, sha256_hex(rows.to_string().as_bytes()));
    assert_eq!(
        (got.0.as_str(), got.1.as_str()),
        (PINNED_CONTENT, PINNED_ANSWERS)
    );
}

/// The model records the reals the request file spells, not a neighbour of them.
#[test]
fn a_request_real_is_recorded_as_declared() {
    let (dir, request) = corpus("reals");
    let dir = &dir.0;
    let discount = "0.18114780545376238";
    let text = request
        .to_string()
        .replace("\"discount\":0.75", &format!("\"discount\":{discount}"));
    assert!(text.contains(discount) && text.contains("1e-30"), "{text}");
    std::fs::write(dir.join("reals.json"), text).unwrap();
    let out = qlm(dir, &["fit", "reals.json", "model", "progress", CREATED]);
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{error}");
    let ck = opened(dir, "model");
    let recorded = |part: &str| ck.provenance.records[part].detail["settings"].clone();
    assert_eq!(recorded("exact_memory")["discount"], discount);
    assert_eq!(recorded("mixture")["floor"], "1e-30");
    let memory = ck.sections.exact.as_ref().unwrap();
    assert_eq!(memory.config().discount, discount.parse::<f64>().unwrap());
    let mixture = ck.sections.mixture.as_ref().unwrap();
    assert!(matches!(mixture.exact, Some(ExactMix::LogLinear { floor, .. }) if floor == 1e-30));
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
    let ck = opened(dir, "kept");
    let recorded = &ck.provenance.records[saved::provenance::BASE].detail["readout"];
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
    // the fit has one identity and one rule for END, and a request cannot name another
    let mut r = request.clone();
    r["policies"] = json!({"identity": {}});
    refused(&r, "policy", "policies");
    let mut r = request.clone();
    r["model"].as_object_mut().unwrap().remove("composition");
    refused(&r, "no-composition", "composition");
    for (key, value) in [
        ("arm", json!("F3")),
        ("composition", json!([])),
        ("composition", json!(["exact_memory", "slots"])),
    ] {
        let mut r = request.clone();
        r["model"][key] = value;
        refused(&r, "shape", "cannot be built");
        std::fs::remove_file(dir.join("shape.progress")).unwrap();
    }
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

/// The documented example is a whole, buildable request: only its placeholder sources are missing.
#[test]
fn the_documented_example_is_a_valid_request() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/examples/fit-request.json");
    let example = std::fs::read(path).unwrap();
    let result = Prepared::new(&example, &|| false);
    assert!(
        matches!(&result, Err(Refusal::Corpus(corpus::Refusal::Io(p))) if p == Path::new("population.json")),
        "{:?}",
        result.err()
    );
}

#[test]
fn a_refusal_names_the_shape_or_the_stage_it_stopped_in() {
    let (dir, mut request) = corpus("typed");
    let manifest = json!(dir.0.join("population.json"));
    for split in ["statistics", "readout", "heldout"] {
        request[split]["manifest"] = manifest.clone();
    }
    let go = || false;
    let new =
        |r: &Value, cancel: &dyn Fn() -> bool| Prepared::new(r.to_string().as_bytes(), cancel);
    let mut wrong = request.clone();
    wrong["model"]["arm"] = json!("F3");
    assert!(matches!(new(&wrong, &go), Err(Refusal::Shape(Unbuildable::Arm(a))) if a == "F3"));
    let mut wrong = request.clone();
    wrong["model"]["composition"] = json!(["slots"]);
    assert!(
        matches!(new(&wrong, &go), Err(Refusal::Shape(Unbuildable::Composition(c))) if c == ["slots"])
    );
    assert!(matches!(
        new(&request, &|| true),
        Err(Refusal::Cancelled(Stage::Corpus))
    ));
    // stop as soon as each stage has begun: the stage itself refuses, or the next one never starts
    for (stop, refused) in [
        (Stage::Embedding, Stage::Relevance),
        (Stage::Relevance, Stage::ExactMemory),
        (Stage::ExactMemory, Stage::Readout),
        (Stage::Readout, Stage::Readout),
        (Stage::Mixture, Stage::Mixture),
    ] {
        let reached = std::cell::Cell::new(false);
        let result = fit_model(
            new(&request, &go).unwrap(),
            &|| reached.get(),
            &|stage, _| reached.set(reached.get() || stage == stop),
        );
        assert!(matches!(result, Err(Refusal::Cancelled(s)) if s == refused));
    }
}

/// The signal a terminal sends on Ctrl-C, sent while the readout runs.
#[cfg(unix)]
#[test]
fn an_interrupt_refuses_and_leaves_no_output() {
    let (dir, mut request) = corpus("interrupt");
    let dir = &dir.0;
    // tolerances of zero and many rows: without the interrupt this fit runs far longer than the test
    let story = vec!["the cat sat on the mat ."; 40].join("\n");
    let many = vec![story.as_str(); 400];
    let mut manifest: Value =
        serde_json::from_slice(&std::fs::read(dir.join("population.json")).unwrap()).unwrap();
    manifest["readout"] = split(dir, "read.txt", 100, &many);
    let manifest = manifest.to_string();
    std::fs::write(dir.join("population.json"), &manifest).unwrap();
    for name in ["statistics", "readout", "heldout"] {
        request[name]["sha256"] = json!(sha256_hex(manifest.as_bytes()));
    }
    request["readout_fit"]["sentences"] = json!(1_000_000);
    request["readout_fit"]["limits"] = json!({"positions": 1_000_000, "values": 100_000_000, "iterations": 1_000_000,
        "trials": 32, "memory": 10, "ftol": 0.0, "gtol": 0.0, "at_limit": "fail"});
    std::fs::write(dir.join("r.json"), request.to_string()).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_qlm"))
        .current_dir(dir)
        .env_clear()
        .args(["fit", "r.json", "stopped", "stopped.progress", CREATED])
        .stderr(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let reading = || {
        std::fs::read_to_string(dir.join("stopped.progress"))
            .is_ok_and(|t| t.contains("\"stage\":\"readout\""))
    };
    while !reading() {
        assert!(child.try_wait().unwrap().is_none(), "ended by itself");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    // SAFETY: the process is this test's own child, not yet waited for, so its id is still its own.
    assert_eq!(unsafe { libc::kill(child.id() as i32, libc::SIGINT) }, 0);
    let out = child.wait_with_output().unwrap();
    let error = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(out.status.code(), Some(2), "{error}");
    assert!(error.contains("cancelled during readout"), "{error}");
    assert!(out.stdout.is_empty());
    let last = progress(dir, "stopped").pop().unwrap();
    assert_eq!(last["event"], "cancelled");
    let left: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.contains("stopped"))
        .collect();
    assert_eq!(left, ["stopped.progress"]);
}
