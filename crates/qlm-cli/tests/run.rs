//! `qlm run`: a whole model answering requests from its checkpoint alone. A synthetic checkpoint with
//! an open vocabulary: no data needed.
mod common;

use common::{base, qlm, text, Tmp};
use qlm_block::sections::{self, CompositionStage};
use qlm_block::*;
use qlm_format::Checkpoint;
use serde_json::{json, Value};

fn composed(tag: &str) -> (Tmp, String, String) {
    let (t, base, _, v1) = base(tag, &["<unk>"]);
    let vocab = SpellVocab::new(v1, 0, "abc?".chars().collect(), 3).unwrap();
    let words: Vec<(Vec<u16>, f64)> = (["ab", "cab", "a"].iter())
        .map(|w| (w.chars().map(|c| vocab.symbol(c) as u16).collect(), 1.0))
        .collect();
    let s = Sections {
        spell: Some(SpellSection {
            max_words: None,
            ngram: std::sync::Arc::new(CharNgram::count(&words, 3, vocab.n_sym()).unwrap()),
            vocab,
            params: SpellParams {
                lam: 0.9,
                half: 1e9,
                beta: 40.0,
                max_len: 6,
            },
            text: "sentences/1".into(),
        }),
        composition: vec![CompositionStage::Spell],
        ..Default::default()
    };
    let exposure = json!({"fitted": {"value": "no"}});
    let prov = (["spell", "composition"].iter())
        .map(|n| {
            (
                n.to_string(),
                json!({"writer": "test", "sources": [], "exposure": exposure}),
            )
        })
        .collect();
    let out = t.0.join("composed");
    let bk = Checkpoint::open(&base).unwrap();
    sections::write(&bk, &out, &s, &prov, &[], "now").unwrap();
    let path = |p: std::path::PathBuf| p.to_str().unwrap().to_string();
    (t, path(out), path(base))
}

/// The lines `qlm run` prints for `requests`, and its exit code.
fn run(t: &Tmp, ckpt: &str, requests: &[Value]) -> (Vec<Value>, Option<i32>) {
    run_with(t, ckpt, requests, &[])
}

/// As [`run`], with further arguments.
fn run_with(t: &Tmp, ckpt: &str, requests: &[Value], more: &[&str]) -> (Vec<Value>, Option<i32>) {
    let f = t.0.join("requests.jsonl");
    let lines: Vec<String> = requests.iter().map(|r| r.to_string()).collect();
    std::fs::write(&f, lines.join("\n")).unwrap();
    let mut args = vec!["run", ckpt, f.to_str().unwrap(), "--max-tokens", "40"];
    args.extend_from_slice(more);
    let out = qlm(&args);
    let lines = text(&out.stdout);
    let parse = |l| serde_json::from_str(l).unwrap();
    (lines.lines().map(parse).collect(), out.status.code())
}

#[test]
fn it_says_what_answers_and_answers_each_request_alone() {
    let (t, ckpt, _) = composed("run");
    let id = Checkpoint::open(&ckpt).unwrap().id;
    let greedy = json!({"prompt": "wb wc cab", "max_tokens": 5, "ends": 0});
    let sampled = |u: f64| {
        json!({"prompt": "wb wc", "max_tokens": 9, "ends": 0,
               "sample": {"temperature": 0.7, "top": 5, "uniforms": [u, u, u]}})
    };
    let admitted = json!({"prompt": "wb wc .", "close": true, "max_tokens": 2, "ends": 0,
        "admission": {"story_read": {"observed": "all", "statistical": 1}, "memory": null}});
    let (out, code) = run(
        &t,
        &ckpt,
        &[greedy.clone(), sampled(0.1), sampled(0.9), admitted, greedy],
    );
    assert_eq!((out.len(), code), (6, Some(0)), "{out:?}");
    let head = &out[0];
    assert_eq!(head["checkpoint_id"], id.as_str());
    assert_eq!(head["engine_revision"], qlm_format::ENGINE_REVISION);
    assert_eq!(head["exposure"]["spell"]["fitted"]["value"], "no");
    let record = &out[1]["record"];
    assert_eq!(
        (&record["model_id"], &record["composition"]),
        (&json!(id), &json!(id))
    );
    assert_eq!(
        (&record["read_policy"], &record["admission"]),
        (&json!("none"), &json!("off"))
    );
    assert_eq!(out[1]["ids"].as_array().unwrap().len(), 5);
    assert_eq!(out[1], out[5], "a request does not see the ones before it");
    // one draw for each number given
    assert_eq!(out[2]["ids"].as_array().unwrap().len(), 3);
    assert_ne!(out[2]["ids"], out[3]["ids"]);
    assert_eq!(
        out[4]["record"]["admission"]["story_read"]["statistical"],
        1
    );
}

#[test]
fn timings_are_added_only_when_asked_and_change_nothing_else() {
    let (t, ckpt, _) = composed("timings");
    let req = [
        json!({"prompt": "wb wc cab", "max_tokens": 5, "ends": 0}),
        json!({"prompt": "wb wc", "max_tokens": 3, "ends": 0}),
    ];
    let (plain, code) = run(&t, &ckpt, &req);
    assert_eq!(code, Some(0));
    assert!(plain.iter().all(|l| l.get("timings").is_none()));
    // the flag may come anywhere among the arguments
    let (timed, code) = run_with(&t, &ckpt, &req, &["--timings"]);
    assert_eq!((timed.len(), code), (3, Some(0)));
    assert!(timed[0]["timings"]["load_s"].as_f64().unwrap() >= 0.0);
    for (p, x) in plain.iter().zip(&timed) {
        let mut x = x.clone();
        let tm = x.as_object_mut().unwrap().remove("timings").unwrap();
        assert_eq!(p, &x, "the timed run answers the same");
        if p.get("ids").is_some() {
            for k in ["session_s", "prompt_s", "generate_s", "ids_per_s"] {
                assert!(tm[k].as_f64().unwrap() >= 0.0, "{k}");
            }
            assert_eq!(tm["ids"], json!(p["ids"].as_array().unwrap().len()));
            assert_eq!(
                tm["prompt_ids"],
                json!(p["prompt_ids"].as_array().unwrap().len())
            );
            assert_eq!(tm["text_bytes"], json!(p["text"].as_str().unwrap().len()));
        }
    }
}

#[test]
fn a_bad_request_is_answered_with_its_error_and_the_next_one_runs() {
    let (t, ckpt, _) = composed("run-bad");
    let good = json!({"prompt": "wb", "max_tokens": 1});
    let bad = [
        (json!({"prompt": "wb"}), "max_tokens"),
        (json!({"prompt": 3, "max_tokens": 1}), "prompt"),
        (
            json!({"prompt": "wb", "max_tokens": 1, "temprature": 1}),
            "temprature",
        ),
        (
            json!({"prompt": "wb", "max_tokens": 1, "sample": {"uniforms": [0.5], "k": 2}}),
            "sample",
        ),
        (
            json!({"prompt": "wb", "max_tokens": 1, "sample": {"uniforms": [1.5]}}),
            "uniform",
        ),
        (
            json!({"prompt": "wb", "max_tokens": 1, "admission": {"x": null}}),
            "reader",
        ),
        (json!([1]), "object"),
    ];
    let mut requests: Vec<Value> = bad.iter().map(|b| b.0.clone()).collect();
    requests.push(good);
    let (out, code) = run(&t, &ckpt, &requests);
    assert_eq!((out.len(), code), (bad.len() + 2, Some(1)));
    for (a, (_, want)) in out[1..].iter().zip(&bad) {
        assert!(a["error"].as_str().unwrap().contains(want), "{want}: {a}");
    }
    assert!(out.last().unwrap().get("error").is_none());
    // the limit on a document's length holds, and what came before it is kept
    let (out, code) = run(
        &t,
        &ckpt,
        &[json!({"prompt": "wb", "max_tokens": 99, "ends": 0})],
    );
    assert!(out[1]["error"].is_string() && code == Some(1), "{out:?}");
    assert_eq!(out[1]["ids"].as_array().unwrap().len(), 39);
}

#[test]
fn a_checkpoint_it_cannot_run_whole_is_refused() {
    let (_t, _, base) = composed("run-base");
    let out = qlm(&["run", &base]);
    assert_eq!(out.status.code(), Some(2));
    assert!(
        text(&out.stderr).contains("no composition"),
        "{}",
        text(&out.stderr)
    );
}

#[test]
fn memory_is_measured_between_the_stages_qlm_run_loads_by_and_for_one_request() {
    // qlm info --memory loads as qlm run loads (a composed checkpoint)
    let (_t, ckpt, _) = composed("info-memory");
    let p = ckpt.as_str();
    let out = qlm(&["info", p, "--memory", "--json"]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    let r: Value = serde_json::from_slice(&out.stdout).unwrap();
    let m = &r["memory"];
    assert_eq!(m["source"], "runtime");
    let stages: Vec<&str> = (m["stages"].as_array().unwrap().iter())
        .map(|s| s["stage"].as_str().unwrap())
        .collect();
    assert_eq!(
        stages,
        [
            "checkpoint opened and verified",
            "sections",
            "text layer",
            "composition",
            "model"
        ]
    );
    let stored = r["bytes"].as_u64().unwrap();
    assert!(
        m["stages"][0]["live_after"].as_u64().unwrap() >= stored,
        "the opened checkpoint holds its arrays"
    );
    assert!(m["load_peak"].as_u64().unwrap() >= m["loaded_live"].as_u64().unwrap());
    assert!(m.get("request").is_none());
    let out = qlm(&[
        "info",
        p,
        "--memory",
        "--json",
        "--prompt",
        "wa wb",
        "--max-tokens",
        "3",
    ]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    let r: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(r["memory"]["request"]["prompt_ids"].as_u64().unwrap() > 0);
    assert!(
        r["memory"]["request"]["peak_above_loaded"]
            .as_u64()
            .unwrap()
            > 0
    );
    let out = qlm(&["info", p, "--prompt", "ab"]);
    assert!(
        !out.status.success(),
        "a prompt without --memory is refused"
    );
    let s = text(&qlm(&["info", p, "--memory"]).stdout);
    assert!(s.contains("memory     heap bytes requested"), "{s}");
}
