//! `qlm fit` over a finished checkpoint: its exact memory counted from another text, and the mixture fitted again.
use qlm_api::base::parent::{Parent, Unfit};
use qlm_api::base::{Refusal, Stage, Task};
use qlm_block::sections::{replace, Sections};
use qlm_format::{sha256_hex, Checkpoint};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CREATED: &str = "2026-12-21T00:00:00Z";
const A: &str = "the cat sat on the mat .\nthe cat ran to the dog .\na dog saw the cat .";
const B: &str = "a dog ran to the mat .\nthe dog sat on the cat .\nthe cat saw a dog .";
const ZORBIN: &str = "the zorbin sat on the mat .\na cat saw the zorbin .";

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

/// Write one manifest, its document ids following on from `first`, and give each split as a request does.
fn population(dir: &Path, name: &str, first: usize, splits: &[(&str, &[&str])]) -> Vec<Value> {
    let mut id = first;
    let mut manifest = json!({});
    for (role, stories) in splits {
        let mut ids = vec![];
        for story in *stories {
            ids.extend(story.lines().map(|_| id.to_string()));
            id += 1;
        }
        let file = format!("{name}-{role}.txt");
        let write = |file: &str, text: String| {
            std::fs::write(dir.join(file), &text).unwrap();
            sha256_hex(text.as_bytes())
        };
        manifest[role] = json!({"text": file, "text_sha256": write(&file, stories.join("\n")),
            "story_ids_sha256": write(&format!("{file}.story"), ids.join("\n"))});
    }
    let manifest = manifest.to_string();
    let path = dir.join(format!("{name}.json"));
    std::fs::write(&path, &manifest).unwrap();
    let sha = sha256_hex(manifest.as_bytes());
    let split = |(role, _): &(&str, _)| json!({"manifest": path, "sha256": sha, "role": role});
    splits.iter().map(split).collect()
}

fn fit(dir: &Path, request: &Value, out: &str) -> Output {
    let name = format!("{out}.json");
    std::fs::write(dir.join(&name), request.to_string()).unwrap();
    let progress = format!("{out}.progress");
    qlm(dir, &["fit", &name, out, &progress, CREATED])
}

fn saved(dir: &Path, request: &Value, out: &str) -> (Value, Checkpoint) {
    let result = fit(dir, request, out);
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{error}");
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    let ck = Checkpoint::open(dir.join(out)).unwrap();
    assert_eq!(report["checkpoint_id"], ck.id);
    (report, ck)
}

/// A finished base, and the request that counts its own text again.
fn base(tag: &str) -> (Dir, Checkpoint, Value) {
    let dir = std::env::temp_dir().join(format!("qlm-fit-recount-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let dir = Dir(dir);
    let roles: [(&str, &[&str]); 3] = [
        ("statistics", &[A, B, A, B]),
        ("readout", &[B, ZORBIN, A]),
        ("heldout", &[A, B, ZORBIN, A]),
    ];
    let splits = population(&dir.0, "first", 0, &roles);
    let limits = |positions: usize| {
        json!({"positions": positions, "values": 100_000, "iterations": 200, "trials": 32, "memory": 10,
            "ftol": 1e-9, "gtol": 1e-5, "at_limit": "fail"})
    };
    let request = json!({
        "statistics": splits[0], "readout": splits[1], "heldout": splits[2],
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
    let (_, ck) = saved(&dir.0, &request, "base");
    let again = json!({
        "parent": {"path": dir.0.join("base"), "id": ck.id},
        "text": [splits[0], splits[1]],
        "heldout": splits[2],
        "mixture": {"start": [1.0, 0.0], "limits": limits(45)},
    });
    (dir, ck, again)
}

#[test]
fn the_parents_own_text_gives_its_memory_and_weights_again() {
    let (dir, parent, request) = base("same");
    let (report, copy) = saved(&dir.0, &request, "copy");
    for part in ["config", "arrays", "vocab", "format_version"] {
        assert_eq!(copy.manifest[part], parent.manifest[part], "{part}");
    }

    let (old, new) = (parent.provenance(), copy.provenance());
    assert_eq!(new["model"], old["model"], "the base is the parent's");
    let step = &new["parents"][0];
    assert_eq!(step["id"], parent.id);
    let replaced = json!(["exact_memory", "mixture", "composition"]);
    assert_eq!(step["replaced"], replaced);
    for key in ["hashes", "engine_revision"] {
        assert_eq!(step["recorded"][key], old[key], "{key}");
    }
    assert_eq!(new["hashes"]["engine"], report["engine"]);
    // the copy names the route that made it, and keeps its parent's apart
    assert_eq!(old["entry_point"], "qlm fit");
    assert_eq!(new["entry_point"], "qlm fit with a parent");
    assert_eq!(step["recorded"]["entry_point"], "qlm fit");
    assert_ne!(new["hashes"]["population"], old["hashes"]["population"]);

    let (old, new) = (&old["sections"], &new["sections"]);
    let memory = &new["exact_memory"];
    let sent = std::fs::read(dir.0.join("copy.json")).unwrap();
    assert_eq!(memory["request_sha256"], sha256_hex(&sent));
    assert_eq!(memory["settings"], old["exact_memory"]["settings"]);
    assert_eq!(memory["sources"], old["exact_memory"]["sources"]);
    let splits = &memory["counted"]["splits"];
    assert_eq!(splits, &report["corpus"]["text"]);
    let text = std::fs::read(dir.0.join("first-readout.txt")).unwrap();
    assert_eq!(splits[1]["text_sha256"], sha256_hex(&text));
    for key in ["fit", "settings", "sources"] {
        assert_eq!(new["mixture"][key], old["mixture"][key], "{key}");
    }

    let again = saved(&dir.0, &request, "again").1;
    assert_eq!(again.id, copy.id);
}

/// The start weight is one that the default JSON reader misses by a unit in the last place.
#[test]
fn a_real_of_the_request_is_read_as_its_digits_name_it() {
    let (dir, _, request) = base("reals");
    let start = "0.18114780545376238";
    let text = request.to_string();
    let changed = text.replace("\"start\":[1.0,0.0]", &format!("\"start\":[1.0,{start}]"));
    assert_ne!(text, changed);
    std::fs::write(dir.0.join("reals.json"), changed).unwrap();
    let out = qlm(&dir.0, &["fit", "reals.json", "reals", "progress", CREATED]);
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{error}");
    let ck = Checkpoint::open(dir.0.join("reals")).unwrap();
    let mixture = &ck.provenance()["sections"]["mixture"];
    assert_eq!(mixture["settings"]["start"], json!(["1.0", start]));
}

#[test]
fn another_text_changes_the_memory_and_the_weights_and_nothing_else() {
    let (dir, parent, mut request) = base("other");
    let more: [(&str, &[&str]); 1] = [("more", &["the plum sat .\na plum ran .", B])];
    let more = population(&dir.0, "more", 50, &more);
    request["text"].as_array_mut().unwrap().extend(more);
    std::fs::write(dir.0.join("plan.json"), request.to_string()).unwrap();
    let plan = qlm(&dir.0, &["fit", "plan.json", "--plan"]);
    let plan: Value = serde_json::from_slice(&plan.stdout).unwrap();
    let more = &plan["text"][2];
    // plum is not a word of the parent
    assert_eq!((&more["words"], &more["unknown"]), (&json!(28), &json!(2)));

    let (report, copy) = saved(&dir.0, &request, "copy");
    assert_eq!(report["corpus"], plan);
    let stages = report["stages"].as_array().unwrap().iter();
    let names: Vec<_> = stages.map(|s| s["stage"].as_str().unwrap()).collect();
    assert_eq!(names, ["exact_memory", "mixture"]);
    assert_eq!(copy.arrays, parent.arrays, "every array of the base");
    assert_eq!(copy.vocab, parent.vocab);
    assert_ne!(copy.ints, parent.ints);
    assert_ne!(copy.config("mixture"), parent.config("mixture"));
    let floor = |ck: &Checkpoint| ck.config("mixture").unwrap()["exact"]["floor"].clone();
    assert_eq!(floor(&copy), floor(&parent));
    assert_eq!(copy.config("exact_memory"), parent.config("exact_memory"));

    // a copy is itself a parent, and its history grows
    request["parent"] = json!({"path": dir.0.join("copy"), "id": copy.id});
    let next = saved(&dir.0, &request, "next").1;
    let parents = next.provenance()["parents"].as_array().unwrap();
    let ids: Vec<_> = parents.iter().map(|p| p["id"].as_str().unwrap()).collect();
    assert_eq!(ids, [&parent.id, &copy.id]);
    assert_eq!(next.manifest["arrays"], copy.manifest["arrays"]);
}

/// The parent as the older general replacement writes it, whose format is 2.
fn older(dir: &Path, parent: &Checkpoint) -> Value {
    let sections = Sections::from_checkpoint(parent).unwrap();
    let written = parent.provenance()["sections"].as_object().unwrap().clone();
    let written: BTreeMap<String, Value> = written.into_iter().collect();
    let path = dir.join("older");
    let id = replace(
        parent,
        &path,
        &sections,
        &written,
        None,
        qlm_block::sections::EntryPoint::PythonBinding,
        CREATED,
    )
    .unwrap();
    json!({"path": path, "id": id})
}

#[test]
fn each_refusal_is_typed_and_writes_nothing() {
    let (dir, parent, request) = base("refuse");
    let refusal = |r: &Value| Task::new(r.to_string().as_bytes(), &|| false).err();

    let mut r = request.clone();
    r["parent"]["id"] = json!("0");
    let error = String::from_utf8(fit(&dir.0, &r, "wrong").stderr).unwrap();
    assert!(error.contains("parent: its id is"), "{error}");
    assert!(!dir.0.join("wrong").exists());
    let id = refusal(&r);
    assert!(matches!(id, Some(Refusal::Parent(Unfit::Id { expected, .. })) if expected == "0"));
    let mut r = request.clone();
    r["parent"] = older(&dir.0, &parent);
    let format = refusal(&r);
    assert!(matches!(format, Some(Refusal::Parent(Unfit::Format(2)))));

    let undeclared = |change: &dyn Fn(&mut Value)| {
        let mut r = request.clone();
        change(&mut r);
        match refusal(&r) {
            Some(Refusal::Request(e)) => e.to_string().contains("unknown field"),
            _ => false,
        }
    };
    // the memory's settings are the parent's: a request cannot state them again
    assert!(undeclared(&|r| r["exact_memory"] = json!({"order": 5})));
    assert!(undeclared(&|r| r["mixture"]["floor"] = json!(1e-30)));
    // without a parent it is read as a base model's request, which this is not
    let mut r = request.clone();
    r.as_object_mut().unwrap().remove("parent");
    assert!(matches!(refusal(&r), Some(Refusal::Request(_))));
}

#[test]
fn a_parent_opens_with_its_own_vocabulary() {
    let (_dir, parent, request) = base("open");
    let named: Parent = serde_json::from_value(request["parent"].clone()).unwrap();
    let opened = named.open().unwrap();
    assert_eq!(opened.checkpoint.id, parent.id);
    let word = |w: &str| opened.text.encode(w).unwrap();
    assert_eq!(word("plum"), [opened.text.unk().unwrap()]);
    assert_ne!(word("cat"), word("plum"));
}

#[test]
fn a_stop_names_the_stage_it_reached() {
    let (_dir, _, request) = base("cancel");
    let request = request.to_string();
    let stopped = Task::new(request.as_bytes(), &|| true).err();
    assert!(matches!(stopped, Some(Refusal::Cancelled(Stage::Corpus))));
    for stop in [Stage::ExactMemory, Stage::Mixture] {
        // the cancel check is shared with a fit's worker threads, so it is atomic
        let reached = std::sync::atomic::AtomicBool::new(false);
        let task = Task::new(request.as_bytes(), &|| false).unwrap();
        let relaxed = std::sync::atomic::Ordering::Relaxed;
        let note = |stage, _| {
            if stage == stop {
                reached.store(true, relaxed)
            }
        };
        let result = task.fit(&|| reached.load(relaxed), &note);
        assert!(matches!(result.err(), Some(Refusal::Cancelled(s)) if s == stop));
    }
}

/// The documented example is a whole request: only the parent it names is missing.
#[test]
fn the_documented_example_is_a_valid_request() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/examples/fit-recount-request.json");
    let result = Task::new(&std::fs::read(path).unwrap(), &|| false);
    assert!(matches!(result.err(), Some(Refusal::Format(_))));
}
