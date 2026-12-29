//! The supported acquisition route: a model acquired, answered before it is written, saved, and answered again after
//! a cold open, all through `qlm_api` and one evaluator (`Loaded::answer`).
use qlm_api::acquisition::{self, acquire, Acquired, Limits, Refusal};
use qlm_api::{load, Checkpoint, Loaded};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const CREATED: &str = "2026-12-27T00:00:00Z";
const MAX_TOKENS: usize = 64;

fn limits() -> Limits {
    Limits {
        documents: 32,
        tokens: 64,
        paths: 4096,
        trials: 10000,
        rules: 31,
        positions: 200,
        symbols: 20,
    }
}

fn corpus() -> String {
    "A x A x\nB y B y\n".repeat(12)
}

/// One acquisition, shared by the tests: the search is deterministic, so every test sees the same model.
fn acquired() -> &'static Acquired {
    static ONE: OnceLock<Acquired> = OnceLock::new();
    ONE.get_or_init(|| acquire(&corpus(), limits(), &|| false, &mut |_| true).unwrap())
}

/// Distributions with derivations, a multi-token prompt, an unfamiliar word, an empty prompt, a sampled
/// continuation and three refused requests.
const REQUESTS: &[&str] = &[
    r#"{"prompt":"A x A","max_tokens":2,"distribution":true,"derivations":true}"#,
    r#"{"prompt":"B y B y B","max_tokens":3,"distribution":true,"derivations":true}"#,
    r#"{"prompt":"Zorvik Elmina Zorvik","max_tokens":2,"distribution":true,"derivations":true}"#,
    r#"{"prompt":"","max_tokens":1,"distribution":true}"#,
    r#"{"prompt":"A x","max_tokens":3,"sample":{"temperature":1.0,"uniforms":[0.1,0.5,0.9]}}"#,
    r#"{"prompt":"A","max_tokens":1,"unknown":true}"#,
    r#"{"prompt":"A","max_tokens":1,"edits":[]}"#,
    "not a request",
];

/// Each request's whole answer, or its refusal, as one line.
fn answers(model: &Loaded) -> Vec<String> {
    let line = |r: &str| match model.answer(r, false) {
        Ok(v) => v.to_string(),
        Err(e) => format!("refused: {e}"),
    };
    REQUESTS.iter().map(|r| line(r)).collect()
}

fn tmp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qlm-api-save-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn open(path: &Path) -> (Loaded, Value) {
    load(path.to_str().unwrap(), MAX_TOKENS).unwrap()
}

/// Every answer before saving equals the answer after a cold open, byte for byte, and so do the header, the
/// checkpoint id and the whole manifest: no field differs after saving (the unwritten checkpoint's `path` is empty,
/// and no answer or header reads it).
#[test]
fn the_unsaved_model_answers_as_the_saved_one_does() {
    let a = acquired();
    let (before, header) = acquisition::before_save(a, CREATED, MAX_TOKENS).unwrap();
    let expected = answers(&before);
    assert!(
        expected[..5].iter().all(|l| !l.starts_with("refused")),
        "{expected:?}"
    );
    assert!(
        expected[5..].iter().all(|l| l.starts_with("refused")),
        "{expected:?}"
    );
    assert!(expected[0].contains("\"derivations\"") && expected[0].contains("\"distribution\""));

    let dir = tmp("compare");
    let out = dir.join("model");
    let id = acquisition::save(a, &out, CREATED).unwrap();
    assert_eq!(header["checkpoint_id"], id);
    let unsaved = acquisition::unsaved(a, CREATED).unwrap();
    let saved = Checkpoint::open(&out).unwrap();
    assert_eq!(unsaved.id, saved.id);
    assert_eq!(unsaved.manifest, saved.manifest);
    assert_eq!(unsaved.vocab, saved.vocab);
    assert_eq!(unsaved.arrays, saved.arrays);
    assert_eq!(unsaved.ints, saved.ints);
    assert_eq!(unsaved.path, PathBuf::new());

    let (cold, cold_header) = open(&out);
    assert_eq!(cold_header, header);
    assert_eq!(answers(&cold), expected);
    // deterministic replay: a second cold open answers the same
    let (again, again_header) = open(&out);
    assert_eq!(again_header, header);
    assert_eq!(answers(&again), expected);
    // the id does not cover `created`
    let later = acquisition::unsaved(a, "2027-01-01T00:00:00Z").unwrap();
    assert_eq!(later.id, id);
    std::fs::remove_dir_all(dir).unwrap();
}

/// The saved provenance names this route and the running program; the caller chooses neither.
#[test]
fn a_saved_model_records_its_route_and_engine() {
    let dir = tmp("provenance");
    let out = dir.join("model");
    acquisition::save(acquired(), &out, CREATED).unwrap();
    let ck = Checkpoint::open(&out).unwrap();
    let p = ck.provenance();
    assert_eq!(p["entry_point"], acquisition::ENTRY_POINT);
    assert_eq!(p["entry_point"], "qlm_api::acquisition::save");
    assert_eq!(p["hashes"]["engine"], qlm_api::engine_digest().unwrap());
    std::fs::remove_dir_all(dir).unwrap();
}

fn listing(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut all: Vec<_> = (std::fs::read_dir(dir).unwrap().flatten())
        .flat_map(|e| {
            let p = e.path();
            if p.is_dir() {
                listing(&p)
            } else {
                vec![(p.clone(), std::fs::read(&p).unwrap())]
            }
        })
        .collect();
    all.sort();
    all
}

/// Saving over an existing directory, empty, holding a file, or a saved model, is refused and changes nothing.
#[test]
fn saving_to_an_existing_directory_is_refused_and_leaves_it_untouched() {
    let dir = tmp("exists");
    let occupied = dir.join("occupied");
    std::fs::create_dir(&occupied).unwrap();
    std::fs::write(occupied.join("keep.txt"), "mine").unwrap();
    let model = dir.join("model");
    acquisition::save(acquired(), &model, CREATED).unwrap();
    let before = listing(&dir);
    for out in [&occupied, &model] {
        let refused = acquisition::save(acquired(), out, "2027-01-01T00:00:00Z").unwrap_err();
        assert!(
            matches!(&refused, Refusal::Engine(e) if e.contains("exists")),
            "{refused:?}"
        );
    }
    assert_eq!(listing(&dir), before);
    std::fs::remove_dir_all(dir).unwrap();
}

/// A limit the codec cannot hold is a typed refusal, before any search.
#[test]
fn an_acquisition_refusal_is_typed() {
    let refused = |l: Limits| acquire(&corpus(), l, &|| false, &mut |_| true).err();
    let codec = Some(Refusal::Limit("codec"));
    assert_eq!(
        refused(Limits {
            rules: 0,
            ..limits()
        }),
        codec
    );
    assert_eq!(
        refused(Limits {
            tokens: 0,
            ..limits()
        }),
        codec
    );
    assert_eq!(
        refused(Limits {
            paths: usize::MAX,
            ..limits()
        }),
        codec
    );
    assert_eq!(
        refused(Limits {
            symbols: 1 << 20,
            ..limits()
        }),
        codec
    );
    assert_eq!(
        refused(Limits {
            trials: 1,
            ..limits()
        }),
        Some(Refusal::Limit("trials"))
    );
}

/// The example reaches every step through `qlm_api` alone.
#[test]
fn the_example_names_no_engine_crate_but_qlm_api() {
    let src = include_str!("../examples/acquire_save.rs");
    for other in ["qlm_block", "qlm_format", "qlm_wgraph", "qlm_program"] {
        assert!(!src.contains(other), "the example names {other}");
    }
    assert!(src.contains("qlm_api::acquisition"));
}
