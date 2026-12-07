//! The model sections (qlm_block::sections::model: `readout_refit`, `story_read`,
//! `interaction`, `story_params`) and the dependency manifest:
//! - round trip: a checkpoint written with them loads as the base model composed in memory
//!   (`with_readout` by assignment, `with_story_read`, `with_interaction`,
//!   `StoryMemory::with_params`), with identical parts and bit-identical story scores and
//!   sessions; the base checkpoint still loads as the base model;
//! - identity: the dependency manifest is part of the id (order-independent, content-dependent);
//! - refusals: a section without its feature and the reverse, unknown fields, shapes that do not
//!   fit the model, distance arrays without the flag, non-finite readouts, story coefficients
//!   on a model without story memory, malformed dependencies; an engine without the features
//!   refuses the checkpoint.

mod common;

use common::story_ck::{checkpoint, tmp};
use common::{memory, PARAMS};
use qlm_block::bench_data::{self, lcg};
use qlm_block::sections::{self, Dependency, MODEL_FEATURES};
use qlm_block::*;
use qlm_format::Checkpoint;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn rand(n: usize, scale: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| scale * lcg(&mut s)).collect()
}

fn base_model() -> Model {
    let mut m = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    m.story = Some(memory(m.v1(), PARAMS, 7));
    m
}

fn parts(m: &Model) -> ModelSections {
    let (rows, d, din, w) = (m.embed.rows(), m.d(), m.first_pass_width(), 3);
    let read = StoryRead::new(StoryReadParts {
        window: w,
        d,
        din,
        rank: 2,
        values: rand(rows * d, 0.5, 3),
        q: rand(din * 2, 0.6, 4),
        k: rand(d * 2, 0.6, 5),
        distance: Some(DistanceParts {
            value_maps: rand(w * d * d, 0.4, 6),
            query_bias: rand(din * w, 0.5, 7),
            bias: rand(w, 0.8, 8),
        }),
    })
    .unwrap();
    let width = m.width();
    let block = Interaction::new(InteractionParts {
        din: width,
        rank: 3,
        dout: 2 * d,
        at: 0,
        mu: rand(width, 0.3, 9),
        sd: rand(width, 0.4, 10).iter().map(|x| 0.6 + x.abs()).collect(),
        p: rand(width * 3, 0.4, 11),
        r: rand(width * 3, 0.4, 12),
        o: rand(3 * 2 * d, 0.4, 13),
    })
    .unwrap();
    ModelSections {
        readout: Some(Readout {
            din: m.readout.din,
            v1: m.readout.v1,
            w: rand(m.readout.w.len(), 0.7, 14),
        }),
        story_read: Some(read),
        interaction: Some(block),
        story_params: Some(StoryParams {
            cache_content: 0.0,
            ..PARAMS
        }),
    }
}

fn prov(ms: &ModelSections) -> BTreeMap<String, Value> {
    let p = json!({"writer": "tests/model_sections.rs", "sources": [{"path": "synthetic", "sha256": "0"}]});
    let mut out = BTreeMap::new();
    for (n, present) in [
        ("readout_refit", ms.readout.is_some()),
        ("story_read", ms.story_read.is_some()),
        ("interaction", ms.interaction.is_some()),
        ("story_params", ms.story_params.is_some()),
    ] {
        if present {
            out.insert(n.to_string(), p.clone());
        }
    }
    out
}

fn dep(path: &str, c: char) -> Dependency {
    Dependency {
        path: path.into(),
        sha256: std::iter::repeat_n(c, 64).collect(),
    }
}

fn write(
    dir: &Path,
    name: &str,
    base: &Checkpoint,
    ms: ModelSections,
    deps: &[Dependency],
) -> qlm_format::Result<(PathBuf, String)> {
    let out = dir.join(name);
    let s = Sections {
        model: ms,
        ..Default::default()
    };
    let p = prov(&s.model);
    sections::write(base, &out, &s, &p, deps, "now").map(|id| (out, id))
}

fn stories(m: &Model) -> Vec<Vec<Vec<usize>>> {
    (0..3)
        .map(|k| {
            (0..5)
                .map(|i| {
                    let mut s = bench_data::sentence(3 + (k + i) % 4, m.v, (10 * k + i) as u64);
                    *s.last_mut().unwrap() = m.end();
                    s
                })
                .collect()
        })
        .collect()
}

const LIMITS: StoryLimits = StoryLimits { max_tokens: 1000 };

/// The base model composed in memory, as the research loader composes it.
fn composed(m: &Model, ms: &ModelSections) -> Model {
    let mut c = m.clone();
    if let Some(r) = &ms.readout {
        c.readout = r.clone();
    }
    let mut c = c
        .with_story_read(ms.story_read.clone())
        .unwrap()
        .with_interaction(ms.interaction.clone())
        .unwrap();
    if let Some(p) = ms.story_params {
        c.story = Some(c.story.as_ref().unwrap().with_params(p).unwrap());
    }
    c
}

#[test]
fn model_sections_round_trip_to_the_composed_model() {
    let dir = tmp("model-sections");
    let m = base_model();
    let bp = checkpoint(&dir, &m, m.story.as_ref().unwrap(), |_, _| {});
    let base = Checkpoint::open(&bp).unwrap();
    let ms = parts(&m);
    let (p, id) = write(&dir, "all", &base, ms.clone(), &[dep("a.npz", 'a')]).unwrap();
    let ck = Checkpoint::open(&p).unwrap();
    assert_eq!(ck.id, id);
    assert_eq!(ck.format_version(), 1, "model sections are float64 only");
    let got = Model::from_checkpoint(&ck).unwrap();
    let want = composed(&Model::from_checkpoint(&base).unwrap(), &ms);
    assert_eq!(got.readout, want.readout);
    assert_eq!(got.story_read, want.story_read);
    assert_eq!(got.interaction, want.interaction);
    assert_eq!(
        got.story.as_ref().unwrap().params,
        want.story.as_ref().unwrap().params
    );
    // the sections read back as written; no composition stage
    let s = Sections::from_checkpoint(&ck).unwrap();
    assert_eq!(s.model, ms);
    assert!(s.composition.is_empty() && !s.is_empty());
    assert_eq!(
        ck.provenance()["dependencies"],
        json!([{"path": "a.npz", "sha256": "a".repeat(64)}])
    );
    // every part acts, and the loaded model scores and runs as the composed one, bit for bit
    let plain = Model::from_checkpoint(&base).unwrap();
    for story in stories(&m) {
        let a = score_story(&got, &story, &Policy::Threshold, LIMITS).unwrap();
        assert_eq!(
            a,
            score_story(&want, &story, &Policy::Threshold, LIMITS).unwrap()
        );
        assert_ne!(
            a,
            score_story(&plain, &story, &Policy::Threshold, LIMITS).unwrap()
        );
        let mut s1 = StorySession::new(&got, Policy::Threshold, LIMITS).unwrap();
        let mut s2 = StorySession::new(&want, Policy::Threshold, LIMITS).unwrap();
        for &y in story.iter().flatten() {
            assert_eq!(s1.next_log_probs(), s2.next_log_probs());
            assert_eq!(s1.push(y).unwrap(), s2.push(y).unwrap());
        }
    }
    // the base checkpoint still loads as the base model
    assert!(plain.story_read.is_none() && plain.interaction.is_none());
    assert_eq!(plain.readout, m.readout);
    assert!(ModelSections::from_checkpoint(&base).unwrap().is_empty());
    // each section alone
    for (i, n) in ["readout_refit", "story_read", "interaction", "story_params"]
        .iter()
        .enumerate()
    {
        let mut one = ModelSections::default();
        match i {
            0 => one.readout = ms.readout.clone(),
            1 => one.story_read = ms.story_read.clone(),
            2 => one.interaction = ms.interaction.clone(),
            _ => one.story_params = ms.story_params,
        }
        let (p, _) = write(&dir, n, &base, one.clone(), &[]).unwrap();
        let ck = Checkpoint::open(&p).unwrap();
        assert!(ck.provenance().get("dependencies").is_none());
        let got = Model::from_checkpoint(&ck).unwrap();
        let want = composed(&plain, &one);
        let story = &stories(&m)[1];
        assert_eq!(
            score_story(&got, story, &Policy::Threshold, LIMITS).unwrap(),
            score_story(&want, story, &Policy::Threshold, LIMITS).unwrap(),
            "{n}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_dependency_manifest_is_part_of_the_id() {
    let dir = tmp("model-sections-deps");
    let m = base_model();
    let bp = checkpoint(&dir, &m, m.story.as_ref().unwrap(), |_, _| {});
    let base = Checkpoint::open(&bp).unwrap();
    let one = ModelSections {
        story_params: Some(PARAMS),
        ..Default::default()
    };
    let w = |n: &str, d: &[Dependency]| write(&dir, n, &base, one.clone(), d);
    let (_, a) = w("a", &[dep("x", 'a'), dep("y", 'b')]).unwrap();
    let (_, b) = w("b", &[dep("y", 'b'), dep("x", 'a')]).unwrap();
    let (_, c) = w("c", &[dep("x", 'a'), dep("y", 'c')]).unwrap();
    let (_, e) = w("e", &[]).unwrap();
    assert_eq!(a, b, "order of the manifest does not matter");
    assert_ne!(a, c, "a changed dependency changes the id");
    assert_ne!(a, e);
    for (d, want) in [
        (vec![dep("x", 'a'), dep("x", 'b')], "repeated"),
        (vec![dep("", 'a')], "empty"),
        (vec![dep("x", 'A')], "hex"),
        (
            vec![Dependency {
                path: "x".into(),
                sha256: "ab".into(),
            }],
            "hex",
        ),
    ] {
        let e = w("bad", &d).unwrap_err().to_string();
        assert!(e.contains(want), "{want}: {e}");
    }
    let _ = fs::remove_dir_all(&dir);
}

/// Rewrite a manifest and its id (as a writer that made the change would).
fn edit(ck: &Path, f: impl FnOnce(&mut serde_json::Map<String, Value>)) {
    let mp = ck.join("manifest.json");
    let mut perm = fs::metadata(&mp).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    perm.set_readonly(false);
    fs::set_permissions(&mp, perm).unwrap();
    let mut m: Value = serde_json::from_slice(&fs::read(&mp).unwrap()).unwrap();
    let o = m.as_object_mut().unwrap();
    f(o);
    let mut body = o.clone();
    body.remove("checkpoint_id");
    body.remove("created");
    let id = qlm_format::sha256_hex(
        qlm_format::canonical(&Value::Object(body))
            .unwrap()
            .as_bytes(),
    );
    o.insert("checkpoint_id".into(), id.into());
    fs::write(&mp, serde_json::to_string_pretty(&m).unwrap()).unwrap();
}

fn copy(from: &Path, to: &Path) {
    fs::create_dir_all(to.join("arrays")).unwrap();
    for e in fs::read_dir(from.join("arrays")).unwrap().flatten() {
        fs::copy(e.path(), to.join("arrays").join(e.file_name())).unwrap();
    }
    for f in ["manifest.json", "vocab.txt"] {
        fs::copy(from.join(f), to.join(f)).unwrap();
    }
}

#[test]
fn malformed_model_sections_are_refused() {
    let dir = tmp("model-sections-bad");
    let m = base_model();
    let bp = checkpoint(&dir, &m, m.story.as_ref().unwrap(), |_, _| {});
    let base = Checkpoint::open(&bp).unwrap();
    let ms = parts(&m);
    let (good, _) = write(&dir, "good", &base, ms.clone(), &[]).unwrap();
    type Edit = Box<dyn Fn(&mut serde_json::Map<String, Value>)>;
    let drop_req = |f: &'static str| -> Edit {
        Box::new(move |m| {
            let r = m["config"]["requires"].as_array_mut().unwrap();
            r.retain(|x| x != f);
        })
    };
    let cases: Vec<(Edit, &str)> = vec![
        (drop_req("story-read/1"), "without story-read/1"),
        (drop_req("interaction/1"), "without interaction/1"),
        (
            Box::new(|m| {
                m["config"].as_object_mut().unwrap().remove("readout_refit");
            }),
            "lists readout-refit/1",
        ),
        (
            Box::new(|m| m["config"]["story_read"]["extra"] = 1.into()),
            "unknown field",
        ),
        (
            Box::new(|m| m["config"]["story_read"]["version"] = 2.into()),
            "version must be 1",
        ),
        (
            Box::new(|m| m["config"]["story_read"]["distance"] = false.into()),
            "without config.story_read.distance",
        ),
        (
            Box::new(|m| m["config"]["story_read"]["rows"] = 3.into()),
            "embedding has",
        ),
        (
            Box::new(|m| m["config"]["interaction"]["rank"] = 4.into()),
            "interaction_p",
        ),
        (
            Box::new(|m| m["config"]["interaction"]["at"] = 1000.into()),
            "do not fit",
        ),
        (
            Box::new(|m| m["config"]["readout_refit"]["vocab"] = 3.into()),
            "outcomes",
        ),
        (
            Box::new(|m| m["config"]["story_params"]["trigger"] = 2.into()),
            "decimal string",
        ),
        (
            Box::new(|m| m["config"]["story_params"]["trigger"] = "inf".into()),
            "finite",
        ),
    ];
    for (i, (f, want)) in cases.into_iter().enumerate() {
        let p = dir.join(format!("case-{i}"));
        copy(&good, &p);
        edit(&p, f);
        let ck = Checkpoint::open(&p).unwrap();
        let e = Model::from_checkpoint(&ck).expect_err(want).to_string();
        assert!(e.contains(want), "{want}: {e}");
    }
    // parts that do not fit the model are refused at write time
    let mut wrong = ms.clone();
    wrong.readout.as_mut().unwrap().w.pop();
    wrong.readout.as_mut().unwrap().v1 -= 1;
    let e = write(&dir, "w1", &base, wrong, &[])
        .unwrap_err()
        .to_string();
    assert!(e.contains("the model's is"), "{e}");
    let mut wrong = ms.clone();
    wrong.readout.as_mut().unwrap().w[0] = f64::NAN;
    let e = write(&dir, "w2", &base, wrong, &[])
        .unwrap_err()
        .to_string();
    assert!(e.contains("non-finite"), "{e}");
    let plain = Model::from_checkpoint(&base).unwrap();
    let small = Interaction::new(InteractionParts {
        din: plain.width() - 1,
        rank: 1,
        dout: 1,
        at: 0,
        mu: vec![0.0; plain.width() - 1],
        sd: vec![1.0; plain.width() - 1],
        p: vec![0.0; plain.width() - 1],
        r: vec![0.0; plain.width() - 1],
        o: vec![0.0],
    })
    .unwrap();
    let e = write(
        &dir,
        "w3",
        &base,
        ModelSections {
            interaction: Some(small),
            ..Default::default()
        },
        &[],
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("config.interaction"), "{e}");
    // story coefficients need story memory
    let mut nostory = m.clone();
    nostory.story = None;
    let np = checkpoint(&dir, &nostory, m.story.as_ref().unwrap(), |c, a| {
        c.as_object_mut().unwrap().remove("story");
        c["requires"] = json!([]);
        a.retain(|k, _| !k.starts_with("story"));
    });
    let nb = Checkpoint::open(&np).unwrap();
    let e = write(
        &dir,
        "w4",
        &nb,
        ModelSections {
            story_params: Some(PARAMS),
            ..Default::default()
        },
        &[],
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("no story memory"), "{e}");
    // an engine that knows only the base's features refuses the model sections
    let ck = Checkpoint::open(&good).unwrap();
    assert!(ck.check_requires(&["story/1"]).is_err());
    for (_, f) in MODEL_FEATURES {
        assert!(qlm_block::model::SUPPORTED.contains(f), "{f}");
    }
    let _ = fs::remove_dir_all(&dir);
}
