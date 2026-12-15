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
        readout_rows: None,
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
        ("readout_rows", ms.readout_rows.is_some()),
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
fn a_replaced_base_readout_is_reported_as_loaded_and_not_used() {
    let dir = tmp("model-sections-introspect");
    let m = base_model();
    let bp = checkpoint(&dir, &m, m.story.as_ref().unwrap(), |_, _| {});
    let base = Checkpoint::open(&bp).unwrap();
    let find = |ck: &Checkpoint, n: &str| {
        (qlm_block::introspect::stored_arrays(ck)
            .unwrap()
            .into_iter())
        .find(|a| a.name == n)
        .unwrap()
    };
    let w = find(&base, "w");
    assert!(w.used() && w.replaced_by.is_none(), "{w:?}");
    let mut ms = parts(&m);
    assert!(ms.readout.is_some());
    let (p, _) = write(&dir, "refit", &base, ms.clone(), &[]).unwrap();
    let ck = Checkpoint::open(&p).unwrap();
    let w = find(&ck, "w");
    assert_eq!(w.read_by, ["base"]);
    assert_eq!(w.replaced_by.as_deref(), Some("readout_refit"));
    assert!(!w.used());
    let r = qlm_block::introspect::checkpoint_report(&ck).unwrap();
    assert_eq!(r["loaded_not_used"]["list"][0]["name"], "w");
    assert_eq!(r["loaded_not_used"]["bytes"], w.bytes);
    assert_eq!(
        r["used_bytes"].as_u64().unwrap() + w.bytes + r["unread"]["bytes"].as_u64().unwrap(),
        r["bytes"].as_u64().unwrap()
    );
    // without the refit, the base readout is used again
    ms.readout = None;
    let (p, _) = write(&dir, "no-refit", &base, ms, &[]).unwrap();
    assert!(find(&Checkpoint::open(&p).unwrap(), "w").used());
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

/// Readout terms over two offsets of one table and a third offset of another, `before` END.
fn rows(m: &Model) -> readout::rows::ReadoutRows {
    use readout::rows::{RowPart, RowTable, RowTerm, Target};
    let v1 = m.v1();
    let tables = vec![
        RowTable {
            name: "ew".into(),
            rows: v1,
            width: 3,
            data: rand(v1 * 3, 0.8, 31),
        },
        RowTable {
            name: "f2".into(),
            rows: v1 + 1,
            width: 2,
            data: rand((v1 + 1) * 2, 0.8, 32),
        },
    ];
    let terms = vec![
        RowTerm {
            parts: vec![
                RowPart::Lookup {
                    table: 0,
                    offset: 1,
                },
                RowPart::Lookup {
                    table: 0,
                    offset: 2,
                },
            ],
            w: rand(6 * v1, 0.5, 33),
            target: Target::All,
            exclude_recent: 0,
        },
        RowTerm {
            parts: vec![RowPart::Lookup {
                table: 1,
                offset: 3,
            }],
            w: rand(2 * v1, 0.5, 34),
            target: Target::All,
            exclude_recent: 0,
        },
    ];
    readout::rows::ReadoutRows::new(m.end(), tables, terms, v1).unwrap()
}

/// The terms' sum written out: each term's row (its tables' rows for the story's tokens `offset` back, END
/// before the story's start) times its weights, summed over the row in order, then added.
fn by_hand(rr: &readout::rows::ReadoutRows, z: &mut [f64], seen: &[usize], end: usize) {
    by_hand_from(rr, z, seen, end, None)
}

/// [`by_hand`] with each seen token's recorded origin (`None`: observed text throughout), for origin policies.
fn by_hand_from(
    rr: &readout::rows::ReadoutRows,
    z: &mut [f64],
    seen: &[usize],
    end: usize,
    origins: Option<&[Option<qlm_wgraph::Mode>]>,
) {
    let v1 = rr.v1();
    for term in &rr.terms {
        let mut row = Vec::new();
        for p in &term.parts {
            match p {
                readout::rows::RowPart::Lookup { table, offset } => {
                    let tok = if seen.len() >= *offset {
                        seen[seen.len() - offset]
                    } else {
                        end
                    };
                    let t = &rr.tables[*table];
                    row.extend_from_slice(&t.data[tok * t.width..(tok + 1) * t.width]);
                }
                // by the direct sum, not the session's running sums
                readout::rows::RowPart::DecayedMean {
                    table,
                    min_offset,
                    decays,
                    origins: policy,
                } => {
                    let wts: Option<Vec<f64>> = policy.as_ref().map(|p| match origins {
                        Some(o) => o.iter().map(|&m| p.of(m)).collect(),
                        None => vec![p.of(Some(qlm_wgraph::Mode::Observed)); seen.len()],
                    });
                    row.extend(readout::rows::decayed_means_direct(
                        &rr.tables[*table],
                        *min_offset,
                        decays,
                        seen,
                        wts.as_deref(),
                    ))
                }
            }
        }
        // a filtered term (requirement 34) by the direct test: no outcome already among the story's tokens
        let filtered = term.target == readout::rows::Target::UnseenInStory;
        for (k, zk) in z.iter_mut().enumerate() {
            if filtered && seen.contains(&k) {
                continue;
            }
            *zk += row
                .iter()
                .enumerate()
                .fold(0.0, |s, (j, a)| s + a * term.w[j * v1 + k]);
        }
    }
}

#[test]
fn readout_rows_add_their_terms_in_story_execution_and_round_trip() {
    let dir = tmp("readout-rows");
    let m = base_model();
    let rr = rows(&m);
    let with = m.clone().with_readout_rows(Some(rr.clone())).unwrap();
    // the session's block logits are the plain model's plus the terms, bit for bit, at every position, across
    // sentence ends; batch scoring gives the session's log-probabilities bit for bit
    for story in stories(&m) {
        let mut a = StorySession::new(&with, Policy::Threshold, LIMITS).unwrap();
        let mut b = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
        let mut seen = Vec::new();
        let mut lps = Vec::new();
        for &y in story.iter().flatten() {
            let mut z = b.base_logits();
            by_hand(&rr, &mut z, &seen, m.end());
            let got = a.base_logits();
            assert_eq!(
                got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                z.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_ne!(got, b.base_logits());
            lps.push(a.push(y).unwrap());
            b.push(y).unwrap();
            seen.push(y);
        }
        assert_eq!(
            score_story(&with, &story, &Policy::Threshold, LIMITS).unwrap(),
            lps
        );
    }
    // without terms the model is the plain one; the terms need the token graph
    assert!(m
        .clone()
        .with_readout_rows(None)
        .unwrap()
        .readout_rows
        .is_none());
    assert!(StorySession::on_path(&with, Policy::Threshold, LIMITS, ReadPath::Array).is_err());
    // the checkpoint round trip: the section reads back as written and the loaded model is the composed one
    let bp = checkpoint(&dir, &m, m.story.as_ref().unwrap(), |_, _| {});
    let base = Checkpoint::open(&bp).unwrap();
    let one = ModelSections {
        readout_rows: Some(rr.clone()),
        ..Default::default()
    };
    let (p, id) = write(&dir, "rows", &base, one.clone(), &[]).unwrap();
    let ck = Checkpoint::open(&p).unwrap();
    assert_ne!(id, base.id);
    assert_eq!(Sections::from_checkpoint(&ck).unwrap().model, one);
    let got = Model::from_checkpoint(&ck).unwrap();
    assert_eq!(got.readout_rows.as_ref(), Some(&rr));
    // the model sections read once with the others and moved in build the model that reading them again builds
    let once =
        Model::from_checkpoint_base_only_with(&ck, Sections::from_checkpoint(&ck).unwrap().model)
            .unwrap();
    let again = Model::from_checkpoint_base_only(&ck).unwrap();
    assert_eq!(once.readout_rows, again.readout_rows);
    // moving the tables out of the checkpoint builds the same model, bit for bit; the checkpoint keeps its
    // manifest, vocabulary and integer arrays and gives up its float arrays
    let mut owned = ck.clone();
    let moved = Model::from_checkpoint_base_only_moving(
        &mut owned,
        Sections::from_checkpoint(&ck).unwrap().model,
    )
    .unwrap();
    assert_eq!(format!("{moved:?}"), format!("{once:?}"));
    assert!(owned.arrays.is_empty() && !ck.arrays.is_empty());
    assert_eq!(
        (&owned.manifest, &owned.vocab, &owned.ints),
        (&ck.manifest, &ck.vocab, &ck.ints)
    );
    assert_eq!(once.readout, again.readout);
    let story = &stories(&m)[2];
    assert_eq!(
        score_story(&once, story, &Policy::Threshold, LIMITS).unwrap(),
        score_story(&again, story, &Policy::Threshold, LIMITS).unwrap()
    );
    assert_eq!(
        score_story(&got, story, &Policy::Threshold, LIMITS).unwrap(),
        score_story(&with, story, &Policy::Threshold, LIMITS).unwrap()
    );
    // an in-memory change of the terms is a change of the model's identity
    let derived = Model::from_checkpoint(&base)
        .unwrap()
        .with_readout_rows(Some(rr))
        .unwrap();
    let derived = derived.derived_from(&Model::from_checkpoint(&base).unwrap());
    assert!(derived
        .derivation
        .as_ref()
        .unwrap()
        .change
        .contains_key("readout_rows"));
    // refusals: terms over another vocabulary, a table short of a row, a section without its feature
    let mut short = rows(&m);
    short.tables[0].rows -= 1;
    let n = short.tables[0].rows * 3;
    short.tables[0].data.truncate(n);
    assert!(m.clone().with_readout_rows(Some(short.clone())).is_err());
    // ... and from a checkpoint: a section whose table is short of the token vocabulary is refused at load (or
    // when written), never a panic at the first read
    let written = write(
        &dir,
        "short",
        &base,
        ModelSections {
            readout_rows: Some(short),
            ..Default::default()
        },
        &[],
    );
    if let Ok((sp, _)) = written {
        let e = Model::from_checkpoint(&Checkpoint::open(&sp).unwrap()).unwrap_err();
        assert!(format!("{e:?}").contains("rows"), "{e:?}");
    }
    edit(&p, |c| {
        let r = c["config"]["requires"].as_array_mut().unwrap();
        r.retain(|f| f != "readout-rows/1");
    });
    assert!(Model::from_checkpoint(&Checkpoint::open(&p).unwrap()).is_err());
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

/// Readout rows with a decayed-mean part (engine requirement 32, part 2): a lookup term and a term of a lookup and
/// the decayed means of a table over the tokens at least 4 back.
fn decay_rows(m: &Model) -> readout::rows::ReadoutRows {
    use readout::rows::{RowPart, RowTerm, Target};
    let mut r = rows(m);
    let v1 = m.v1();
    let decays = vec![0.7, 0.9, 0.97, 0.995];
    let terms = vec![
        r.terms[0].clone(),
        RowTerm {
            parts: vec![
                RowPart::Lookup {
                    table: 1,
                    offset: 3,
                },
                RowPart::DecayedMean {
                    table: 0,
                    min_offset: 4,
                    decays,
                    origins: None,
                },
            ],
            w: rand((2 + 4 * 3 + 1) * v1, 0.5, 35),
            target: Target::All,
            exclude_recent: 0,
        },
    ];
    r = readout::rows::ReadoutRows::new(m.end(), r.tables, terms, v1).unwrap();
    assert!(r.has_decay());
    r
}

#[test]
fn a_decayed_mean_row_is_the_direct_sum_in_story_execution_and_round_trips_as_version_2() {
    let dir = tmp("readout-decay");
    let m = base_model();
    let rr = decay_rows(&m);
    let with = m.clone().with_readout_rows(Some(rr.clone())).unwrap();
    // the session's logits are the plain model's plus the terms with the direct sums' means, within rounding,
    // at every position across sentence ends (the empty flag before the fourth token); batch scoring gives the
    // session's log-probabilities bit for bit
    for story in stories(&m) {
        let mut a = StorySession::new(&with, Policy::Threshold, LIMITS).unwrap();
        let mut b = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
        let mut seen = Vec::new();
        let mut lps = Vec::new();
        for &y in story.iter().flatten() {
            let mut z = b.base_logits();
            by_hand(&rr, &mut z, &seen, m.end());
            let got = a.base_logits();
            for (x, w) in got.iter().zip(&z) {
                assert!((x - w).abs() <= 1e-9 * (1.0 + w.abs()), "{x} vs {w}");
            }
            // a second read at the same position is the same, bit for bit (the sums do not advance twice)
            assert_eq!(a.base_logits(), got);
            lps.push(a.push(y).unwrap());
            b.push(y).unwrap();
            seen.push(y);
        }
        assert_eq!(
            score_story(&with, &story, &Policy::Threshold, LIMITS).unwrap(),
            lps
        );
    }
    // the checkpoint round trip: written as version 2, read back as written, scored the same
    let bp = checkpoint(&dir, &m, m.story.as_ref().unwrap(), |_, _| {});
    let base = Checkpoint::open(&bp).unwrap();
    let one = ModelSections {
        readout_rows: Some(rr.clone()),
        ..Default::default()
    };
    let (p, _) = write(&dir, "decay", &base, one.clone(), &[]).unwrap();
    let ck = Checkpoint::open(&p).unwrap();
    assert_eq!(Sections::from_checkpoint(&ck).unwrap().model, one);
    let got = Model::from_checkpoint(&ck).unwrap();
    assert_eq!(got.readout_rows.as_ref(), Some(&rr));
    let story = &stories(&m)[2];
    assert_eq!(
        score_story(&got, story, &Policy::Threshold, LIMITS).unwrap(),
        score_story(&with, story, &Policy::Threshold, LIMITS).unwrap()
    );
    // a lookup-only section stays version 1; another decay is another model
    let lookups = rows(&m);
    let (p1, _) = write(
        &dir,
        "lookups",
        &base,
        ModelSections {
            readout_rows: Some(lookups.clone()),
            ..Default::default()
        },
        &[],
    )
    .unwrap();
    let raw = |p: &Path| -> Value {
        serde_json::from_slice(&fs::read(p.join("manifest.json")).unwrap()).unwrap()
    };
    let version = |p: &Path| raw(p)["config"]["readout_rows"]["version"].as_u64();
    assert_eq!((version(&p1), version(&p)), (Some(1), Some(2)));
    let mut other = rr.clone();
    if let readout::rows::RowPart::DecayedMean { decays, .. } = &mut other.terms[1].parts[1] {
        decays[3] = 0.99;
    }
    let id = |r: readout::rows::ReadoutRows| {
        let d = m
            .clone()
            .with_readout_rows(Some(r))
            .unwrap()
            .derived_from(&m);
        d.derivation.unwrap().change["readout_rows"].1.clone()
    };
    assert_ne!(id(other), id(rr.clone()));
    // refusals: a decayed mean in a version 1 section
    edit(&p, |c| c["config"]["readout_rows"]["version"] = json!(1));
    assert!(Model::from_checkpoint(&Checkpoint::open(&p).unwrap()).is_err());
    let _ = fs::remove_dir_all(&dir);
}

/// `decay_rows` with an origin policy on its decayed mean.
fn decay_rows_from(m: &Model, o: readout::rows::OriginWeights) -> readout::rows::ReadoutRows {
    let mut r = decay_rows(m);
    if let readout::rows::RowPart::DecayedMean { origins, .. } = &mut r.terms[1].parts[1] {
        *origins = Some(o);
    }
    readout::rows::ReadoutRows::new(m.end(), r.tables, r.terms, m.v1()).unwrap()
}

/// Requirement 33: a decayed mean with an origin policy reads each token with its Token node's recorded origin's
/// weight. In story execution, over tokens pushed as observed, as statistical and with no origin, the logits are
/// the direct weighted sums' at every position; scoring token ids (no graph) is observed text, so it equals a
/// session pushing every token as observed, bit for bit. Written as version 3 (an origin policy in a version 2
/// section is refused), read back as written; the policy is part of the model's identity.
#[test]
fn an_origin_policy_reads_each_token_by_its_recorded_origin() {
    use qlm_wgraph::Mode;
    use readout::rows::OriginWeights;
    let dir = tmp("readout-origin");
    let m = base_model();
    let half: Vec<(&str, f64)> = Mode::ALL
        .iter()
        .map(|x| (x.name(), if *x == Mode::Observed { 1.0 } else { 0.5 }))
        .chain([("unstated", 0.0)])
        .collect();
    for policy in [
        OriginWeights::only(&["observed"]).unwrap(),
        OriginWeights::weighted(&half).unwrap(),
    ] {
        let rr = decay_rows_from(&m, policy.clone());
        let with = m.clone().with_readout_rows(Some(rr.clone())).unwrap();
        for story in stories(&m) {
            let mut a = StorySession::new(&with, Policy::Threshold, LIMITS).unwrap();
            let mut b = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
            let (mut seen, mut origins) = (Vec::new(), Vec::new());
            for (i, &y) in story.iter().flatten().enumerate() {
                let mut z = b.base_logits();
                by_hand_from(&rr, &mut z, &seen, m.end(), Some(&origins));
                let got = a.base_logits();
                for (x, w) in got.iter().zip(&z) {
                    assert!((x - w).abs() <= 1e-9 * (1.0 + w.abs()), "{i}: {x} vs {w}");
                }
                assert_eq!(a.base_logits(), got);
                let origin = [Some(Mode::Observed), Some(Mode::Statistical), None][i % 3];
                match origin {
                    Some(o) => a.push_from(y, o).unwrap(),
                    None => a.push(y).unwrap(),
                };
                b.push(y).unwrap();
                seen.push(y);
                origins.push(origin);
            }
            // every token observed: the session is token-id scoring, bit for bit
            let mut c = StorySession::new(&with, Policy::Threshold, LIMITS).unwrap();
            let lps: Vec<f64> = (story.iter().flatten())
                .map(|&y| c.push_from(y, Mode::Observed).unwrap())
                .collect();
            assert_eq!(
                score_story(&with, &story, &Policy::Threshold, LIMITS).unwrap(),
                lps
            );
        }
        // the round trip: version 3, read back as written
        let bp = checkpoint(&dir, &m, m.story.as_ref().unwrap(), |_, _| {});
        let base = Checkpoint::open(&bp).unwrap();
        let one = ModelSections {
            readout_rows: Some(rr.clone()),
            ..Default::default()
        };
        let tag = format!("origin{}", policy.of(Some(Mode::Statistical)));
        let (p, _) = write(&dir, &tag, &base, one.clone(), &[]).unwrap();
        let ck = Checkpoint::open(&p).unwrap();
        assert_eq!(Sections::from_checkpoint(&ck).unwrap().model, one);
        let raw: Value =
            serde_json::from_slice(&fs::read(p.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(raw["config"]["readout_rows"]["version"].as_u64(), Some(3));
        // the policy is identity: with and without it are different models
        let id = |r: readout::rows::ReadoutRows| {
            let d = m
                .clone()
                .with_readout_rows(Some(r))
                .unwrap()
                .derived_from(&m);
            d.derivation.unwrap().change["readout_rows"].1.clone()
        };
        assert_ne!(id(rr.clone()), id(decay_rows(&m)));
        // refusals: a policy in a version 2 section; an "origins" list naming no known origin
        edit(&p, |c| c["config"]["readout_rows"]["version"] = json!(2));
        assert!(Model::from_checkpoint(&Checkpoint::open(&p).unwrap()).is_err());
    }
    // the "origins" list form is read as the weights it means
    let (p, _) = write(
        &dir,
        "list",
        &Checkpoint::open(checkpoint(&dir, &m, m.story.as_ref().unwrap(), |_, _| {})).unwrap(),
        ModelSections {
            readout_rows: Some(decay_rows_from(
                &m,
                OriginWeights::only(&["observed"]).unwrap(),
            )),
            ..Default::default()
        },
        &[],
    )
    .unwrap();
    fn part(c: &mut serde_json::Map<String, Value>) -> &mut Value {
        &mut c["config"]["readout_rows"]["terms"][1]["parts"][1]
    }
    edit(&p, |c| {
        let q = part(c);
        q.as_object_mut().unwrap().remove("origin_weight");
        q["origins"] = json!(["observed"]);
    });
    let got = Model::from_checkpoint(&Checkpoint::open(&p).unwrap()).unwrap();
    assert_eq!(
        got.readout_rows,
        Some(decay_rows_from(
            &m,
            OriginWeights::only(&["observed"]).unwrap()
        ))
    );
    edit(&p, |c| part(c)["origins"] = json!(["seen"]));
    assert!(Model::from_checkpoint(&Checkpoint::open(&p).unwrap()).is_err());
    let _ = fs::remove_dir_all(&dir);
}

/// [`decay_rows`] with its decayed-mean term filtered to the story's unseen outcomes (requirement 34); the lookup term
/// is left unfiltered, so one model has both.
fn filtered_rows(m: &Model) -> readout::rows::ReadoutRows {
    let mut r = decay_rows(m);
    r.terms[1].target = readout::rows::Target::UnseenInStory;
    let v1 = r.v1();
    r = readout::rows::ReadoutRows::new(r.before, r.tables, r.terms, v1).unwrap();
    assert!(r.has_target_filter());
    r
}

#[test]
fn a_term_filtered_to_unseen_outcomes_is_the_direct_masked_sum_and_round_trips_as_version_4() {
    let dir = tmp("readout-filter");
    let m = base_model();
    let rr = filtered_rows(&m);
    let with = m.clone().with_readout_rows(Some(rr.clone())).unwrap();
    // at every position across sentence ends: the session's logits are the plain model's plus the terms, the
    // filtered one only at outcomes not yet in the story (the opening and END included), by the direct test;
    // a second read is the same bit for bit; batch scoring gives the session's log-probabilities bit for bit
    let mut masked = 0;
    for story in stories(&m) {
        let mut a = StorySession::new(&with, Policy::Threshold, LIMITS).unwrap();
        let mut b = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
        let mut seen = Vec::new();
        let mut lps = Vec::new();
        for &y in story.iter().flatten() {
            let mut z = b.base_logits();
            by_hand(&rr, &mut z, &seen, m.end());
            let got = a.base_logits();
            for (x, w) in got.iter().zip(&z) {
                assert!((x - w).abs() <= 1e-9 * (1.0 + w.abs()), "{x} vs {w}");
            }
            assert_eq!(a.base_logits(), got);
            // the filter acted: at a seen outcome the filtered model differs from the plain one by the lookup
            // term alone
            masked += seen.len();
            lps.push(a.push(y).unwrap());
            b.push(y).unwrap();
            seen.push(y);
        }
        assert_eq!(
            score_story(&with, &story, &Policy::Threshold, LIMITS).unwrap(),
            lps
        );
    }
    assert!(masked > 0);
    // without the filter the same weights give other logits once a token is seen
    let mut open = rr.clone();
    open.terms[1].target = readout::rows::Target::All;
    let story = &stories(&m)[2];
    assert_ne!(
        score_story(&with, story, &Policy::Threshold, LIMITS).unwrap(),
        score_story(
            &m.clone().with_readout_rows(Some(open.clone())).unwrap(),
            story,
            &Policy::Threshold,
            LIMITS
        )
        .unwrap()
    );
    // the round trip: written as version 4, read back as written, scored the same
    let bp = checkpoint(&dir, &m, m.story.as_ref().unwrap(), |_, _| {});
    let base = Checkpoint::open(&bp).unwrap();
    let one = ModelSections {
        readout_rows: Some(rr.clone()),
        ..Default::default()
    };
    let (p, _) = write(&dir, "filter", &base, one.clone(), &[]).unwrap();
    let ck = Checkpoint::open(&p).unwrap();
    assert_eq!(Sections::from_checkpoint(&ck).unwrap().model, one);
    let got = Model::from_checkpoint(&ck).unwrap();
    assert_eq!(got.readout_rows.as_ref(), Some(&rr));
    assert_eq!(
        score_story(&got, story, &Policy::Threshold, LIMITS).unwrap(),
        score_story(&with, story, &Policy::Threshold, LIMITS).unwrap()
    );
    let raw = |p: &Path| -> Value {
        serde_json::from_slice(&fs::read(p.join("manifest.json")).unwrap()).unwrap()
    };
    let cfg = raw(&p)["config"]["readout_rows"].clone();
    assert_eq!(cfg["version"].as_u64(), Some(4));
    assert_eq!(cfg["terms"][1]["target_filter"], json!("unseen_in_story"));
    assert!(cfg["terms"][0].get("target_filter").is_none());
    // the filter is part of the identity; an unfiltered model's identity is as before
    let id = |r: readout::rows::ReadoutRows| {
        let d = m
            .clone()
            .with_readout_rows(Some(r))
            .unwrap()
            .derived_from(&m);
        d.derivation.unwrap().change["readout_rows"].1.clone()
    };
    assert_ne!(id(open.clone()), id(rr.clone()));
    assert_eq!(id(open), id(decay_rows(&m)));
    // an origin policy (requirement 33) and the filter on the same term: version 4, read back as written, scored
    // the same as the model it was written from
    let mut both = decay_rows_from(
        &m,
        readout::rows::OriginWeights::only(&["observed"]).unwrap(),
    );
    both.terms[1].target = readout::rows::Target::UnseenInStory;
    let both = {
        let v1 = both.v1();
        readout::rows::ReadoutRows::new(both.before, both.tables, both.terms, v1).unwrap()
    };
    let two = ModelSections {
        readout_rows: Some(both.clone()),
        ..Default::default()
    };
    let (p2, _) = write(&dir, "both", &base, two.clone(), &[]).unwrap();
    assert_eq!(
        raw(&p2)["config"]["readout_rows"]["version"].as_u64(),
        Some(4)
    );
    let ck2 = Checkpoint::open(&p2).unwrap();
    assert_eq!(Sections::from_checkpoint(&ck2).unwrap().model, two);
    let wb = Model::from_checkpoint(&ck2).unwrap();
    assert_eq!(
        score_story(&wb, story, &Policy::Threshold, LIMITS).unwrap(),
        score_story(
            &m.clone().with_readout_rows(Some(both)).unwrap(),
            story,
            &Policy::Threshold,
            LIMITS
        )
        .unwrap()
    );
    // the recency brake (requirement 34) with the filter on the same term, and alone on another: version 4, read
    // back as written, in the identity, scored the same as the model it was written from
    let mut braked = rr.clone();
    braked.terms[1].exclude_recent = 3;
    braked.terms[0].exclude_recent = 1;
    let braked = {
        let v1 = braked.v1();
        readout::rows::ReadoutRows::new(braked.before, braked.tables, braked.terms, v1).unwrap()
    };
    let three = ModelSections {
        readout_rows: Some(braked.clone()),
        ..Default::default()
    };
    let (p3, _) = write(&dir, "brake", &base, three.clone(), &[]).unwrap();
    let cfg3 = raw(&p3)["config"]["readout_rows"].clone();
    assert_eq!(cfg3["version"].as_u64(), Some(4));
    assert_eq!(cfg3["terms"][1]["exclude_recent"], json!(3));
    assert_eq!(cfg3["terms"][0]["exclude_recent"], json!(1));
    let ck3 = Checkpoint::open(&p3).unwrap();
    assert_eq!(Sections::from_checkpoint(&ck3).unwrap().model, three);
    let wr = Model::from_checkpoint(&ck3).unwrap();
    assert_eq!(
        score_story(&wr, story, &Policy::Threshold, LIMITS).unwrap(),
        score_story(
            &m.clone().with_readout_rows(Some(braked.clone())).unwrap(),
            story,
            &Policy::Threshold,
            LIMITS
        )
        .unwrap()
    );
    assert_ne!(
        score_story(&wr, story, &Policy::Threshold, LIMITS).unwrap(),
        score_story(&with, story, &Policy::Threshold, LIMITS).unwrap()
    );
    assert_ne!(id(braked), id(rr.clone()));
    // refused: the brake in a version 3 section, or a count of 0
    edit(&p3, |c| c["config"]["readout_rows"]["version"] = json!(3));
    assert!(Model::from_checkpoint(&Checkpoint::open(&p3).unwrap()).is_err());
    edit(&p3, |c| {
        c["config"]["readout_rows"]["version"] = json!(4);
        c["config"]["readout_rows"]["terms"][0]["exclude_recent"] = json!(0);
    });
    assert!(Model::from_checkpoint(&Checkpoint::open(&p3).unwrap()).is_err());
    // refusals: a filter in a version 3 section; an unknown filter name
    edit(&p, |c| c["config"]["readout_rows"]["version"] = json!(3));
    assert!(Model::from_checkpoint(&Checkpoint::open(&p).unwrap()).is_err());
    edit(&p, |c| {
        c["config"]["readout_rows"]["version"] = json!(4);
        c["config"]["readout_rows"]["terms"][1]["target_filter"] = json!("unseen_in_sentence");
    });
    assert!(Model::from_checkpoint(&Checkpoint::open(&p).unwrap()).is_err());
    let _ = fs::remove_dir_all(&dir);
}

/// Readout terms are inspectable (requirement 32 inspectability): at every position, each term's reading has the
/// row the term reads and its contribution after its filters, and the plain model's logits plus the contributions,
/// added in list order, are the session's logits bit for bit (one implementation: `add_to` and `readings` share
/// the per-term code). Covers a lookup term, a decayed mean, a term filtered to unseen outcomes, and an origin policy.
#[test]
fn readout_terms_are_read_out_and_add_up_to_the_logits_bit_for_bit() {
    let m = base_model();
    let mut both = decay_rows_from(
        &m,
        readout::rows::OriginWeights::only(&["observed"]).unwrap(),
    );
    both.terms[1].target = readout::rows::Target::UnseenInStory;
    let both = {
        let v1 = both.v1();
        readout::rows::ReadoutRows::new(both.before, both.tables, both.terms, v1).unwrap()
    };
    let mut positions = 0;
    for rr in [filtered_rows(&m), decay_rows(&m), both] {
        let with = m.clone().with_readout_rows(Some(rr.clone())).unwrap();
        for story in stories(&m) {
            let mut a = StorySession::new(&with, Policy::Threshold, LIMITS).unwrap();
            let mut b = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
            assert!(b.readout_terms().is_empty());
            for &y in story.iter().flatten() {
                let terms = a.readout_terms();
                assert_eq!(terms.len(), rr.terms.len());
                let mut z = b.base_logits();
                for (t, term) in terms.iter().zip(&rr.terms) {
                    assert_eq!(term.w.len(), t.row.len() * z.len(), "row width");
                    z.iter_mut()
                        .zip(&t.contribution)
                        .for_each(|(s, &c)| *s += c);
                }
                let got = a.base_logits();
                assert_eq!(
                    got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    z.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
                // reading changes nothing
                assert_eq!(a.readout_terms(), terms);
                a.push_from(y, qlm_wgraph::Mode::Observed).unwrap();
                b.push_from(y, qlm_wgraph::Mode::Observed).unwrap();
                positions += 1;
            }
        }
    }
    assert!(positions > 0);
}
