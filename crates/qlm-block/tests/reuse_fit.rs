//! The count-and-recency read from fit to checkpoint: what is saved is what was fitted, and the live session, the
//! saved row and the arithmetic on the frozen parent agree.
use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest as Edit};
use qlm_block::compose::form_edit::FormEditError;
use qlm_block::compose::{Composition, StepAllowance};
use qlm_block::fit::base::{self, Split};
use qlm_block::fit::native::{AtLimit, Limits};
use qlm_block::fit::reuse::{fit, Kind, Parent, Refusal, Request, Scaled};
use qlm_block::occurrence::gate::Input;
use qlm_block::occurrence::reuse::Path as Use;
use qlm_block::sections::EntryPoint;
use qlm_block::{lexical, Model, Policy, Sections};
use qlm_format::{sha256_hex, Checkpoint};
use qlm_wgraph::Mode;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const CREATED: &str = "2026-12-21T00:00:00Z";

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

/// A small fitted parent and the split the read is fitted on. "zorbin" is not in the parent's vocabulary.
fn parent(dir: &Path) -> (PathBuf, String, Split) {
    let a = "the cat sat on the mat .\nthe cat ran to the dog .\na dog saw the cat .";
    let b = "a dog ran to the mat .\nthe dog sat on the cat .\nthe cat saw a dog .";
    let zorbin = "the zorbin sat on the mat .\na cat saw the zorbin .";
    let manifest = json!({
        "statistics": split(dir, "stats.txt", 0, &[a, b, a, b]),
        "readout": split(dir, "read.txt", 10, &[b, zorbin, a]),
        "heldout": split(dir, "held.txt", 20, &[a, b, zorbin, a]),
        "stories": split(dir, "stories.txt", 30, &[b, zorbin, a]),
    })
    .to_string();
    let file = dir.join("population.json");
    std::fs::write(&file, &manifest).unwrap();
    let source = |role: &str| json!({"manifest": file, "sha256": sha256_hex(manifest.as_bytes()), "role": role});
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
    let never = || false;
    let prepared = base::Prepared::new(request.to_string().as_bytes(), &never).unwrap();
    let out = dir.join("parent");
    let id = base::fit(prepared, &never, &|_, _| ())
        .unwrap()
        .save(&out, EntryPoint::FitCommand, "cd".repeat(32), CREATED)
        .unwrap();
    (out, id, serde_json::from_value(source("stories")).unwrap())
}

fn scaled<T: Copy>(types: &[T]) -> Vec<Scaled<T>> {
    let two = |&evidence: &T| Scaled {
        evidence,
        scale: 2.0,
    };
    types.iter().map(two).collect()
}

fn request(parent: PathBuf, parent_id: String, stories: Split) -> Request {
    Request {
        parent,
        parent_id,
        stories,
        take: 3,
        max_tokens: 64,
        rarity_floor: 1e-3,
        gate: scaled(&[Input::Constant, Input::NativeOdds, Input::Position]),
        paths: scaled(&[Use::SameSentence, Use::LogDistance, Use::BaseLogp]),
        ridge: 1e-3,
        limits: Limits {
            positions: 1000,
            values: 100_000,
            iterations: 200,
            trials: 40,
            memory: 10,
            gtol: 1e-7,
            ftol: 1e-12,
            at_limit: AtLimit::Fail,
        },
    }
}

fn bits(row: &[f64]) -> Vec<u64> {
    row.iter().map(|x| x.to_bits()).collect()
}

/// One occurrence loses its identity and gets it back: the read alone notices, replay re-applies both, and nothing
/// falls back to the Token's word.
fn identity_edits(c: &Composition, model: &Model, allowance: StepAllowance, vocab: &[String]) {
    let id = |w: &str| vocab.iter().position(|v| v == w).unwrap() as u32;
    let mut s = c
        .session(model, Policy::Threshold, 64)
        .unwrap()
        .with_allowance(allowance);
    for w in "the cat sat on the <unk> .".split(' ') {
        s.push_unscored_from(id(w), Mode::Observed).unwrap();
    }
    let order = s.document().graph().token_sequence().unwrap();
    let cat = order[1];
    let link = |token, attached| Edit::FormLink { token, attached };
    let original = s.next_log_probs().unwrap();
    s.apply_graph_edit(Edit::ControlEdge {
        from: order[3],
        to: order[2],
    })
    .unwrap();
    assert_eq!(bits(&original), bits(&s.next_log_probs().unwrap()));

    s.apply_graph_edit(link(cat, false)).unwrap();
    assert!(matches!(
        lexical::form_of(&s.document().graph(), cat),
        Err(lexical::Unresolved::NoForm(_))
    ));
    let without = s.next_log_probs().unwrap();
    assert_ne!(bits(&original), bits(&without));
    // the replayed push puts the edge back, so an intervention that was not re-applied would differ here
    assert!(s.replay_difference().unwrap().is_none());
    assert!(matches!(
        s.apply_graph_edit(link(cat, false)),
        Err(GraphEditError::Form(FormEditError::Unresolved(_)))
    ));
    // the word known only as the unknown row had no identity to take or to give
    assert!(s.apply_graph_edit(link(order[5], false)).is_err());
    assert_eq!(bits(&without), bits(&s.next_log_probs().unwrap()));

    s.apply_graph_edit(link(cat, true)).unwrap();
    assert_eq!(bits(&original), bits(&s.next_log_probs().unwrap()));
    assert!(s.replay_difference().unwrap().is_none());
    assert!(matches!(
        s.apply_graph_edit(link(cat, true)),
        Err(GraphEditError::Form(FormEditError::NotDetached(_)))
    ));
}

/// The saved checkpoint with its occurrence read taken out predicts as the parent, bit for bit, at every position.
fn without_the_section(ck: &Checkpoint, parent: &Checkpoint, docs: &[Vec<Vec<u32>>]) {
    let mut sections = Sections::from_checkpoint(ck).unwrap();
    sections.occurrences = None;
    sections
        .composition
        .retain(|s| *s != qlm_block::sections::CompositionStage::Occurrences);
    let cut = Composition::from_sections(sections, &ck.vocab).unwrap();
    let model = Model::from_checkpoint_base_only(ck).unwrap();
    let before = Sections::from_checkpoint(parent).unwrap();
    let before = Composition::from_sections(before, &parent.vocab).unwrap();
    let plain = Model::from_checkpoint_base_only(parent).unwrap();
    let end = model.end() as u32;
    for doc in docs {
        let mut a = cut.session(&model, Policy::Threshold, 64).unwrap();
        let mut b = before.session(&plain, Policy::Threshold, 64).unwrap();
        for t in doc.iter().flat_map(|x| x.iter().copied().chain([end])) {
            let (x, y) = (a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
            assert_eq!(bits(&x), bits(&y));
            a.push_unscored_from(t, Mode::Observed).unwrap();
            b.push_unscored_from(t, Mode::Observed).unwrap();
        }
    }
}

/// The same request through `qlm fit`'s one entry ([`base::Task`]) is the reuse fit, and saves the same checkpoint.
fn one_fit_path(r: &Request, dir: &Path, id: &str) {
    let bytes = serde_json::to_vec(r).unwrap();
    let task = base::Task::new(&bytes, &|| false).unwrap();
    assert!(matches!(task, base::Task::Reuse(_)));
    let product = task.fit(&|| false, &|_, _| ()).unwrap();
    let out = dir.join("read-through-task");
    let again = product
        .save(&out, EntryPoint::RecountCommand, "ab".repeat(32), CREATED)
        .unwrap();
    assert_eq!(again, id);
}

#[test]
fn the_saved_read_is_the_fitted_one_and_the_session_applies_it() {
    let dir = std::env::temp_dir().join(format!("qlm-reuse-fit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (parent, id, stories) = parent(&dir);
    let r = request(parent.clone(), id.clone(), stories.clone());
    let fitted = fit(r.clone(), &|| false, &|_, _| ()).unwrap();
    for step in [&fitted.gate, &fitted.words] {
        assert!(step.criterion.converged());
    }
    let out = dir.join("read");
    let new = fitted
        .save(&out, EntryPoint::RecountCommand, "ab".repeat(32), CREATED)
        .unwrap();
    let ck = Checkpoint::open(&out).unwrap();
    assert_eq!(ck.id, new);
    let sections = Sections::from_checkpoint(&ck).unwrap();
    assert_eq!(sections.occurrences, Some(fitted.read().clone().into()));

    // the parent's own arrays are unchanged, bit for bit
    let old = Checkpoint::open(&parent).unwrap();
    for (name, a) in &old.arrays {
        assert_eq!(ck.arrays[name].data.to_vec(), a.data.to_vec(), "{name}");
    }
    assert_eq!(old.ints.len(), ck.ints.len());

    // each position: the live session with the read against the arithmetic over the parent
    let opened = Parent::open(&r).unwrap();
    let docs = opened.stories(&stories, 0, 3, &|| false).unwrap();
    let rows = opened.observe(&docs, r.limits.values).unwrap();
    let weights = fitted.weights();
    let plain = Model::from_checkpoint_base_only(&old).unwrap();
    let parts = Sections::from_checkpoint(&old).unwrap();
    let before = Composition::from_sections(parts, &old.vocab).unwrap();
    let unknown = ck.vocab.iter().position(|w| w == "<unk>").unwrap();
    let model = Model::from_checkpoint_base_only(&ck).unwrap();
    let allowance = sections.occurrences.as_ref().unwrap().allowance();
    let composition = Composition::from_sections(sections, &ck.vocab).unwrap();
    let end = model.end() as u32;
    let mut at = rows.iter();
    let mut kinds = std::collections::BTreeSet::new();
    for doc in &docs {
        let mut s = composition
            .session(&model, Policy::Threshold, 64)
            .unwrap()
            .with_allowance(allowance);
        let mut base = before.session(&plain, Policy::Threshold, 64).unwrap();
        for t in doc.iter().flat_map(|x| x.iter().copied().chain([end])) {
            let p = at.next().unwrap();
            let row = s.next_log_probs().unwrap();
            assert!((row[t as usize] - p.log_prob(&weights)).abs() < 1e-9);
            // in neither branch: the parent's own value, bit for bit
            let native = base.next_log_probs().unwrap();
            for kept in [end as usize, unknown] {
                assert_eq!(row[kept].to_bits(), native[kept].to_bits());
            }
            let sum: f64 = row.iter().map(|x| x.exp()).sum();
            assert!((sum - 1.0).abs() < 1e-9);
            base.push_unscored_from(t, Mode::Observed).unwrap();
            kinds.insert(p.kind);
            s.push_unscored_from(t, Mode::Observed).unwrap();
        }
        assert!(s.replay_difference().unwrap().is_none());
    }
    assert!(at.next().is_none());
    without_the_section(&ck, &old, &docs);
    identity_edits(&composition, &model, allowance, &ck.vocab);
    one_fit_path(&r, &dir, &new);
    assert!([Kind::Earlier, Kind::First, Kind::End]
        .iter()
        .all(|k| kinds.contains(k)));

    // refusals before anything is written
    let mut wrong = r.clone();
    wrong.parent_id = "0".repeat(64);
    assert!(matches!(
        fit(wrong, &|| false, &|_, _| ()),
        Err(Refusal::Parent { .. })
    ));
    let mut many = r.clone();
    many.take = 100;
    assert!(matches!(
        fit(many, &|| false, &|_, _| ()),
        Err(Refusal::TooFewStories { asked: 100, .. })
    ));
    let mut small = r.clone();
    small.limits.values = 1;
    assert!(matches!(
        fit(small, &|| false, &|_, _| ()),
        Err(Refusal::Fit(_))
    ));
    let again = request(out, new, stories);
    assert!(matches!(
        fit(again, &|| false, &|_, _| ()),
        Err(Refusal::Composition(_))
    ));
    std::fs::remove_dir_all(dir).unwrap();
}
