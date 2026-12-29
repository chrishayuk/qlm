//! The count-and-recency read from fit to checkpoint: what is saved is what was fitted, and the live session, the
//! saved row and the arithmetic on the frozen parent agree.
use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest as Edit};
use qlm_block::compose::form_edit::FormEditError;
use qlm_block::compose::{Composition, StepAllowance};
use qlm_block::fit::base::{self, Split};
use qlm_block::fit::native::{AtLimit, Limits};
use qlm_block::fit::reuse::{fit, Kind, Parent, Refusal, Request, Scaled, Select};
use qlm_block::occurrence::gate::Input;
use qlm_block::occurrence::reuse::Path as Use;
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
        "model":{"arm":"F1","composition":["exact_memory"]},"min_count": 2,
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
    let prepared = base::Prepared::new(&serde_json::to_vec(&request).unwrap(), &never).unwrap();
    let out = dir.join("parent");
    let id = base::fit(prepared, &never, &|_, _| ())
        .unwrap()
        .save(
            &out,
            qlm_block::sections::EntryPoint::FitCommand,
            "cd".repeat(32),
            CREATED,
        )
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
        run_limit: None,
        declared: None,
        select: None,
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

/// A session takes the allowance its reads need without being told, and then admits a document of its whole token
/// budget; the standard allowance, given explicitly, refuses the same document before its end (22 Dec 2026: every
/// TinyStories item of a composed model was refused 1 to 4 nodes over, through sessions that took the standard one).
fn at_the_token_limit(c: &Composition, model: &Model, needed: StepAllowance, vocab: &[String]) {
    const BUDGET: usize = 64;
    let id = |w: &str| vocab.iter().position(|v| v == w).unwrap() as u32;
    let words: Vec<u32> = "the cat sat on the mat .".split(' ').map(id).collect();
    let run = |s: &mut qlm_block::compose::ComposedSession<&Model>| -> Result<(), String> {
        for &t in words.iter().cycle().take(BUDGET) {
            s.next_log_probs()?;
            s.push_unscored_from(t, Mode::Observed)?;
        }
        Ok(())
    };
    let mut own = c.session(model, Policy::Threshold, BUDGET).unwrap();
    assert_eq!(own.allowance(), needed);
    run(&mut own).unwrap();
    let mut standard = (c.session(model, Policy::Threshold, BUDGET).unwrap())
        .with_allowance(StepAllowance::STANDARD);
    let refused = run(&mut standard).unwrap_err();
    assert!(refused.contains("would read"), "{refused}");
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
    let new = fitted.save(&out, "ab".repeat(32), CREATED).unwrap();
    let ck = Checkpoint::open(&out).unwrap();
    assert_eq!(ck.id, new);
    let sections = Sections::from_checkpoint(&ck).unwrap();
    assert_eq!(sections.occurrences, Some(fitted.read().clone().into()));

    let mut swapped = ck.vocab.clone();
    swapped.swap(0, 1);
    assert!(
        matches!(Composition::from_sections(sections.clone(), &swapped), Err(e) if e.contains("row index"))
    );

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
    identity_edits(&composition, &model, allowance, &ck.vocab);
    at_the_token_limit(&composition, &model, allowance, &ck.vocab);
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

/// A path the engine has no name for, declared in the request (27 Dec 2026): it is fitted with the named types, saved
/// as the policy form that carries declarations, reopened from disk as the policy that was fitted, and applied by
/// the session. The declaration is supplied here; only its weight is fitted.
#[test]
fn a_declared_path_is_fitted_saved_and_reopened() {
    use qlm_block::declared::{Feature, Quantity, Reach, Shape};
    let uses = Reach::Uses {
        relation: lexical::FORM.to_string(),
    };
    declared_fit("log_uses", Feature::new(Quantity::Count(uses), Shape::Ln1p));
}

/// The same with a path that follows the document's own sentence membership, named by the declaration: the
/// candidate's uses that belong to the sentence the latest Token belongs to. The composed session's document
/// writes that relation; a document without it would refuse the fit.
#[test]
fn a_declared_path_follows_the_documents_sentence_membership() {
    use qlm_block::declared::{Feature, Origin, Path, Quantity, Reach, Shape, Step, When};
    let sentence = || vec![Step::out(qlm_wgraph::sequence::IN_SENTENCE)];
    let together = Path::new(Origin::Subject, vec![Step::back(lexical::FORM)]).keeping(
        sentence(),
        When::Meets,
        Path::new(Origin::Latest, sentence()),
    );
    declared_fit(
        "uses_with_latest",
        Feature::new(Quantity::Count(Reach::Path(together)), Shape::Ln1p),
    );
}

fn declared_fit(name: &str, feature: qlm_block::declared::Feature) {
    use qlm_block::declared::{Declarations, Named};
    use qlm_block::occurrence::reuse::VERSION_DECLARED;
    let dir = std::env::temp_dir().join(format!("qlm-reuse-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (parent, id, stories) = parent(&dir);
    let named = request(parent.clone(), id.clone(), stories.clone());
    let mut r = named.clone();
    r.declared = Some(Declarations {
        gate: vec![],
        paths: vec![Scaled {
            evidence: Named {
                name: name.into(),
                feature,
            },
            scale: 2.0,
        }],
    });
    let fitted = fit(r.clone(), &|| false, &|_, _| ()).unwrap();
    let without = fit(named, &|| false, &|_, _| ()).unwrap();
    for step in [&fitted.gate, &fitted.words] {
        assert!(step.criterion.converged());
    }
    // one more fitted weight than the named types alone, and it is used
    assert_eq!(
        fitted.words.parameters.len(),
        without.words.parameters.len() + 1
    );
    let read = fitted.read();
    assert_eq!(read.version, VERSION_DECLARED);
    let own = &read.declared.as_ref().unwrap().paths;
    assert_eq!(own.len(), 1);
    assert_eq!(own[0].evidence.name, name);
    assert!(own[0].scale != 0.0);

    // saved, and reopened from disk as the policy that was fitted
    let out = dir.join("read");
    let new = fitted.save(&out, "ab".repeat(32), CREATED).unwrap();
    let ck = Checkpoint::open(&out).unwrap();
    assert_eq!(ck.id, new);
    assert_eq!(
        ck.manifest["config"]["occurrence_read"]["version"],
        json!(VERSION_DECLARED)
    );
    let sections = Sections::from_checkpoint(&ck).unwrap();
    assert_eq!(sections.occurrences, Some(read.clone().into()));

    // each position: the live session with the reopened read against the fit's own arithmetic
    let opened = Parent::open(&r).unwrap();
    let docs = opened.stories(&stories, 0, 3, &|| false).unwrap();
    let rows = opened.observe(&docs, r.limits.values).unwrap();
    let weights = fitted.weights();
    let model = Model::from_checkpoint_base_only(&ck).unwrap();
    let allowance = sections.occurrences.as_ref().unwrap().allowance();
    let composition = Composition::from_sections(sections, &ck.vocab).unwrap();
    let end = model.end() as u32;
    let mut at = rows.iter();
    for doc in &docs {
        let mut s = composition
            .session(&model, Policy::Threshold, 64)
            .unwrap()
            .with_allowance(allowance);
        for t in doc.iter().flat_map(|x| x.iter().copied().chain([end])) {
            let p = at.next().unwrap();
            let row = s.next_log_probs().unwrap();
            assert!((row[t as usize] - p.log_prob(&weights)).abs() < 1e-9);
            s.push_unscored_from(t, Mode::Observed).unwrap();
        }
        assert!(s.replay_difference().unwrap().is_none());
    }
    assert!(at.next().is_none());
    std::fs::remove_dir_all(dir).unwrap();
}

/// The copy-run terms (22 Dec 2026): fitted by the same fit, applied by the same session, held within the allowance
/// the read declares, and refused without the caller's trace-back budget.
#[test]
fn the_copy_run_terms_are_fitted_applied_and_admitted_at_the_token_limit() {
    let dir = std::env::temp_dir().join(format!("qlm-reuse-runs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (parent, id, stories) = parent(&dir);
    let mut r = request(parent, id, stories.clone());
    r.paths = scaled(&[Use::SameSentence, Use::CopyRun, Use::RunCrossesEnd]);
    r.gate = scaled(&[Input::Constant, Input::NativeOdds, Input::LongestRun]);
    // refused before anything is read: no budget where the runs are read, or a budget where nothing reads them
    let refused = |q: Request| fit(q, &|| false, &|_, _| ()).err().map(|e| e.to_string());
    let invalid = |m: Option<String>| m.is_some_and(|m| m.contains("invalid reuse policy"));
    assert!(invalid(refused(r.clone())));
    let mut unread = r.clone();
    unread.paths = scaled(&[Use::SameSentence]);
    unread.gate = scaled(&[Input::Constant]);
    unread.run_limit = Some(8);
    assert!(invalid(refused(unread)));
    r.run_limit = Some(8);
    let fitted = fit(r.clone(), &|| false, &|_, _| ()).unwrap();
    let out = dir.join("read");
    fitted.save(&out, "ab".repeat(32), CREATED).unwrap();
    let ck = Checkpoint::open(&out).unwrap();
    let sections = Sections::from_checkpoint(&ck).unwrap();
    assert_eq!(sections.occurrences, Some(fitted.read().clone().into()));
    let opened = Parent::open(&r).unwrap();
    let docs = opened.stories(&stories, 0, 3, &|| false).unwrap();
    let rows = opened.observe(&docs, r.limits.values).unwrap();
    assert!(rows.iter().any(|p| p.kind == Kind::Earlier));
    let weights = fitted.weights();
    let model = Model::from_checkpoint_base_only(&ck).unwrap();
    let allowance = sections.occurrences.as_ref().unwrap().allowance();
    let composition = Composition::from_sections(sections, &ck.vocab).unwrap();
    let end = model.end() as u32;
    let mut at = rows.iter();
    for doc in &docs {
        let mut s =
            (composition.session(&model, Policy::Threshold, 64).unwrap()).with_allowance(allowance);
        for t in doc.iter().flat_map(|x| x.iter().copied().chain([end])) {
            let row = s.next_log_probs().unwrap();
            assert!((row[t as usize] - at.next().unwrap().log_prob(&weights)).abs() < 1e-9);
            {
                let g = s.document().graph();
                if !g.token_nodes().is_empty() {
                    let run = g
                        .occurrences(lexical::FORM, end as usize + 1, 64)
                        .unwrap()
                        .runs(8)
                        .unwrap();
                    assert!(run.stored());
                    assert_eq!(
                        g.edges(
                            run.anchor().unwrap(),
                            g.types.get(qlm_wgraph::occurrence::MATCH).unwrap()
                        )
                        .len(),
                        g.token_nodes().len()
                    );
                }
            }
            s.push_unscored_from(t, Mode::Observed).unwrap();
        }
        assert!(s.unclassified_types().is_empty());
        assert_eq!(s.replay_difference().unwrap(), None);
    }
    assert!(at.next().is_none());
    at_the_token_limit(&composition, &model, allowance, &ck.vocab);
    std::fs::remove_dir_all(dir).unwrap();
}

/// `qlm fit` runs the reuse read's fit as a task: the request is the read's own with `"task": "reuse_read"`, and the
/// checkpoint it saves is the one the fit saves directly, file for file.
#[test]
fn the_fit_task_saves_what_the_direct_fit_saves() {
    let dir = std::env::temp_dir().join(format!("qlm-reuse-task-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (parent, id, stories) = parent(&dir);
    let r = request(parent, id, stories);
    let mut tasked = serde_json::to_value(&r).unwrap();
    tasked["task"] = json!("reuse_read");
    use base::composed::Composed;
    let mut precise = tasked.clone();
    precise["ridge"] = json!(1e-30);
    let raw = precise.to_string();
    let Some(Composed::Reuse(parsed)) = Composed::read(raw.as_bytes()).unwrap() else {
        panic!()
    };
    assert_eq!(parsed.ridge.to_bits(), 1e-30f64.to_bits());
    for key in ["ridge", "task", "gtol"] {
        let key = format!(r#""{key}":"#);
        let bad = raw.replacen(&key, &format!("{key}0,{key}"), 1);
        assert!(Composed::read(bad.as_bytes()).is_err());
    }
    let task = base::Task::new(&serde_json::to_vec(&tasked).unwrap(), &|| false).unwrap();
    assert_eq!(task.summary()["task"], json!("reuse_read"));
    let steps = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let report = |stage: base::Stage, _| {
        steps.lock().unwrap().insert(stage.name());
    };
    let product = task.fit(&|| false, &report).unwrap();
    assert_eq!(
        steps.into_inner().unwrap().into_iter().collect::<Vec<_>>(),
        ["reuse_read.gate", "reuse_read.words"]
    );
    let (a, b) = (dir.join("task"), dir.join("direct"));
    let via_task = product.save(&a, "ab".repeat(32), CREATED).unwrap();
    let direct = fit(r, &|| false, &|_, _| ()).unwrap();
    assert_eq!(direct.save(&b, "ab".repeat(32), CREATED).unwrap(), via_task);
    let files = |d: &Path| {
        let mut v: Vec<_> = walk(d)
            .into_iter()
            .map(|p| {
                (
                    p.strip_prefix(d).unwrap().to_owned(),
                    std::fs::read(&p).unwrap(),
                )
            })
            .collect();
        v.sort();
        v
    };
    assert_eq!(files(&a), files(&b));
    let manifest = Checkpoint::open(&a).unwrap().manifest;
    assert_eq!(
        manifest["provenance"]["entry_point"],
        json!("qlm fit, task reuse_read")
    );
    assert!(product.report().is_some());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A selection fits the words step once per type not yet admitted, judges each on a story the fit did not see, and
/// keeps only what it admitted: the same request admits the same types, the saved read reopens with just those, and
/// a penalty nothing can beat admits nothing, which is refused by name.
#[test]
fn the_selection_keeps_only_what_it_admitted() {
    let dir = std::env::temp_dir().join(format!("qlm-reuse-select-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (parent, id, stories) = parent(&dir);
    let mut r = request(parent, id, stories);
    let pool = [Use::SameSentence, Use::LogDistance, Use::BaseLogp];
    r.take = 2;
    // every round admits its best, whatever it gains: the mechanics, not the data, are under test
    let select = Select {
        validate: 1,
        penalty: f64::NEG_INFINITY,
        admit: 2,
        gate: false,
        rotate: false,
    };
    r.select = Some(select);
    let fitted = fit(r.clone(), &|| false, &|_, _| ()).unwrap();
    let rounds = fitted.selection.clone().unwrap().words;
    assert_eq!(
        fitted.selection.as_ref().unwrap().gate,
        None,
        "the gate was not asked for"
    );
    let fits: Vec<usize> = rounds.iter().map(|x| x.fits).collect();
    assert_eq!(fits, [1, 3, 2], "none, then each type not yet admitted");
    assert_eq!(rounds[0].admitted, None);
    let mut admitted: Vec<Use> = rounds
        .iter()
        .filter_map(|x| x.admitted)
        .map(|i| pool[i])
        .collect();
    let mut kept: Vec<Use> = fitted.read().paths.iter().map(|w| w.evidence).collect();
    admitted.sort();
    kept.sort();
    assert_eq!(kept, admitted);
    assert_eq!(kept.len(), 2);
    assert!(rounds.iter().all(|x| x.loss.is_finite()));

    let again = fit(r.clone(), &|| false, &|_, _| ()).unwrap();
    assert_eq!(again.selection, fitted.selection);
    assert_eq!(again.read(), fitted.read());

    let out = dir.join("selected");
    fitted.save(&out, "ab".repeat(32), CREATED).unwrap();
    let ck = Checkpoint::open(&out).unwrap();
    let sections = Sections::from_checkpoint(&ck).unwrap();
    assert_eq!(sections.occurrences, Some(fitted.read().clone().into()));
    assert_eq!(
        ck.manifest["provenance"]["sections"][qlm_block::occurrence::NAME]["settings"]["select"]
            ["admit"],
        json!(2)
    );

    r.select = Some(Select {
        penalty: f64::INFINITY,
        ..select
    });
    assert!(
        matches!(fit(r, &|| false, &|_, _| ()), Err(Refusal::Session(e)) if e.contains("admitted no evidence"))
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

fn walk(d: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    for e in std::fs::read_dir(d).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            out.extend(walk(&p));
        } else {
            out.push(p);
        }
    }
    out
}
