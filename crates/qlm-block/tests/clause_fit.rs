//! The clause read from fit to checkpoint: the live session applies what was fitted, over the native row and over the
//! occurrence read, and shares out only what it may.
use qlm_block::clause_read::{Evidence, Source};
use qlm_block::compose::edit_request::GraphEditRequest as Edit;
use qlm_block::compose::{ComposedSession, Composition, StepAllowance};
use qlm_block::fit::base::{self, Split};
use qlm_block::fit::clauses::{estimate, fit, Common, Control, Parent, Refusal, Request, Text};
use qlm_block::fit::native::{AtLimit, Limits};
use qlm_block::fit::reuse::{self, Scaled};
use qlm_block::occurrence::{gate::Input, reuse::Path as Use};
use qlm_block::state::Mode;
use qlm_block::{Model, Policy, Sections};
use qlm_format::{sha256_hex, Checkpoint};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[path = "common/histories.rs"]
mod histories;

const CREATED: &str = "2026-12-21T00:00:00Z";
const TOKENS: usize = 64;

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

/// A small fitted base model, and the splits by role.
fn parent(dir: &Path) -> (PathBuf, String, impl Fn(&str) -> Split) {
    let a = "the cat sat on the mat and the dog sat on the rug .\nthe cat saw the mat .\nthe dog saw the rug .";
    let b = "the dog ran to the mat and the cat ran to the rug .\nthe dog saw the mat .\nthe cat saw the rug .";
    let c = "the zorbin sat on the mat .\nthe cat ran .\nthe zorbin saw the mat .";
    let manifest = json!({
        "statistics": split(dir, "stats.txt", 0, &[a, b, a, b]),
        "readout": split(dir, "read.txt", 10, &[b, c, a]),
        "heldout": split(dir, "held.txt", 20, &[a, b, c, a]),
        "facts": split(dir, "facts.txt", 30, &[a, b]),
        "stories": split(dir, "stories.txt", 40, &[b, c, a]),
    })
    .to_string();
    let file = dir.join("population.json");
    std::fs::write(&file, &manifest).unwrap();
    let source = move |role: &str| json!({"manifest": file, "sha256": sha256_hex(manifest.as_bytes()), "role": role});
    let limits = |positions: usize| {
        json!({"positions": positions, "values": 100_000, "iterations": 200, "trials": 32, "memory": 10,
            "ftol": 1e-9, "gtol": 1e-5, "at_limit": "keep"})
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
        "mixture": {"floor": 1e-30, "start": [1.0, 0.0], "limits": limits(60)},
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
    let role = move |r: &str| serde_json::from_value(source(r)).unwrap();
    (out, id, role)
}

fn scaled<T: Copy>(types: &[T]) -> Vec<Scaled<T>> {
    let one = |&evidence: &T| Scaled {
        evidence,
        scale: 2.0,
    };
    types.iter().map(one).collect()
}

fn limits() -> Limits {
    Limits {
        positions: 1000,
        values: 100_000,
        iterations: 200,
        trials: 40,
        memory: 10,
        gtol: 1e-7,
        ftol: 1e-12,
        at_limit: AtLimit::Fail,
    }
}

fn request(parent: PathBuf, parent_id: String, role: &impl Fn(&str) -> Split) -> Request {
    let text = |r: &str, take| Text {
        split: role(r),
        take,
        share: 0.5,
    };
    Request {
        parent,
        parent_id,
        texts: vec![text("facts", 2), text("stories", 3)],
        longest: TOKENS,
        max_tokens: TOKENS,
        cuts: vec!["and".into()],
        common: Common {
            words: 2,
            text: role("statistics"),
        },
        clause: scaled(&Evidence::ALL),
        word: Scaled {
            evidence: Source::ClauseLogp,
            scale: 2.0,
        },
        ridge: 1e-3,
        limits: limits(),
    }
}

fn expected_budget(r: &qlm_block::clause_read::ClauseRead, base: StepAllowance) -> StepAllowance {
    use qlm_block::cycle::Operator;
    let (minimum, growth) = r.requirements();
    assert_eq!(growth, 1);
    let mut total = base.max(minimum);
    total.nodes_per_token += growth;
    total
}

fn bits(row: &[f64]) -> Vec<u64> {
    row.iter().map(|x| x.to_bits()).collect()
}

/// A checkpoint as a later process opens it.
struct Opened {
    model: Model,
    composition: Composition,
    sections: Sections,
    vocab: Vec<String>,
}

fn opened(path: &Path) -> Opened {
    let ck = Checkpoint::open(path).unwrap();
    let sections = Sections::from_checkpoint(&ck).unwrap();
    Opened {
        model: Model::from_checkpoint_base_only(&ck).unwrap(),
        composition: Composition::from_sections(sections.clone(), &ck.vocab).unwrap(),
        sections,
        vocab: ck.vocab,
    }
}

impl Opened {
    fn session(&self) -> ComposedSession<&Model> {
        let below = self.sections.occurrences.as_ref();
        let base = below.map_or(StepAllowance::STANDARD, |f| f.allowance());
        let read = self.sections.clauses.as_ref();
        let s = self
            .composition
            .session(&self.model, Policy::Threshold, TOKENS);
        let s = s.unwrap();
        assert_eq!(
            s.allowance(),
            read.map_or(base, |r| expected_budget(r, base))
        );
        s
    }
    fn ids(&self, words: &str) -> Vec<u32> {
        let id = |w: &str| match w {
            "END" => self.vocab.len() as u32,
            w => self.vocab.iter().position(|v| v == w).unwrap() as u32,
        };
        words.split(' ').map(id).collect()
    }
}

/// The saved read against its parent, position by position: only the members move, and together they keep their total.
fn shares_out(before: &Opened, after: &Opened, r: &Request) {
    let parent = Parent::open(r, &|| false).unwrap();
    let read = after.sections.clauses.as_ref().unwrap();
    let end = after.vocab.len() as u32;
    let mut moved = 0;
    for doc in parent
        .documents(&r.texts[1].split, 0, 3, &|| false)
        .unwrap()
    {
        let (mut old, mut new) = (before.session(), after.session());
        for t in doc.iter().flat_map(|x| x.iter().copied().chain([end])) {
            let (a, b) = (old.next_log_probs().unwrap(), new.next_log_probs().unwrap());
            let found = read.read(&new.document().graph()).unwrap();
            // The write stores probabilities. Taking their logarithm can round differently
            // from the historical direct read. Compare exactly after that graph boundary.
            let expected = if found.clauses.is_empty() {
                a.clone()
            } else {
                let logp = read.choose(&found).unwrap();
                let beta = read.word.weight / read.word.scale;
                let members = found
                    .members
                    .iter()
                    .map(|m| (m.word as usize, beta * logp[m.clause].exp().ln()))
                    .collect::<Vec<_>>();
                qlm_block::cycle::Selection::redistribute(&a, &members, None).unwrap()
            };
            assert_eq!(bits(&b), bits(&expected));
            let members: Vec<u32> = found.members.iter().map(|m| m.word).collect();
            for w in (0..=end).filter(|w| !members.contains(w)) {
                assert_eq!(a[w as usize].to_bits(), b[w as usize].to_bits());
            }
            let total = |row: &[f64]| members.iter().map(|&w| row[w as usize].exp()).sum::<f64>();
            assert!((total(&a) - total(&b)).abs() < 1e-12);
            moved += usize::from(bits(&a) != bits(&b));
            old.push_unscored_from(t, Mode::Observed).unwrap();
            new.push_unscored_from(t, Mode::Observed).unwrap();
        }
        assert!(new.replay_difference().unwrap().is_none());
    }
    assert!(moved > 0);
}

/// Random histories on the saved reads: an edited session equals a new one given the edited words.
fn edited_words(after: &Opened) {
    let plan = histories::Plan {
        histories: 8,
        requests: 60,
        pushed: after.ids("the the cat dog mat rug and sat saw . END END END"),
        written: after.ids("the cat dog mat rug and"),
        end: after.vocab.len() as u32,
        unknown: None,
        row: "block.x",
    };
    let new = || after.session();
    let seen = histories::Check { plan, new: &new }.run();
    assert!(
        seen.word_edits > 8 && seen.link_edits > 8 && seen.evidence > 0,
        "{seen:?}"
    );
}

/// Through the session's own edit route: the evidence goes with the identity and comes back with it.
fn edits(after: &Opened) {
    let mut s = after.session();
    for t in after.ids("the cat sat on the mat and the dog sat on the rug . END the dog saw the") {
        s.push_unscored_from(t, Mode::Observed).unwrap();
    }
    let dog = s.document().graph().token_sequence().unwrap()[8];
    let rug = after.ids("rug")[0] as usize;
    let (original, _) = s.next_with_evidence().unwrap();
    for base_first in [true, false] {
        let mut other = after.session();
        for t in
            after.ids("the cat sat on the mat and the dog sat on the rug . END the dog saw the")
        {
            other.push_unscored_from(t, Mode::Observed).unwrap();
        }
        if base_first {
            assert_eq!(bits(&other.base_log_probs().unwrap()), bits(&original));
        } else {
            other.position_row("base").unwrap();
        }
        assert_eq!(bits(&other.next_log_probs().unwrap()), bits(&original));
        assert!(other.replay_difference().unwrap().is_none());
    }
    let link = |attached| Edit::FormLink {
        token: dog,
        attached,
    };
    s.apply_graph_edit(link(false)).unwrap();
    let without = s.next_log_probs().unwrap();
    assert_ne!(original[rug].to_bits(), without[rug].to_bits());
    assert!(s.replay_difference().unwrap().is_none());
    s.apply_graph_edit(link(true)).unwrap();
    // read with its evidence this time: the same row
    let (restored, _) = s.next_with_evidence().unwrap();
    assert_eq!(bits(&original), bits(&restored));
    assert!(s.replay_difference().unwrap().is_none());
    let tokens = s.document().graph().token_sequence().unwrap();
    let cut = |attached| Edit::FormLink {
        token: tokens[6],
        attached,
    };
    s.apply_graph_edit(cut(false)).unwrap();
    s.next_log_probs().unwrap();
    let selected_tokens = |session: &ComposedSession<&Model>| {
        let g = session.document().graph();
        let last = *g.token_sequence().unwrap().last().unwrap();
        let member = g.types.get(qlm_block::clause_read::MEMBER).unwrap();
        g.edges(last, g.types.get(qlm_block::clause_read::SELECTS).unwrap())
            .into_iter()
            .map(|e| {
                g.edges(e.dst, member)
                    .iter()
                    .map(|m| m.dst)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(selected_tokens(&s), [tokens[..14].to_vec()]);
    assert!(s.replay_difference().unwrap().is_none());
    s.push_unscored_from(after.ids("dog")[0], Mode::Observed)
        .unwrap();
    s.next_log_probs().unwrap();
    assert_eq!(selected_tokens(&s), [tokens[..14].to_vec()]);
    s.apply_graph_edit(cut(true)).unwrap();
    let before = s.next_log_probs().unwrap();
    assert_eq!(
        selected_tokens(&s),
        [tokens[..6].to_vec(), tokens[6..14].to_vec()]
    );
    // Replacing only a historical selection cannot change the pending distribution.
    s.apply_graph_edit(Edit::Selects {
        token: *tokens.last().unwrap(),
        to: vec![],
    })
    .unwrap();
    assert_eq!(bits(&before), bits(&s.next_log_probs().unwrap()));
    assert!(s.replay_difference().unwrap().is_none());
    let current = *s
        .document()
        .graph()
        .token_sequence()
        .unwrap()
        .last()
        .unwrap();
    s.apply_graph_edit(Edit::Selects {
        token: current,
        to: vec![],
    })
    .unwrap();
    s.apply_graph_edit(link(false)).unwrap();
    let (_, report) = s.next_with_evidence().unwrap();
    assert!(selected_tokens(&s).is_empty());
    let selection = &report
        .decisions
        .iter()
        .find(|d| d.terms["form"] == qlm_block::clause_read::NAME)
        .unwrap()
        .terms["selection"];
    assert_eq!(selection["status"], "intervention");
    assert_eq!(selection["edges"], json!([]));
    assert!(s.replay_difference().unwrap().is_none());
}

fn refusals(r: &Request, fitted: (PathBuf, String), role: &impl Fn(&str) -> Split) {
    let refused = |change: &dyn Fn(&mut Request)| {
        let mut r = r.clone();
        change(&mut r);
        fit(r, &|| false, &|_, _| ()).err().unwrap()
    };
    let wrong = refused(&|r| r.parent_id = "0".repeat(64));
    assert!(matches!(wrong, Refusal::Parent { .. }));
    let many = refused(&|r| r.texts[0].take = 100);
    assert!(matches!(many, Refusal::TooFewStories { asked: 100, .. }));
    let cut = refused(&|r| r.cuts.push("absent".into()));
    assert!(matches!(cut, Refusal::Cut(w) if w == "absent"));
    let share = refused(&|r| r.texts[0].share = 0.0);
    assert!(matches!(share, Refusal::Shares));
    assert!(matches!(refused(&|r| r.texts.clear()), Refusal::Shares));
    let small = refused(&|r| r.limits.values = 1);
    assert!(matches!(small, Refusal::Fit(_)));
    let short = refused(&|r| r.longest = 1);
    assert!(matches!(short, Refusal::Fit(_)));
    // a section fitted under clause-read/1 (it records no semantics) is refused, typed, never run as a writer; so is
    // one that names another semantics
    let manifest = || sha256_hex(&std::fs::read(fitted.0.join("manifest.json")).unwrap());
    let before = manifest();
    let saved = Checkpoint::open(&fitted.0).unwrap();
    for recorded in [None, Some("clause-read/1")] {
        let mut old = saved.clone();
        let section = old.manifest["config"]["clause_read"]
            .as_object_mut()
            .unwrap();
        match recorded {
            None => drop(section.remove("semantics")),
            Some(s) => drop(section.insert("semantics".into(), json!(s))),
        }
        match Sections::from_checkpoint(&old) {
            Err(qlm_format::Error::Native(qlm_format::NativeRefusal::FittedUnder {
                section,
                recorded: r,
                runs,
            })) => {
                assert_eq!(section, qlm_block::clause_read::NAME);
                assert_eq!(r.as_deref(), recorded);
                assert_eq!(runs, qlm_block::clause_read::SEMANTICS);
            }
            other => panic!("not refused as fitted under other semantics: {other:?}"),
        }
    }
    assert!(Sections::from_checkpoint(&saved).is_ok());
    // the refusal reads the section and writes nothing
    assert_eq!(manifest(), before);
    let again = request(fitted.0, fitted.1, role);
    let twice = fit(again, &|| false, &|_, _| ()).err().unwrap();
    assert!(matches!(twice, Refusal::Composition(_)));
}

#[test]
fn the_saved_read_shares_out_over_the_native_row_and_over_the_occurrence_read() {
    let dir = std::env::temp_dir().join(format!("qlm-clause-fit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (native, id, role) = parent(&dir);
    let below = reuse::Request {
        parent: native.clone(),
        parent_id: id.clone(),
        stories: role("stories"),
        take: 3,
        max_tokens: TOKENS,
        rarity_floor: 1e-3,
        gate: scaled(&[Input::Constant, Input::NativeOdds]),
        paths: scaled(&[Use::SameSentence, Use::LogDistance]),
        run_limit: None,
        declared: None,
        ridge: 1e-3,
        limits: limits(),
    };
    let reused = dir.join("reuse");
    let reused_id = reuse::fit(below, &|| false, &|_, _| ())
        .unwrap()
        .save(&reused, "ab".repeat(32), CREATED)
        .unwrap();
    for (name, path, id) in [("native", native, id), ("over", reused, reused_id)] {
        let r = request(path.clone(), id, &role);
        let fitted = fit(r.clone(), &|| false, &|_, _| ()).unwrap();
        assert!(fitted.estimates.clause.criterion.converged());
        assert!(fitted.estimates.word.criterion.converged());
        let out = dir.join(name);
        let new = fitted.save(&out, "ab".repeat(32), CREATED).unwrap();
        let (before, after) = (opened(&path), opened(&out));
        assert_eq!(after.sections.clauses.as_ref(), Some(fitted.read()));
        // what the composition holds is what the sections say
        assert_eq!(
            after
                .composition
                .to_sections(&after.vocab, qlm_block::spell::SENTENCES_1)
                .unwrap()
                .clauses,
            after.sections.clauses
        );
        // the parent's own arrays, bit for bit
        let (old, ck) = (
            Checkpoint::open(&path).unwrap(),
            Checkpoint::open(&out).unwrap(),
        );
        for (name, a) in &old.arrays {
            assert_eq!(ck.arrays[name].data.to_vec(), a.data.to_vec(), "{name}");
        }
        let recorded = &ck.provenance()["sections"]["clause_read"];
        assert_eq!(
            recorded["settings"]["cuts"],
            json!({"words": ["and"], "origin": "supplied"})
        );
        let mut after = after;
        use qlm_block::clause_read;
        use qlm_block::fit::selected::{fit as acquire, Request as FitRequest, Stage};
        let mut req = FitRequest {
            parent: out.clone(),
            parent_id: new.clone(),
            texts: r.texts.clone(),
            threads: 1,
            max_positions: 4096,
            max_members: 100000,
            stage: Stage::Redistribution {
                selects: vec![clause_read::SELECTS.into()],
                members: vec![clause_read::MEMBER.into()],
                upper: 30.,
                iterations: 10,
            },
        };
        // Start with a read bound by the actual parent loader. This parity fixture
        // uses the writer's original coefficient to check the two-stage rewrite.
        let mut selected = acquire(req.clone(), &|| false).unwrap().read().clone();
        let c = after.sections.clauses.as_ref().unwrap();
        selected.word.weight = c.word.weight;
        selected.word.scale = c.word.scale;
        after.sections.selected = Some(selected);
        after
            .sections
            .composition
            .push(qlm_block::sections::CompositionStage::Selected);
        after.composition =
            Composition::from_sections(after.sections.clone(), &after.vocab).unwrap();
        shares_out(&before, &after, &r);
        edited_words(&after);
        edits(&after);
        open_vocabulary(&after);
        assert!(acquire(req.clone(), &|| true).is_err());
        assert!(acquire(
            FitRequest {
                parent_id: "00".repeat(32),
                ..req.clone()
            },
            &|| false
        )
        .is_err());
        assert!(acquire(
            FitRequest {
                max_positions: 1,
                ..req.clone()
            },
            &|| false
        )
        .is_err());
        let mut mixed = None;
        for step in ["mixed", "regulated"] {
            let acquired = acquire(req.clone(), &|| false).unwrap();
            let mut value = json!(&req);
            value["task"] = json!("selected_read");
            let task = base::Task::new(&serde_json::to_vec(&value).unwrap(), &|| false).unwrap();
            let seen = std::cell::RefCell::new(vec![]);
            let product = task
                .fit(&|| false, &|stage, event| {
                    assert_eq!(stage.name(), "selected_read");
                    if let base::Event::Progress(qlm_block::fit::native::Progress::Observed {
                        positions,
                    }) = event
                    {
                        seen.borrow_mut().push(positions);
                    }
                })
                .unwrap();
            let counts = seen.into_inner();
            assert_eq!(counts.len(), req.texts.len());
            assert!(counts.windows(2).all(|pair| pair[0] < pair[1]));
            assert_eq!(&product.report().unwrap()["fit"], acquired.record());
            let folder = out.with_extension(step);
            req.parent_id = acquired.save(&folder, "ab".repeat(32), CREATED).unwrap();
            mixed = mixed.or(Some((folder.clone(), req.parent_id.clone())));
            let loaded = opened(&folder);
            assert_eq!(loaded.sections.selected.as_ref(), Some(acquired.read()));
            assert_eq!(
                loaded
                    .composition
                    .to_sections(&loaded.vocab, qlm_block::spell::SENTENCES_1)
                    .unwrap()
                    .selected,
                loaded.sections.selected
            );
            edits(&loaded);
            req.parent = folder;
            req.stage = Stage::Conditional {
                protected: 1,
                budget: 0.01,
                minimum: 1,
                charge: 0.,
                penalties: vec![1.],
                // supplied model data, kept by the section beside the fitted cells
                conditions: serde_json::from_value(json!({"origin": "supplied",
                    "strengths": ["0.0", "0.5", "1.0", "2.0"],
                    "predicates": [{"eligible_mass": {"at_least": "0.1"}}, "weights_vary"]}))
                .unwrap(),
            };
        }
        assert!(acquire(req.clone(), &|| false).is_err());
        fitted_strengths(req, mixed.unwrap(), &out);
        refusals(&r, (out, new), &role);
        // a control moves the shared words and nothing else: other weights from the same positions
        let parent = Parent::open(&r, &|| false).unwrap();
        let control =
            estimate(&parent, &r, Control::Any { seed: 7 }, &|| false, &|_, _| ()).unwrap();
        assert_eq!(control.clause.positions, fitted.estimates.clause.positions);
        assert_ne!(
            control.clause.parameters,
            fitted.estimates.clause.parameters
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}

// COMPOSE-006's fitted strengths over the mixed read: a table and the comparator, with the slot fit among the supplied
// predicates, each saved, reloaded with its slot table and equal to what was fitted.
fn fitted_strengths(
    mut req: qlm_block::fit::selected::Request,
    (parent, parent_id): (std::path::PathBuf, String),
    out: &std::path::Path,
) {
    use qlm_block::fit::selected::{fit as acquire, FitForm, Stage};
    use qlm_block::selected_read::{Evidence, Form};
    req.parent = parent;
    req.parent_id = parent_id;
    let stage = |form: &str, minimum: usize, limit: &str| -> Stage {
        serde_json::from_value(json!({"fitted": {"protected": 1, "penalty": 1.0, "minimum": minimum, "ridge": 0.001,
            "limit": limit, "form": form, "origin": "supplied", "iterations": 50, "gtol": 1e-9,
            "predicates": [{"slot_fit": {"below": "0.5"}}, {"eligible_mass": {"at_least": "0.1"}}]}}))
        .unwrap()
    };
    for (form, kind) in [("table", FitForm::Table), ("linear", FitForm::Linear)] {
        req.stage = stage(form, 1, "6.0");
        let acquired = acquire(req.clone(), &|| false).unwrap();
        let read = acquired.read();
        let Some(Evidence::Fitted(f)) = read.contribution.as_ref().map(|c| &c.evidence) else {
            panic!("a fitted contribution")
        };
        assert!(f.valid() && read.slots.is_some());
        assert!((0..f.cells()).all(|k| (0. ..=6.).contains(&f.strength(k))));
        assert_eq!(matches!(f.form, Form::Table { .. }), kind == FitForm::Table);
        let folder = out.with_extension(form);
        acquired.save(&folder, "ab".repeat(32), CREATED).unwrap();
        let loaded = opened(&folder);
        let back = loaded.sections.selected.as_ref().unwrap();
        assert_eq!(back.contribution, read.contribution);
        assert!(back.slots.is_some());
    }
    // a minimum no cell reaches leaves every strength at none
    req.stage = stage("table", usize::MAX, "6.0");
    let none = acquire(req.clone(), &|| false).unwrap();
    let Some(Evidence::Fitted(f)) = none.read().contribution.as_ref().map(|c| &c.evidence) else {
        panic!("a fitted contribution")
    };
    assert!((0..f.cells()).all(|k| f.strength(k) == 0.));
    // limits the request must state
    for bad in [
        stage("table", 0, "6.0"),
        stage("table", 1, "0.0"),
        stage("table", 1, "-1.0"),
    ] {
        req.stage = bad;
        assert!(acquire(req.clone(), &|| false).is_err());
    }
}

fn open_vocabulary(after: &Opened) {
    use qlm_block::sections::{CompositionStage, SpellSection};
    use qlm_block::{CharNgram, SpellParams, SpellVocab};
    let mut sections = after.sections.clone();
    let c = sections.clauses.as_ref().unwrap();
    let vocab = SpellVocab::new(c.width, c.unknown.unwrap(), "abc?".chars().collect(), 3).unwrap();
    let ngram =
        CharNgram::count(&[(vec![0, 1], 1.), (vec![2, 1, 0], 1.)], 3, vocab.n_sym()).unwrap();
    let mut ids = after.ids("the cat saw the mat . END the");
    ids.extend(vocab.spell("cab").unwrap());
    ids.extend(after.ids("saw the dog . END the"));
    let width = vocab.len();
    sections.spell = Some(SpellSection {
        vocab,
        ngram: ngram.into(),
        params: SpellParams {
            lam: 0.9,
            half: 1e9,
            beta: 40.,
            max_len: 6,
        },
        text: qlm_block::spell::SENTENCES_1.into(),
        max_words: None,
    });
    sections.composition.push(CompositionStage::Spell);
    let comp = Composition::from_sections(sections.clone(), &after.vocab).unwrap();
    assert_eq!(
        comp.to_sections(&after.vocab, qlm_block::spell::SENTENCES_1)
            .unwrap()
            .composition,
        sections.composition
    );
    let below = sections
        .occurrences
        .as_ref()
        .map_or(StepAllowance::STANDARD, |f| f.allowance());
    let mut s = comp
        .session(&after.model, Policy::Threshold, TOKENS)
        .unwrap();
    assert_eq!(s.allowance(), expected_budget(c, below));
    for id in ids {
        let row = s.next_log_probs().unwrap();
        assert_eq!(row.len(), width);
        assert!(row[id as usize].is_finite());
        s.push_unscored_from(id, Mode::Observed).unwrap();
    }
    s.next_log_probs().unwrap();
    assert!(s.replay_difference().unwrap().is_none());
}
