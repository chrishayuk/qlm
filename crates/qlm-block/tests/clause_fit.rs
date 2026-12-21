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
use qlm_block::{Model, Policy, Sections};
use qlm_format::{sha256_hex, Checkpoint};
use qlm_wgraph::Mode;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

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
        "model": {"arm": "F1", "composition": ["exact_memory"]},
        "min_count": 2,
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
    let prepared = base::Prepared::new(request.to_string().as_bytes(), &never).unwrap();
    let out = dir.join("parent");
    let id = base::fit(prepared, &never, &|_, _| ())
        .unwrap()
        .save(&out, "cd".repeat(32), CREATED)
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
        s.unwrap()
            .with_allowance(read.map_or(base, |r| r.allowance(base)))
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
            // the session's row is the arithmetic of the read on the row below it
            assert_eq!(bits(&b), bits(&read.combine(&a, &found).unwrap()));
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

/// Through the session's own edit route: the evidence goes with the identity and comes back with it.
fn edits(after: &Opened) {
    let mut s = after.session();
    for t in after.ids("the cat sat on the mat and the dog sat on the rug . END the dog saw the") {
        s.push_unscored_from(t, Mode::Observed).unwrap();
    }
    let dog = s.document().graph().token_sequence().unwrap()[8];
    let rug = after.ids("rug")[0] as usize;
    let original = s.next_log_probs().unwrap();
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
        shares_out(&before, &after, &r);
        edits(&after);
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
