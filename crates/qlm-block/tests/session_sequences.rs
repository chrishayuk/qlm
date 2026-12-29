//! Random sequences of pushes, refusals, reads, open regions and resets against a clean run: after any
//! of them a session is the one that took only the accepted ids. Which ids are accepted is decided by a
//! small independent model of the rules, and every situation the sequences are meant to reach is counted.
//!
//! The clean run takes every id unscored and is read only when compared: a fault in what a session keeps
//! between reads would otherwise be the same on both sides. The values of scored pushes are checked by a
//! second run that reads at every position.

mod common;

use qlm_block::bench_data::{self, lcg};
use qlm_block::compose::*;
use qlm_block::spell::SpellParams;
use qlm_block::state::{Mode, StateBudgets};
use qlm_block::story::{Admission, Admit};
use qlm_block::*;
use std::collections::BTreeMap;
use std::sync::Arc;

/// An id, its origin, and whether it is scored.
type Id = (u32, Option<Mode>, bool);
/// An accepted id, its origin, and the value its push returned, if scored.
type Taken = (u32, Option<Mode>, Option<f64>);
type Reached = BTreeMap<&'static str, usize>;

const LIMIT: usize = 40;
const REGION: StateBudgets = StateBudgets {
    max_nodes: 4,
    max_edges: 4,
    max_dense_values: 0,
};

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        ((lcg(&mut self.0) + 0.5) * n as f64) as usize
    }
    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
}

fn rand(n: usize, scale: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| scale * lcg(&mut s)).collect()
}

/// A model with everything that reads back over a sentence or a story: a contextual value, a further
/// head, a distance-aware story read over two sentences, the interaction block, and a story memory
/// with an opening term.
fn model() -> Arc<Model> {
    let mut m = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let (din, d, rows) = (m.first_pass_width(), m.d(), m.embed.rows());
    let context = |seed| Some(ContextValue::new(din, d, rand(din * d, 0.2, seed)).unwrap());
    m.context = context(5);
    let mut head = Head {
        relevance: m.relevance.clone(),
        attention: m.attention,
        values: Embeddings::dense(d, rand(rows * d, 0.7, 40)),
        context: context(50),
    };
    head.relevance.m = rand(head.relevance.m.len(), 0.8, 60);
    m.heads.push(head);
    let (window, rank) = (2, 2);
    let read = StoryRead::new(StoryReadParts {
        window,
        d,
        din,
        rank,
        values: rand(rows * d, 0.5, 3),
        q: rand(din * rank, 0.6, 4),
        k: rand(d * rank, 0.6, 5),
        distance: Some(DistanceParts {
            value_maps: rand(window * d * d, 0.4, 6),
            query_bias: rand(din * window, 0.5, 7),
            bias: rand(window, 0.8, 8),
        }),
    });
    let mut m = m.with_story_read(Some(read.unwrap())).unwrap();
    let (din, dout) = (m.width(), 2 * m.d());
    let block = Interaction::new(InteractionParts {
        din,
        rank,
        dout,
        at: 0,
        mu: rand(din, 0.3, 9),
        sd: vec![0.8; din],
        p: rand(din * rank, 0.4, 11),
        r: rand(din * rank, 0.4, 12),
        o: rand(rank * dout, 0.4, 13),
    });
    m.interaction = Some(block.unwrap());
    let opening = Opening {
        weight: 0.7,
        delta: rand(m.v1(), 0.5, 10),
        source: "synthetic".into(),
    };
    let memory = common::memory(m.v1(), common::PARAMS, 7);
    m.story = Some(memory.with_opening(Some(opening)).unwrap());
    Arc::new(m)
}

/// The sequences can only find a fault in a part that acts: each one changes the readout input or the
/// distribution after the same story.
#[test]
fn every_part_of_the_test_model_acts() {
    let full = model();
    let at_end = |m: &Model, admit: bool| {
        let m = Arc::new(m.clone());
        let mut s = story(&m, ReadPath::Array, admit);
        let end = m.end() as u32;
        for (t, o) in [
            (1, Mode::Observed),
            (2, Mode::Statistical),
            (1, Mode::Statistical),
        ] {
            for t in [t, t + 2, end] {
                push_story(&mut s, (t, Some(o), false)).unwrap();
            }
        }
        // the opening term acts before a sentence's first word; the reads need earlier words
        let mut x = bits(&s.next_log_probs());
        for t in [3, 1, 5, 2, 4, 6] {
            push_story(&mut s, (t, Some(Mode::Observed), false)).unwrap();
            x.extend(bits(&s.readout_input()));
        }
        x
    };
    let want = at_end(&full, false);
    let without = |edit: &dyn Fn(&mut Model)| {
        let mut m = (*full).clone();
        edit(&mut m);
        at_end(&m, false)
    };
    let plain = common::memory(full.v1(), common::PARAMS, 7);
    let cases = [
        ("contextual value", without(&|m| m.context = None)),
        ("further head", without(&|m| m.heads.clear())),
        ("its context", without(&|m| m.heads[0].context = None)),
        ("story read", without(&|m| m.story_read = None)),
        ("interaction", without(&|m| m.interaction = None)),
        ("opening", without(&|m| m.story = Some(plain.clone()))),
        ("admission", at_end(&full, true)),
    ];
    let idle: Vec<&str> = (cases.iter())
        .filter(|(_, x)| *x == want)
        .map(|(what, _)| *what)
        .collect();
    assert!(idle.is_empty(), "no effect: {idle:?}");
}

/// Observed sentences all admitted, sampled ones only the last.
fn policy() -> StoryAdmission {
    let a = Admission::new(vec![
        (Mode::Observed, Admit::All),
        (Mode::Statistical, Admit::Last(1)),
    ])
    .unwrap();
    StoryAdmission {
        story_read: Some(a.clone()),
        memory: Some(a),
    }
}

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|x| x.to_bits()).collect()
}

fn origin(r: &mut Rng) -> Option<Mode> {
    match r.below(8) {
        0 => None,
        1..=4 => Some(Mode::Observed),
        _ => Some(Mode::Statistical),
    }
}

fn reached(all: &Reached, want: &[&'static str]) {
    for w in want {
        assert!(
            all.get(w).copied().unwrap_or(0) >= 5,
            "{w} hardly reached: {all:?}"
        );
    }
}

type Story = StorySession<Arc<Model>>;

fn story(m: &Arc<Model>, path: ReadPath, admit: bool) -> Story {
    let limits = StoryLimits { max_tokens: LIMIT };
    let s = StorySession::on_path(m.clone(), Policy::Threshold, limits, path).unwrap();
    match admit {
        true => s.with_admission(policy()),
        false => s,
    }
}

fn push_story(s: &mut Story, (tok, origin, scored): Id) -> Result<Option<f64>, String> {
    let t = tok as usize;
    match (origin, scored) {
        (None, true) => s.push(t).map(Some),
        (None, false) => s.push_unscored(t).map(|()| None),
        (Some(o), true) => s.push_from(t, o).map(Some),
        (Some(o), false) => s.push_unscored_from(t, o).map(|()| None),
    }
    .map_err(|e| e.to_string())
}

fn same_story(s: &Story, clean: &Story, at: &str) {
    assert_eq!(s.state(), clean.state(), "{at}");
    assert_eq!(s.memory_state(), clean.memory_state(), "{at}");
    assert_eq!(
        bits(&s.readout_input()),
        bits(&clean.readout_input()),
        "{at}"
    );
    assert_eq!(
        bits(&s.next_log_probs()),
        bits(&clean.next_log_probs()),
        "{at}"
    );
}

#[test]
fn a_story_session_is_its_accepted_tokens() {
    let m = model();
    let end = m.end() as u32;
    let graph = ReadPath::Graph { max_tokens: LIMIT };
    let mut all = Reached::new();
    for seed in 0..24u64 {
        let (path, admit) = (
            if seed % 2 == 0 {
                graph
            } else {
                ReadPath::Array
            },
            seed % 4 < 2,
        );
        let mut r = Rng(1000 + seed);
        let mut s = story(&m, path, admit);
        let mut taken: Vec<Taken> = Vec::new();
        for step in 0..110 {
            let at = format!("seed {seed} step {step}");
            let mut count = |w| *all.entry(w).or_default() += 1;
            let mut check = r.one_in(5);
            match r.below(40) {
                0 if taken.len() > 8 => {
                    s.reset().unwrap();
                    taken.clear();
                    count("reset");
                    check = true;
                }
                1..=4 => {
                    s.next_log_probs();
                    s.inspect();
                    count("read");
                }
                k => {
                    let tok = match k {
                        5..=7 => end + 1 + r.below(3) as u32,
                        8..=15 => end,
                        _ => r.below(end as usize) as u32,
                    };
                    let t = (tok, origin(&mut r), r.one_in(2));
                    let why = match t {
                        (t, _, _) if t > end => Some("outside the vocabulary"),
                        (_, None, _) if admit => Some("no origin"),
                        _ if taken.len() == LIMIT => Some("full"),
                        _ => None,
                    };
                    let got = push_story(&mut s, t);
                    assert_eq!(got.is_ok(), why.is_none(), "{at}: {t:?} {got:?}");
                    count(why.unwrap_or("accepted"));
                    match why {
                        None => taken.push((t.0, t.1, got.unwrap())),
                        Some(_) => check = true,
                    }
                }
            }
            if check {
                let mut clean = story(&m, path, admit);
                for &(tok, origin, _) in &taken {
                    push_story(&mut clean, (tok, origin, false)).unwrap();
                }
                same_story(&s, &clean, &at);
                let values: Vec<_> = taken.iter().map(|t| t.2).collect();
                assert_eq!(s.history(), values, "{at}");
            }
        }
        let mut each = story(&m, path, admit);
        for &(tok, origin, value) in &taken {
            let lp = each.next_log_probs()[tok as usize];
            assert!(value.is_none_or(|x| x.to_bits() == lp.to_bits()));
            push_story(&mut each, (tok, origin, false)).unwrap();
        }
    }
    reached(
        &all,
        &[
            "accepted",
            "reset",
            "read",
            "outside the vocabulary",
            "no origin",
            "full",
        ],
    );
}

type Composed = ComposedSession<Arc<Model>>;

fn composition(m: &Model) -> Composition {
    let words: Vec<(Vec<u16>, f64)> = (["ab", "abc", "ba", "cab", "bb"].iter())
        .map(|w| (w.bytes().map(|b| (b - b'a') as u16).collect(), 1.0))
        .collect();
    let cfg = ComposeConfig {
        end: m.end() as u32,
        unk: Some(3),
        stages: vec![],
        spell: Some(SpellStageConfig {
            symbols: vec!['a', 'b', 'c', '?'],
            fallback: 3,
            params: SpellParams {
                lam: 0.9,
                half: 1e9,
                beta: 5.0,
                max_len: 3,
            },
            max_words: None,
        }),
        top: vec![],
    };
    let data = ComposeData {
        char_ngram: Some(Arc::new(CharNgram::count(&words, 3, 5).unwrap())),
        ..Default::default()
    };
    Composition::new(cfg, data, m.v1()).unwrap()
}

fn composed(m: &Arc<Model>, c: &Composition, admit: bool) -> Composed {
    let s = c.session(m.clone(), Policy::Threshold, LIMIT).unwrap();
    match admit {
        true => s.with_admission(policy()).unwrap(),
        false => s,
    }
}

fn push_composed(s: &mut Composed, (tok, origin, scored): Id) -> Result<Option<f64>, String> {
    match (origin, scored) {
        (None, true) => s.push(tok).map(Some),
        (None, false) => s.push_unscored(tok).map(|()| None),
        (Some(o), true) => s.push_from(tok, o).map(Some),
        (Some(o), false) => s.push_unscored_from(tok, o).map(|()| None),
    }
}

fn same_composed(s: &mut Composed, clean: &mut Composed, at: &str) {
    assert!(!s.broken(), "{at}");
    assert_eq!(
        (s.pushed(), s.document().len(), s.spelling()),
        (clean.pushed(), clean.document().len(), clean.spelling()),
        "{at}"
    );
    assert_eq!(s.words().unwrap(), clean.words().unwrap(), "{at}");
    let spelt = |s: &Composed| s.remembered().unwrap();
    assert_eq!(spelt(s), spelt(clean), "{at}");
    same_story(s.base(), clean.base(), at);
    let (a, b) = (s.next_log_probs().unwrap(), clean.next_log_probs().unwrap());
    assert_eq!(bits(&a), bits(&b), "{at}");
    // no stage stands between the base and the open vocabulary here
    let (a, b) = (s.base_log_probs().unwrap(), clean.base().next_log_probs());
    assert_eq!(bits(&a), bits(&b), "{at}");
}

#[test]
fn a_composed_session_is_its_accepted_ids() {
    let m = model();
    let c = composition(&m);
    let v = c.vocab().unwrap().clone();
    let (base, spell, eow, char0) = (v.base as u32, v.spell_id(), v.eow_id(), v.first_char_id());
    let is_char = |t: u32| v.char_symbol(t).is_some();
    let mut all = Reached::new();
    for seed in 0..24u64 {
        let admit = seed % 2 == 0;
        let mut r = Rng(2000 + seed);
        let mut s = composed(&m, &c, admit);
        let mut taken: Vec<Taken> = Vec::new();
        // the rules, kept apart from the session: the spelled word's length so far, if in one
        let mut word: Option<usize> = None;
        let mut region = None;
        for step in 0..110 {
            let at = format!("seed {seed} step {step}");
            let mut count = |w| *all.entry(w).or_default() += 1;
            let mut check = r.one_in(5);
            match r.below(40) {
                0..=2 => {
                    s.next_log_probs().unwrap();
                    count("read");
                }
                3..=5 => match region.take() {
                    None => {
                        region = Some(s.document().graph_mut().open_region(REGION).unwrap());
                    }
                    Some(g) => {
                        s.document().graph_mut().discard_region(&g).unwrap();
                    }
                },
                k => {
                    let tok = match (k, word) {
                        // around the open vocabulary's own ids, valid here or not
                        (6..=11, _) => base - 2 + r.below(v.len() + 5 - base as usize) as u32,
                        (_, None) if k < 16 => spell,
                        (_, None) if k < 20 => m.end() as u32,
                        (_, None) => r.below(base as usize) as u32,
                        (_, Some(n)) if k < if n > 0 { 22 } else { 16 } => eow,
                        (_, Some(_)) => char0 + r.below(4) as u32,
                    };
                    let t = (tok, origin(&mut r), r.one_in(2));
                    let to_base = match word {
                        None => tok < base,
                        Some(_) => tok == eow,
                    };
                    let why = match word {
                        _ if t.1.is_none() && admit => Some("no origin"),
                        _ if taken.len() == LIMIT => Some("full"),
                        _ if tok as usize >= v.len() => Some("outside the vocabulary"),
                        None if tok >= base && tok != spell => Some("only inside a word"),
                        Some(0) if tok == eow => Some("an empty word"),
                        Some(_) if tok != eow && !is_char(tok) => Some("only outside a word"),
                        // a word reaches the graph as it is spelled, so its ids too wait for the region
                        _ if (to_base || tok == spell || word.is_some()) && region.is_some() => {
                            Some("region open")
                        }
                        _ => None,
                    };
                    let got = push_composed(&mut s, t);
                    assert_eq!(got.is_ok(), why.is_none(), "{at}: {t:?} {word:?} {got:?}");
                    count(why.unwrap_or("accepted"));
                    if why.is_some() {
                        check = true;
                    } else {
                        taken.push((t.0, t.1, got.unwrap()));
                        word = match word {
                            None => (tok == spell).then_some(0),
                            Some(_) if tok == eow => {
                                count("word ended");
                                None
                            }
                            Some(n) => {
                                if n >= 3 {
                                    count("past the longest word");
                                }
                                Some(n + 1)
                            }
                        };
                    }
                }
            }
            if check {
                if region.is_some() {
                    count("compared with a region open");
                }
                let mut clean = composed(&m, &c, admit);
                for &(tok, origin, _) in &taken {
                    push_composed(&mut clean, (tok, origin, false)).unwrap();
                }
                same_composed(&mut s, &mut clean, &at);
            }
        }
        let mut each = composed(&m, &c, admit);
        for &(tok, origin, value) in &taken {
            let lp = each.next_log_probs().unwrap()[tok as usize];
            assert!(value.is_none_or(|x| x.to_bits() == lp.to_bits()));
            push_composed(&mut each, (tok, origin, false)).unwrap();
        }
    }
    reached(
        &all,
        &[
            "accepted",
            "read",
            "no origin",
            "full",
            "outside the vocabulary",
            "only inside a word",
            "only outside a word",
            "an empty word",
            "region open",
            "word ended",
            "past the longest word",
            "compared with a region open",
        ],
    );
}
