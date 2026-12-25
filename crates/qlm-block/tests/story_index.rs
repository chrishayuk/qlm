//! The story's stores are indexes of its Token nodes (StoryState as an index, 17 Dec 2026):
//! - a story whose completed sentence's word is edited on the graph reads, at every later position and bit for bit,
//!   as a fresh story pushed with the edited text: the counts, the admitted memory, the sentence terms, the open
//!   sentence's story-read candidates and the readout rows' decayed-mean sums all follow the nodes;
//! - every store stays an index of the nodes ([`StorySession::check_indexes`]) after every push and every edit;
//! - random edit sequences, each undone by its inverse, leave the story as if never edited, bit for bit.

mod common;

use common::{memory, PARAMS};
use qlm_block::bench_data::{self, lcg};
use qlm_block::compose::edit_request::GraphEditRequest;
use qlm_block::readout::rows::{ReadoutRows, RowPart, RowTable, RowTerm, Target};
use qlm_block::story::{StorySplit, TermKind};
use qlm_block::*;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Admission, Admit, Mode};
use Mode::{Observed, Statistical};

const LIMITS: StoryLimits = StoryLimits { max_tokens: 400 };
/// The words the fixture's sentences use (few, so counts and story terms act).
const WORDS: usize = 7;

type Session<'a> = ComposedSession<&'a Model>;

fn rand(n: usize, scale: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| scale * lcg(&mut s)).collect()
}

/// Readout rows with a lookup term and a term of a lookup and the decayed means of a table over the tokens at least
/// 2 back (the decayed-mean sums a Token edit must restart).
fn decay_rows(m: &Model, filter: bool) -> ReadoutRows {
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
    let decays = vec![0.7, 0.9, 0.97];
    let terms = vec![
        RowTerm {
            parts: vec![RowPart::Lookup {
                table: 0,
                offset: 1,
            }],
            w: rand(3 * v1, 0.5, 33),
            target: Target::All,
            exclude_recent: 0,
        },
        RowTerm {
            parts: vec![
                RowPart::Lookup {
                    table: 1,
                    offset: 2,
                },
                RowPart::DecayedMean {
                    table: 0,
                    min_offset: 2,
                    decays,
                    origins: filter
                        .then(|| readout::rows::OriginWeights::only(&["observed"]).unwrap()),
                },
            ],
            w: rand((2 + 3 * 3 + 1) * v1, 0.5, 35),
            target: Target::All,
            exclude_recent: 0,
        },
    ];
    let r = ReadoutRows::new(m.end(), tables, terms, v1).unwrap();
    assert!(r.has_decay());
    r
}

/// A model with a distance-aware story read over two sentences, story memory, an opening term and readout rows with
/// decayed means: every store a story keeps beside its nodes.
fn model() -> Model {
    model_with_filter(false)
}
fn model_with_filter(filter: bool) -> Model {
    let m = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let (rows, d, din, window, rank) = (m.embed.rows(), m.d(), m.first_pass_width(), 2, 2);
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
    let opening = Opening {
        weight: 0.7,
        delta: rand(m.v1(), 0.5, 10),
        source: "synthetic".into(),
    };
    m.story = Some(
        memory(m.v1(), PARAMS, 7)
            .with_opening(Some(opening))
            .unwrap(),
    );
    let rr = decay_rows(&m, filter);
    m.with_readout_rows(Some(rr)).unwrap()
}

/// Sentences of few words, END last, with their origins.
fn story(m: &Model) -> Vec<(Vec<u32>, Mode)> {
    let modes = [
        Observed,
        Observed,
        Statistical,
        Observed,
        Statistical,
        Statistical,
    ];
    (modes.iter().enumerate())
        .map(|(i, &mode)| {
            let s = bench_data::sentence(4 + i % 3, WORDS.min(m.v), 50 + i as u64);
            let mut s: Vec<u32> = s.iter().map(|&t| (t % WORDS.min(m.v)) as u32).collect();
            s.push(m.end() as u32);
            (s, mode)
        })
        .collect()
}

fn rules(r: &[(Mode, Admit)]) -> Option<Admission> {
    Some(Admission::new(r.to_vec()).unwrap())
}

/// No policy, and two admission policies (the story read and the memory admitting different sentences).
fn policies() -> Vec<Option<StoryAdmission>> {
    let prompt = || rules(&[(Observed, Admit::All)]);
    let last = |n| rules(&[(Observed, Admit::All), (Statistical, Admit::Last(n))]);
    vec![
        None,
        Some(StoryAdmission {
            story_read: last(1),
            memory: prompt(),
        }),
        Some(StoryAdmission {
            story_read: last(2),
            memory: last(1),
        }),
    ]
}

/// A session of the empty composition (the story session on the graph), made by the one construction path, so a
/// Token edit can reconstruct it.
fn session<'a>(m: &'a Model, policy: &Option<StoryAdmission>) -> Session<'a> {
    let config = qlm_block::compose::ComposeConfig {
        end: m.end() as u32,
        unk: None,
        stages: vec![],
        spell: None,
        top: vec![],
    };
    let c = Composition::new(config, Default::default(), m.v1()).unwrap();
    let s = c
        .session_with(m, Policy::Threshold, LIMITS.max_tokens, None)
        .unwrap();
    match policy {
        Some(p) => s.with_admission(p.clone()).unwrap(),
        None => s,
    }
}

/// Pushes `toks` with their origins, each read first (the reads a generation makes), checking the indexes after each.
fn push(s: &mut Session, toks: &[(u32, Mode)]) {
    for &(t, mode) in toks {
        s.next_log_probs().unwrap();
        s.push_unscored_from(t, mode).unwrap();
        s.base().check_indexes().unwrap();
    }
}

fn flat(story: &[(Vec<u32>, Mode)]) -> Vec<(u32, Mode)> {
    (story.iter())
        .flat_map(|(s, mode)| s.iter().map(move |&t| (t, *mode)))
        .collect()
}

fn bits(p: Vec<f64>) -> Vec<u64> {
    p.iter().map(|x| x.to_bits()).collect()
}

/// Everything a later read gives, bit for bit: the next distribution, the story's split of it by store, and the
/// story's and its memory's counts of tokens taken (the memory's counts discarded sentences' words, which a rebuild
/// from the nodes keeps).
fn reading(s: &mut Session) -> (Vec<u64>, StorySplit, usize, usize) {
    let p = bits(s.next_log_probs().unwrap());
    let b = s.base();
    (
        p,
        b.story_split(),
        b.state().tokens(),
        b.memory_state().tokens(),
    )
}

fn token_set(s: &mut Session, node: NodeId, token: u32) {
    // `node` is taken from the graph now: stamped with the current epoch
    let at = s.epoch();
    s.apply_graph_edit(GraphEditRequest::TokenSet { node, token }.at(at))
        .unwrap();
    s.base().check_indexes().unwrap();
}

/// The words of completed sentences (not END) among the first `pushed` tokens: what a Token edit may change.
fn editable(text: &[(u32, Mode)], pushed: usize, end: u32) -> Vec<usize> {
    let last_end = text[..pushed].iter().rposition(|&(t, _)| t == end);
    (0..last_end.unwrap_or(0))
        .filter(|&i| text[i].0 != end)
        .collect()
}

#[test]
fn an_edited_story_reads_as_a_fresh_one_on_the_edited_text() {
    let m = model();
    let end = m.end() as u32;
    let text = flat(&story(&m));
    // the edit made with the open sentence part read (3 words in), then the story continued to its end
    let open_at = text.len() - 3;
    let mut edits = 0;
    for policy in policies() {
        for at in editable(&text, open_at, end) {
            let word = (text[at].0 + 1) % WORDS as u32;
            let mut edited = session(&m, &policy);
            push(&mut edited, &text[..open_at]);
            let node = edited.document().graph().token_nodes()[at];
            // every other edit is made with the position's distribution cached: the edit must drop it
            if at % 2 == 0 {
                edited.next_log_probs().unwrap();
            }
            token_set(&mut edited, node, word);
            let mut new_text = text.clone();
            new_text[at].0 = word;
            let mut fresh = session(&m, &policy);
            push(&mut fresh, &new_text[..open_at]);
            for i in open_at..=text.len() {
                assert_eq!(
                    reading(&mut edited),
                    reading(&mut fresh),
                    "{policy:?}: word {at} edited, position {i}"
                );
                if i < text.len() {
                    push(&mut edited, &text[i..=i]);
                    push(&mut fresh, &text[i..=i]);
                }
            }
            edits += 1;
        }
    }
    assert!(edits > 30, "{edits} edits");
}

/// Random edits of completed sentences' words, then each undone in reverse order: every store stays an index of
/// the nodes throughout, and the story then reads as one never edited, bit for bit (the decayed-mean sums restarted
/// by the one fold).
#[test]
fn random_edits_and_their_inverses_leave_the_story_as_never_edited() {
    let m = model();
    let end = m.end() as u32;
    let text = flat(&story(&m));
    let mut seed = 17u64;
    let mut draw = |n: usize| ((lcg(&mut seed) + 1.0) * 0.5 * n as f64) as usize % n;
    for policy in policies() {
        for round in 0..8 {
            let pushed = text.len() - 1 - draw(4);
            let mut s = session(&m, &policy);
            push(&mut s, &text[..pushed]);
            let mut unedited = session(&m, &policy);
            push(&mut unedited, &text[..pushed]);
            let can = editable(&text, pushed, end);
            let mut undo = Vec::new();
            for _ in 0..1 + draw(5) {
                let at = can[draw(can.len())];
                let node = s.document().graph().token_nodes()[at];
                let old = s.document().graph().token(node).unwrap() as u32;
                let word = draw(WORDS) as u32;
                token_set(&mut s, node, word);
                // read between edits: the sums are brought up to the edited words, then restarted by the next
                s.next_log_probs().unwrap();
                undo.push((node, old));
            }
            for (node, old) in undo.into_iter().rev() {
                token_set(&mut s, node, old);
            }
            assert_eq!(
                reading(&mut s),
                reading(&mut unedited),
                "{policy:?} round {round}"
            );
            push(&mut s, &text[pushed..]);
            push(&mut unedited, &text[pushed..]);
            assert_eq!(
                reading(&mut s),
                reading(&mut unedited),
                "{policy:?} round {round}, continued"
            );
        }
    }
}

/// The split's identity: the block's logits plus each term's contribution, added in order, are the base logits bit
/// for bit, and the decayed-mean term is named as such.
#[test]
fn the_story_split_adds_up_to_the_base_logits() {
    let m = model();
    let mut s = session(&m, &None);
    push(&mut s, &flat(&story(&m))[..9]);
    let split = s.base().story_split();
    let mut z = split.block.clone();
    for t in &split.terms {
        for (a, b) in z.iter_mut().zip(&t.contribution) {
            *a += b;
        }
    }
    assert_eq!(bits(z), bits(split.base.clone()));
    let kinds: Vec<TermKind> = split.terms.iter().map(|t| t.kind).collect();
    assert_eq!(kinds, [TermKind::Lookup, TermKind::Decayed]);
    assert_eq!(bits(split.corrected), bits(s.next_log_probs().unwrap()));
}

#[test]
fn a_reset_graph_cannot_inherit_a_matching_length_decay_prefix() {
    let m = model();
    let start = || StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
    let score = |s: &StorySession<&Model>| {
        s.next_log_probs()
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    };
    let feed = |s: &mut StorySession<&Model>, first| {
        for t in [first, 2, 3, 4] {
            s.push_unscored_from(t, Observed).unwrap();
        }
    };
    let mut reused = start();
    feed(&mut reused, 1);
    let before = score(&reused);
    let old = reused.token_graph_ref().unwrap().graph();
    reused.reset().unwrap();
    let mut fresh = start();
    feed(&mut reused, 5);
    feed(&mut fresh, 5);
    let new = reused.token_graph_ref().unwrap().graph();
    assert_eq!(old.borrow().token_nodes(), new.borrow().token_nodes());
    assert_eq!(old.borrow().token_revision(), new.borrow().token_revision());
    assert_ne!(before, score(&fresh));
    assert_eq!(score(&reused), score(&fresh));
    assert_eq!(reused.first_store_difference(&fresh), None);
    reused.reset().unwrap();
    feed(&mut reused, 1);
    assert_eq!(score(&reused), before);
}

#[test]
fn an_origin_edit_reweights_only_filtered_decay_even_when_token_revision_stays_put() {
    for filter in [true, false] {
        let m = model_with_filter(filter);
        let fresh = |origin| {
            let mut s = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
            for t in [1, 2, 3, 4] {
                s.push_unscored_from(t, if t == 1 { origin } else { Observed })
                    .unwrap();
            }
            s
        };
        let score = |s: &StorySession<&Model>| {
            s.next_log_probs()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        };
        let s = fresh(Observed);
        let before = score(&s);
        let expected = fresh(Statistical);
        let after = score(&expected);
        assert_eq!(before != after, filter);
        let g = s.token_graph_ref().unwrap().graph();
        let first = g.borrow().token_sequence().unwrap()[0];
        let rev = g.borrow().token_revision();
        let change = |mode| {
            let mut p = g.borrow().provenance(first).unwrap().clone();
            p.mode = mode;
            g.borrow_mut().set_provenance(first, p).unwrap();
            assert_eq!(g.borrow().token_revision(), rev);
        };
        change(Statistical);
        assert_eq!(score(&s), after);
        assert_eq!(s.first_store_difference(&expected), None);
        change(Observed);
        assert_eq!(score(&s), before);
        assert_eq!(s.check_indexes(), Ok(()));
    }
}

#[path = "story_index/provenance.rs"]
mod provenance;
