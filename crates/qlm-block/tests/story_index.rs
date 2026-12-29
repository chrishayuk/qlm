//! The story's stores are indexes of its Token nodes (StoryState as an index, 17 Dec 2026):
//! - a story whose completed sentence's word is edited on the graph reads, at every later position and bit for bit,
//!   as a fresh story pushed with the edited text: the counts follow the nodes;
//! - every store stays an index of the nodes ([`StorySession::check_indexes`]) after every push and every edit;
//! - random edit sequences, each undone by its inverse, leave the story as if never edited, bit for bit.

use qlm_block::bench_data::{self, lcg};
use qlm_block::compose::edit_request::GraphEditRequest;
use qlm_block::state::Mode;
use qlm_block::state::NodeId;
use qlm_block::*;
use Mode::{Observed, Statistical};

const LIMITS: StoryLimits = StoryLimits { max_tokens: 400 };
/// The words the fixture's sentences use (few, so counts act).
const WORDS: usize = 7;

type Session<'a> = ComposedSession<&'a Model>;

/// A small sentence model.
fn model() -> Model {
    bench_data::model(bench_data::Sizes::SMALL, false, 21)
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

/// A session of the empty composition (the story session on the graph), made by the one construction path, so a
/// Token edit can reconstruct it.
fn session(m: &Model) -> Session<'_> {
    let config = qlm_block::compose::ComposeConfig {
        end: m.end() as u32,
        unk: None,
        stages: vec![],
        spell: None,
        top: vec![],
    };
    let c = Composition::new(config, Default::default(), m.v1()).unwrap();
    c.session_with(m, Policy::Threshold, LIMITS.max_tokens, None)
        .unwrap()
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

/// Everything a later read gives, bit for bit: the next distribution, the story's count of tokens taken, and the
/// words of its Token nodes (so an edit that changed nothing does not read as the edited text: a completed
/// sentence's word moves no prediction of this within-sentence model).
fn reading(s: &mut Session) -> (Vec<u64>, usize, Vec<Option<i64>>) {
    let p = bits(s.next_log_probs().unwrap());
    let g = s.document().graph();
    let words = g.token_nodes().iter().map(|&n| g.token(n)).collect();
    (p, s.base().state().tokens(), words)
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
    // each editable word, edited to each of two other words
    for (at, shift) in editable(&text, open_at, end)
        .into_iter()
        .flat_map(|at| [(at, 1), (at, 2)])
    {
        let word = (text[at].0 + shift) % WORDS as u32;
        let mut edited = session(&m);
        push(&mut edited, &text[..open_at]);
        let node = edited.document().graph().token_nodes()[at];
        // every other edit is made with the position's distribution cached: the edit must drop it
        if at % 2 == 0 {
            edited.next_log_probs().unwrap();
        }
        token_set(&mut edited, node, word);
        let mut new_text = text.clone();
        new_text[at].0 = word;
        let mut fresh = session(&m);
        push(&mut fresh, &new_text[..open_at]);
        for i in open_at..=text.len() {
            assert_eq!(
                reading(&mut edited),
                reading(&mut fresh),
                "word {at} edited, position {i}"
            );
            if i < text.len() {
                push(&mut edited, &text[i..=i]);
                push(&mut fresh, &text[i..=i]);
            }
        }
        edits += 1;
    }
    assert!(edits > 30, "{edits} edits");
}

/// Random edits of completed sentences' words, then each undone in reverse order: every store stays an index of
/// the nodes throughout, and the story then reads as one never edited, bit for bit.
#[test]
fn random_edits_and_their_inverses_leave_the_story_as_never_edited() {
    let m = model();
    let end = m.end() as u32;
    let text = flat(&story(&m));
    let mut seed = 17u64;
    let mut draw = |n: usize| ((lcg(&mut seed) + 1.0) * 0.5 * n as f64) as usize % n;
    for round in 0..24 {
        let pushed = text.len() - 1 - draw(4);
        let mut s = session(&m);
        push(&mut s, &text[..pushed]);
        let mut unedited = session(&m);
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
        assert_eq!(reading(&mut s), reading(&mut unedited), "round {round}");
        push(&mut s, &text[pushed..]);
        push(&mut unedited, &text[pushed..]);
        assert_eq!(
            reading(&mut s),
            reading(&mut unedited),
            "round {round}, continued"
        );
    }
}
