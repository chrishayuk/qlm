//! The origins of a story's tokens (engine requirement 14):
//! - origins are recorded on the graph's nodes, and a continued prompt is not an observed sentence;
//! - an origin changes no prediction, and a token with origin Intervention is refused with nothing changed;
//! - on the graph path the story's counts are an index of its Token nodes.

use qlm_block::bench_data;
use qlm_block::state::Mode;
use qlm_block::*;
use Mode::{Observed, Statistical};

const LIMITS: StoryLimits = StoryLimits { max_tokens: 400 };

fn model() -> Model {
    bench_data::model(bench_data::Sizes::SMALL, false, 21)
}

/// Sentences (END last) of few words, with their origins; one sentence is END alone.
fn story(m: &Model) -> Vec<(Vec<usize>, Mode)> {
    let modes = [
        Observed,
        Observed,
        Statistical,
        Statistical,
        Observed,
        Statistical,
        Statistical,
        Statistical,
    ];
    let mut out: Vec<(Vec<usize>, Mode)> = (modes.iter().enumerate())
        .map(|(i, &mode)| {
            let s = bench_data::sentence(4 + i % 3, 7.min(m.v), 50 + i as u64);
            let mut s: Vec<usize> = s.iter().map(|t| t % 7.min(m.v)).collect();
            s.push(m.end());
            (s, mode)
        })
        .collect();
    out[3].0 = vec![m.end()];
    out
}

fn plain(m: &Model) -> StorySession<&Model> {
    StorySession::new(m, Policy::Threshold, LIMITS).unwrap()
}

#[test]
fn origins_are_recorded_and_decide_a_mixed_sentence() {
    let m = model();
    let end = m.end();
    let mut s = plain(&m);
    // an observed sentence, then a prompt the model finished, then the current one
    for (t, o) in [
        (1, Observed),
        (2, Observed),
        (end, Observed),
        (3, Observed),
        (4, Statistical),
        (end, Observed),
        (5, Observed),
    ] {
        s.push_unscored_from(t, o).unwrap();
    }
    let tg = s.token_graph_ref().unwrap();
    let g = tg.graph();
    let g = g.borrow();
    let toks = g.token_nodes();
    let modes: Vec<Mode> = (toks.iter())
        .map(|&n| g.provenance(n).unwrap().mode)
        .collect();
    assert_eq!(modes[4], Statistical);
    assert_eq!(modes.iter().filter(|&&x| x == Observed).count(), 6);
    // Sentence nodes: the first is observed, the continued prompt is not
    let sentence = |t: usize| g.provenance(toks[t] - 1).unwrap().mode;
    assert_eq!((sentence(0), sentence(3)), (Observed, Statistical));
}

/// A Sentence node never says observed once one of its tokens was not, from the moment that token is taken; nor is
/// it called observed on the word of some of its tokens.
#[test]
fn a_sentence_node_records_the_mode_of_the_sentence_so_far() {
    let m = model();
    let end = m.end();
    let now = |s: &StorySession<&Model>| {
        let tg = s.token_graph_ref().unwrap();
        let g = tg.graph();
        let p = g.borrow().provenance(tg.sentence()).unwrap().clone();
        (p.mode, p.op)
    };
    let pushed = "story.push".to_string();
    let mut s = plain(&m);
    for _ in 0..2 {
        s.push_from(1, Observed).unwrap();
        assert_eq!(now(&s), (Observed, pushed.clone()));
        s.push_from(2, Statistical).unwrap();
        assert_eq!(now(&s), (Statistical, pushed.clone()));
        let done = s.token_graph_ref().unwrap().sentence();
        s.push_unscored_from(end, Observed).unwrap();
        let g = s.token_graph_ref().unwrap().graph();
        assert_eq!(g.borrow().provenance(done).unwrap().mode, Statistical);
        // the next sentence starts afresh, and so does the next story
        assert_eq!(now(&s).0, Observed);
        s.push_from(3, Observed).unwrap();
        assert_eq!(now(&s), (Observed, pushed.clone()));
        s.reset().unwrap();
    }
    let mut s = plain(&m);
    s.push(1).unwrap();
    s.push_from(2, Observed).unwrap();
    assert_eq!(now(&s), (Observed, "block.sentence".into()), "no claim");
    s.push_from(3, Statistical).unwrap();
    s.push(4).unwrap();
    assert_eq!(now(&s), (Statistical, pushed), "still not observed");
}

#[test]
fn an_origin_changes_no_prediction() {
    let m = model();
    for path in [ReadPath::Array, ReadPath::Graph { max_tokens: 400 }] {
        let session = || StorySession::on_path(&m, Policy::Threshold, LIMITS, path).unwrap();
        let (mut a, mut b) = (session(), session());
        for (toks, mode) in story(&m) {
            for t in toks {
                assert_eq!(a.next_log_probs(), b.next_log_probs());
                assert_eq!(a.inspect(), b.inspect());
                assert_eq!(a.push_from(t, mode).unwrap(), b.push(t).unwrap());
            }
        }
        assert_eq!(a.state(), b.state());
    }
}

/// An intervention is not a token origin: a story token pushed with origin Intervention is refused, unchanged.
#[test]
fn a_token_with_origin_intervention_is_refused_and_changes_nothing() {
    let m = model();
    let mut s = plain(&m);
    s.push_from(1, Observed).unwrap();
    let before = s.next_log_probs();
    for e in [
        s.push_from(2, Mode::Intervention).unwrap_err(),
        s.push_unscored_from(2, Mode::Intervention).unwrap_err(),
    ] {
        assert!(
            e.to_string()
                .contains(qlm_block::token_graph::NOT_A_TOKEN_ORIGIN),
            "{e}"
        );
    }
    assert_eq!((s.state().tokens(), s.history().len()), (1, 1));
    assert_eq!(s.next_log_probs(), before);
}

#[test]
fn a_session_records_what_produced_its_results() {
    let m = model();
    let r = plain(&m).record();
    assert_eq!(r["model_id"], serde_json::json!(m.id));
    assert!(r.get("admission").is_none());
    assert!(r["derivation"].is_null() && r["engine_revision"].is_string());
    assert_eq!(r["routes"], "model");
    let matched = Policy::Matched(m.relevance.clone());
    let given = StorySession::new(&m, matched, StoryLimits { max_tokens: 8 }).unwrap();
    assert_eq!(given.record()["routes"], "untracked");
}

/// On the graph path what a story keeps beside its graph is an index of it: after every push (and a reset, and
/// a refused token) the counts rebuilt from the Token nodes equal the session's ([`StorySession::check_indexes`]).
#[test]
fn a_storys_counts_are_indexes_of_its_graph() {
    let m = model();
    let story = story(&m);
    let path = ReadPath::Graph { max_tokens: 400 };
    let mut s = StorySession::on_path(&m, Policy::Threshold, LIMITS, path).unwrap();
    s.check_indexes().unwrap();
    for _ in 0..2 {
        for (toks, mode) in &story {
            for &t in toks {
                s.push_unscored_from(t, *mode).unwrap();
                s.check_indexes().unwrap_or_else(|e| panic!("{e}"));
            }
        }
        assert!(s.push_unscored_from(m.end() + 1, Mode::Observed).is_err());
        s.check_indexes().unwrap();
        s.reset().unwrap();
        s.check_indexes().unwrap();
    }
}
