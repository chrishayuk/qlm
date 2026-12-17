//! The per-read account (R-PY-3): every read that wrote a Goal is listed with its step, its operands, every Result it
//! wrote, what it committed and what was said in answer. A two-question session has the two answering reads, each
//! with its own question's operands (mid-training's audit of 16 Dec needs the operand ids of every read).
use super::*;
use qlm_block::compose::read_log::ReadView;
use qlm_block::compose::reconstruct::StampedNode;
use qlm_wgraph::NodeKind;

type Session = ComposedSession<Arc<Model>>;

fn push_words(s: &mut Session, words: &[&str]) {
    let end = model().end() as u32;
    for w in words {
        s.next_log_probs().unwrap();
        let t = if *w == "END" { end } else { id(w) };
        s.push_unscored(t).unwrap();
    }
    s.next_log_probs().unwrap();
}

/// The read whose answer was said.
fn answered(reads: &[ReadView<StampedNode>]) -> Vec<&ReadView<StampedNode>> {
    reads.iter().filter(|r| !r.said.is_empty()).collect()
}

#[test]
fn every_read_is_accounted_with_its_operands_results_and_sayings() {
    let mut s = pair(0.0).0;
    assert!(s.reads().is_empty());
    push_words(
        &mut s,
        &[
            "question", ":", "3", "and", "4", "?", "END", "answer", ":", "7",
        ],
    );
    let first_mentions: Vec<_> = s.mentions().iter().map(|m| m.node).collect();
    push_words(
        &mut s,
        &[
            "END", "question", ":", "7", "and", "3", "?", "END", "answer", ":", "4",
        ],
    );
    let second_mentions: Vec<_> = (s.mentions().iter().map(|m| m.node))
        .filter(|n| !first_mentions.contains(n))
        .collect();
    let reads = s.reads();
    let said = answered(&reads);
    assert_eq!(said.len(), 2, "two answering reads: {reads:?}");
    let g = s.document().graph();
    for (r, mentions) in said.iter().zip([&first_mentions, &second_mentions]) {
        // the operands are the question's mentions, by node id, in frame order
        assert_eq!(&r.operands[..2], &mentions[..2], "{r:?}");
        // every Result it wrote is a Result newer than its Goal, and the saying expresses some of them
        assert!(!r.results.is_empty());
        assert!(r
            .results
            .iter()
            .all(|&(n, _)| n.node > r.goal.node && g.kind(n.node) == Some(NodeKind::Result)));
        let expressed = &r.said[0].expresses;
        assert!(!expressed.is_empty());
        assert!(expressed
            .iter()
            .all(|n| r.results.iter().any(|x| x.0 == *n) || r.operands.contains(n)));
        // what it committed is among what it offered
        assert!(r
            .committed
            .iter()
            .all(|n| r.results.iter().any(|x| x.0 == *n) || r.operands.contains(n)));
    }
    assert!(said[0].step < said[1].step);
    // the typed answer words were not produced by the session: the sayings' author is not a producing mode
    assert!(said
        .iter()
        .all(|r| r.said[0].author != Some(qlm_wgraph::Mode::Statistical)));
}

#[test]
fn reading_the_accounts_changes_nothing() {
    let mut a = pair(0.0).0;
    let mut b = pair(0.0).0;
    push_words(
        &mut a,
        &["question", ":", "3", "and", "4", "?", "END", "answer", ":"],
    );
    push_words(
        &mut b,
        &["question", ":", "3", "and", "4", "?", "END", "answer", ":"],
    );
    let _ = (b.reads(), b.mentions());
    assert_eq!(a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
    assert_eq!(a.record(), b.record());
}
