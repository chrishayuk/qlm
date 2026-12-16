//! Interventions through ComposedSession's API (the access a Python acceptance harness has): typed edits between
//! pushes, each logged in the record, with the graph's refusals. With the text held constant they change the read as
//! the direct graph edits do (identity.rs); unused, the record is unchanged.
use super::*;
use qlm_block::compose::intervention::{Intervention, INTERVENTION, RECORD_KEY};
use qlm_block::quantity::graph::{write_result, QuantityTypes};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Mode, NodeKind, Provenance};

type Session = ComposedSession<Arc<Model>>;

fn session() -> Session {
    pair(0.0).0
}

fn push_words(s: &mut Session, words: &[&str]) {
    let end = model().end() as u32;
    for w in words {
        s.next_log_probs().unwrap();
        let t = if *w == "END" { end } else { id(w) };
        s.push_unscored(t).unwrap();
    }
    s.next_log_probs().unwrap();
}

const QUESTION: [&str; 6] = ["question", ":", "3", "and", "4", "?"];
const ANSWER: [&str; 3] = ["END", "answer", ":"];

/// A committed Result of value `v` on the session's graph (as a test fixture writes one).
fn committed_result(s: &Session, v: &str, committed: bool) -> NodeId {
    let mut g = s.document().graph_mut();
    let t = QuantityTypes::intern(&mut g);
    let prov = Provenance {
        mode: Mode::Supplied,
        by: None,
        op: "ADD".into(),
    };
    let r = write_result(
        &mut g,
        (t.value, t.derived_from),
        v.parse().unwrap(),
        &[],
        prov,
    )
    .unwrap();
    g.set_attr(r, t.committed, Value::Bool(committed)).unwrap();
    r
}

#[test]
fn the_mentions_are_listed_with_their_tokens_values_and_identities() {
    let mut s = session();
    assert!(s.mentions().is_empty());
    push_words(&mut s, &QUESTION);
    let m = s.mentions();
    let values: Vec<String> = m
        .iter()
        .map(|x| x.value.as_ref().unwrap().to_string())
        .collect();
    assert_eq!(values, ["3", "4"]);
    assert!(m.iter().all(|x| x.is.is_none()));
    let g = s.document().graph();
    assert_eq!(m[0].token, g.token_nodes()[2]);
    assert_eq!(g.kind(m[0].node), Some(NodeKind::Quantity));
}

#[test]
fn a_value_edit_changes_the_read_and_is_recorded() {
    let mut a = session();
    push_words(&mut a, &QUESTION);
    push_words(&mut a, &ANSWER);
    let mut b = session();
    push_words(&mut b, &QUESTION);
    let three = b.mentions()[0].node;
    b.set_mention_value(three, "40".parse().unwrap()).unwrap();
    push_words(&mut b, &ANSWER);
    assert_eq!(
        a.document().tokens(),
        b.document().tokens(),
        "the same text"
    );
    assert_ne!(a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
    // recorded, with its provenance; the unedited session's record has no such key
    assert!(a.record().get(RECORD_KEY).is_none());
    let r = b.record();
    let edits = r[RECORD_KEY].as_array().unwrap();
    assert_eq!(edits.len(), 1);
    assert_eq!(edits[0]["provenance"], INTERVENTION);
    assert_eq!(
        (edits[0]["old"].as_str(), edits[0]["new"].as_str()),
        (Some("3"), Some("40"))
    );
    assert_eq!(
        b.interventions(),
        [Intervention::MentionValue {
            mention: three,
            old: "3".parse().unwrap(),
            new: "40".parse().unwrap()
        }]
    );
}

#[test]
fn a_repoint_changes_the_operand_and_is_recorded() {
    let run = |target: Option<&str>| {
        let mut s = session();
        push_words(&mut s, &QUESTION);
        if let Some(v) = target {
            let r = committed_result(&s, v, true);
            let m = s.mentions()[0].node;
            s.repoint_mention(m, r).unwrap();
            assert_eq!(s.mentions()[0].is, Some(r));
            assert_eq!(
                s.interventions(),
                [Intervention::Repoint {
                    mention: m,
                    from: None,
                    to: r
                }]
            );
        }
        push_words(&mut s, &ANSWER);
        (s.next_log_probs().unwrap(), s.record())
    };
    let (plain, rec0) = run(None);
    let (ten, rec10) = run(Some("10"));
    assert_ne!(plain, ten);
    assert!(rec0.get(RECORD_KEY).is_none());
    assert_eq!(rec10[RECORD_KEY][0]["kind"], "repoint");
}

#[test]
fn refused_edits_change_nothing() {
    let mut s = session();
    // no mentions yet
    let e = s.set_mention_value(0, "1".parse().unwrap()).unwrap_err();
    assert!(e.contains("no mentions written yet"), "{e}");
    push_words(&mut s, &QUESTION);
    let m = s.mentions()[0].node;
    let token = s.mentions()[0].token;
    let n = s.document().graph().len();
    // unknown node
    let e = s
        .set_mention_value(n + 100, "1".parse().unwrap())
        .unwrap_err();
    assert!(e.contains("no node"), "{e}");
    // wrong type: a Token is not a mention
    let e = s
        .set_mention_value(token, "1".parse().unwrap())
        .unwrap_err();
    assert!(e.contains("not a mention"), "{e}");
    // a repoint to a node that is not a Result, or to an uncommitted Result
    let e = s.repoint_mention(m, token).unwrap_err();
    assert!(e.contains("not a Result"), "{e}");
    let loose = committed_result(&s, "9", false);
    let e = s.repoint_mention(m, loose).unwrap_err();
    assert!(e.contains("not committed"), "{e}");
    // a value edit of a mention that is a Result
    let r = committed_result(&s, "9", true);
    s.repoint_mention(m, r).unwrap();
    let e = s.set_mention_value(m, "1".parse().unwrap()).unwrap_err();
    assert!(e.contains("re-point its identity"), "{e}");
    // during a read or a push: the graph is borrowed
    {
        let held = s.document().shared();
        let _read = held.borrow();
        let e = s.repoint_mention(m, r).unwrap_err();
        assert!(e.contains("during a push or a read"), "{e}");
    }
    // only the one accepted edit is logged
    assert_eq!(s.interventions().len(), 1);
}

#[test]
fn an_edit_past_the_budget_is_refused_and_leaves_the_mention() {
    let mut s = session();
    push_words(&mut s, &QUESTION);
    let m = s.mentions()[0].node;
    let r = committed_result(&s, "9", true);
    // fill the mention's edge budget
    {
        let mut g = s.document().graph_mut();
        let max = g.state_budgets().unwrap().max_edges;
        let rel = g.types.id("test/filler");
        while g.out_edges(m).len() < max {
            g.add_edge(m, rel, r, 1.0).unwrap();
        }
    }
    let e = s.repoint_mention(m, r).unwrap_err();
    assert!(e.contains("max_edges"), "{e}");
    assert_eq!(s.mentions()[0].is, None, "unchanged");
    assert!(s.interventions().is_empty());
}
