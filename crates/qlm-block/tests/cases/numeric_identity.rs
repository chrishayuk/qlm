//! T3: quantities are written once and addressed by identity, so the graph, not the text, is what the numeric read
//! computes from. Causal tests through ComposedSession's push path: with the input text held constant, editing an
//! operand mention's value, or re-pointing a mention's identity to another Result, changes the read's offer and the
//! next distribution. Re-writing the same value changes nothing, and so does editing a mention outside the frame
//! (same node type, not an operand). Edits take effect at the next read: a word start is read once.
use super::*;
use qlm_block::compose::{MentionTypes, MENTIONS};
use qlm_block::quantity::graph::{write_result, QuantityTypes};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Mode, NodeKind, Provenance};

type Session = ComposedSession<Arc<Model>>;

fn session() -> Session {
    pair(0.0).0
}

/// Pushes the words, reading at every word start (the fixture's gate opens everywhere).
fn push_words(s: &mut Session, words: &[&str]) {
    let end = model().end() as u32;
    for w in words {
        s.next_log_probs().unwrap();
        let t = if *w == "END" { end } else { id(w) };
        s.push_unscored(t).unwrap();
    }
    s.next_log_probs().unwrap();
}

/// The mention node said by word `i` of the document.
fn mention_at(s: &Session, i: usize) -> NodeId {
    let g = s.document().graph();
    let t = MentionTypes::lookup(&g).expect("mentions written");
    let e = g.edges(g.token_nodes()[i], t.mentions);
    assert_eq!(e.len(), 1, "word {i} says one quantity");
    e[0].dst
}

/// The newest read's offer: each candidate's value and probability, in order.
fn offered(s: &Session) -> Vec<(String, f64)> {
    let g = s.document().graph();
    let t = QuantityTypes::lookup(&g).unwrap();
    let goal = *g.nodes_of(NodeKind::Goal).last().unwrap();
    let c = g.types.get("candidate").unwrap();
    (g.edges(goal, c).iter())
        .map(|e| (g.attr(e.dst, t.value).unwrap().to_string(), e.weight))
        .collect()
}

fn set_value(s: &Session, n: NodeId, v: &str) {
    let mut g = s.document().graph_mut();
    let t = QuantityTypes::lookup(&g).unwrap();
    g.set_attr(n, t.value, v.parse().unwrap()).unwrap();
}

const QUESTION: [&str; 6] = ["question", ":", "3", "and", "4", "?"];
const ANSWER: [&str; 3] = ["END", "answer", ":"];

#[test]
fn editing_an_operand_mention_changes_the_read_as_the_text_would() {
    // unedited
    let mut a = session();
    push_words(&mut a, &QUESTION);
    push_words(&mut a, &ANSWER);
    // the same text; "3" re-valued to 4 on the graph after its mention was written, before the answer's read
    let mut b = session();
    push_words(&mut b, &QUESTION);
    set_value(&b, mention_at(&b, 2), "4");
    push_words(&mut b, &ANSWER);
    // the text "4 and 4": what the edit stands for
    let mut c = session();
    push_words(&mut c, &["question", ":", "4", "and", "4", "?"]);
    push_words(&mut c, &ANSWER);
    assert_eq!(a.words(), b.words(), "the text is the same");
    assert_ne!(offered(&a), offered(&b), "the edit changes the offer");
    assert_eq!(
        offered(&b),
        offered(&c),
        "the offer is the one the edited value's text gives"
    );
    assert!(offered(&b).iter().any(|x| x.0 == "8") && !offered(&a).iter().any(|x| x.0 == "8"));
    assert_ne!(
        a.next_log_probs().unwrap(),
        b.next_log_probs().unwrap(),
        "and the prediction"
    );
    // re-writing the same value is bit-equal
    let mut d = session();
    push_words(&mut d, &QUESTION);
    set_value(&d, mention_at(&d, 2), "3");
    push_words(&mut d, &ANSWER);
    assert_eq!(offered(&a), offered(&d));
    assert_eq!(a.next_log_probs().unwrap(), d.next_log_probs().unwrap());
}

#[test]
fn editing_a_mention_outside_the_frame_changes_nothing() {
    let earlier = ["question", ":", "7", "and", "3", "?", "END"];
    let mut a = session();
    push_words(&mut a, &earlier);
    push_words(&mut a, &QUESTION);
    push_words(&mut a, &ANSWER);
    let mut b = session();
    push_words(&mut b, &earlier);
    push_words(&mut b, &QUESTION);
    // the control: a mention of the earlier question (a Quantity mention, not an operand of the last frame)
    let outside = mention_at(&b, 2);
    assert_eq!(b.document().graph().kind(outside), Some(NodeKind::Quantity));
    set_value(&b, outside, "4");
    push_words(&mut b, &ANSWER);
    assert_eq!(offered(&a), offered(&b));
    assert_eq!(a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
}

#[test]
fn re_pointing_a_mentions_identity_changes_its_operand() {
    // a mention's `is` edge to a Result makes that Result the operand; re-pointing it to another Result changes
    // the read accordingly (identity, read from the graph)
    let run = |target: Option<&str>| -> (Vec<(String, f64)>, Option<NodeId>, Vec<f64>) {
        let mut s = session();
        push_words(&mut s, &QUESTION);
        let m = mention_at(&s, 2);
        let mut node = None;
        if let Some(v) = target {
            let mut g = s.document().graph_mut();
            let t = QuantityTypes::intern(&mut g);
            let is = g.types.id(qlm_block::compose::MENTION_IS);
            let prov = Provenance {
                mode: Mode::Supplied,
                by: None,
                op: "ADD".into(),
            };
            // two Results; the mention is the one named, after first being the other (re-pointed)
            let r1 = write_result(
                &mut g,
                (t.value, t.derived_from),
                "40".parse().unwrap(),
                &[],
                prov.clone(),
            )
            .unwrap();
            let r2 = write_result(
                &mut g,
                (t.value, t.derived_from),
                v.parse().unwrap(),
                &[],
                prov,
            )
            .unwrap();
            // a mention is identified only with a committed Result (as a saying binds it)
            for r in [r1, r2] {
                g.set_attr(r, t.committed, Value::Bool(true)).unwrap();
            }
            g.add_edge(m, is, r1, 1.0).unwrap();
            g.remove_edges(m, is).unwrap();
            g.add_edge(m, is, r2, 1.0).unwrap();
            node = Some(r2);
        }
        push_words(&mut s, &ANSWER);
        let first = {
            let g = s.document().graph();
            let goal = *g.nodes_of(NodeKind::Goal).last().unwrap();
            let c = g.types.get("candidate").unwrap();
            g.edges(goal, c).first().map(|e| e.dst)
        };
        assert!(
            node.is_none() || first == node,
            "the operand is the Result the mention is"
        );
        (offered(&s), first, s.next_log_probs().unwrap())
    };
    let (plain, _, lp0) = run(None);
    let (ten, _, lp10) = run(Some("10"));
    let (twenty, _, lp20) = run(Some("20"));
    assert_ne!(plain, ten);
    assert_ne!(ten, twenty);
    assert!(ten.iter().any(|x| x.0 == "14") && twenty.iter().any(|x| x.0 == "24"));
    assert!(
        !ten.iter().any(|x| x.0 == "44"),
        "the first Result is not the operand after re-pointing"
    );
    assert_ne!(lp0, lp10);
    assert_ne!(lp10, lp20);
}

#[test]
fn a_frames_quantities_are_written_once_however_often_it_is_read() {
    let mut s = session();
    push_words(&mut s, &QUESTION);
    let count = |s: &Session| {
        let g = s.document().graph();
        let mentions = g.types.get(MENTIONS).unwrap();
        let edges: usize = g
            .token_nodes()
            .iter()
            .map(|&n| g.edges(n, mentions).len())
            .sum();
        let nodes = (g.nodes_of(NodeKind::Quantity).into_iter())
            .filter(|&n| {
                g.provenance(n)
                    .is_some_and(|p| p.op == qlm_block::quantity::graph::QuantityOp::Mention.name())
            })
            .count();
        (edges, nodes)
    };
    assert_eq!(count(&s), (2, 2), "3 and 4, once");
    // three more reads of the same frame (END, answer, :) write no more mentions
    push_words(&mut s, &ANSWER);
    assert_eq!(count(&s), (2, 2));
    // and the newest read's records are those nodes
    let g = s.document().graph();
    let goal = *g.nodes_of(NodeKind::Goal).last().unwrap();
    let c = g.types.get("candidate").unwrap();
    let first: Vec<NodeId> = g.edges(goal, c).iter().take(2).map(|e| e.dst).collect();
    drop(g);
    assert_eq!(first, vec![mention_at(&s, 2), mention_at(&s, 4)]);
}
