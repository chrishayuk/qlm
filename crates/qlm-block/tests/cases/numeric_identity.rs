//! T3: quantities are written once and addressed by identity, so the graph, not the text, is what the numeric read
//! computes from. Causal tests through ComposedSession's push path: with the input text held constant, editing an
//! operand mention's value, or re-pointing a mention's identity to another Result, changes the read's offer and the
//! next distribution. Re-writing the same value changes nothing, and so does editing a mention outside the frame
//! (same node type, not an operand). Edits take effect at the next read: a word start is read once.
use super::*;
use qlm_block::compose::author;
use qlm_block::compose::{MentionTypes, MENTIONS, SAID_AUTHOR};
use qlm_block::cycle::{apply_writes, GraphWrite, IdentityReason, Place};
use qlm_block::quantity::graph::{write_result, QuantityTypes};
use qlm_block::state::NodeId;
use qlm_block::state::{Graph, Mode, NodeKind, Provenance};

/// Sets mention `m`'s identity to `rs` (equal evidence, `reason`) through the one identity write.
fn identify(g: &mut Graph, m: NodeId, rs: &[NodeId], reason: IdentityReason) {
    let candidates = rs.iter().map(|&r| (Place::Node(r), 1.0, reason)).collect();
    let set = GraphWrite::Identity {
        mention: Place::Node(m),
        candidates,
    };
    apply_writes(g, None, &[set]).unwrap();
}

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
    let c = QuantityTypes::lookup(&g).unwrap().candidate;
    (g.edges(goal, c).iter())
        .map(|e| (g.attr(e.dst, t.value).unwrap().to_string(), e.weight))
        .collect()
}

/// Every mention node on the document's graph.
fn all_mentions(s: &Session) -> usize {
    let g = s.document().graph();
    let Some(t) = MentionTypes::lookup(&g) else {
        return 0;
    };
    g.token_nodes()
        .iter()
        .map(|&n| g.edges(n, t.mentions).len())
        .sum()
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
    assert_eq!(
        a.words().unwrap(),
        b.words().unwrap(),
        "the text is the same"
    );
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
            identify(&mut g, m, &[r1], IdentityReason::Said);
            identify(&mut g, m, &[r2], IdentityReason::Intervention);
            node = Some(r2);
        }
        push_words(&mut s, &ANSWER);
        let first = {
            let g = s.document().graph();
            let goal = *g.nodes_of(NodeKind::Goal).last().unwrap();
            let c = QuantityTypes::lookup(&g).unwrap().candidate;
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
    let c = QuantityTypes::lookup(&g).unwrap().candidate;
    let first: Vec<NodeId> = g.edges(goal, c).iter().take(2).map(|e| e.dst).collect();
    drop(g);
    assert_eq!(first, vec![mention_at(&s, 2), mention_at(&s, 4)]);
}

/// A word whose tokens close two segments (two sentence ends in one word) keeps a mark for each, so neither is
/// written again and no quantity is read twice: as a vocabulary word ("4?5!") and as a spelled word (4 ? 5 ?).
#[test]
fn two_segments_closing_in_one_word_are_each_written_once() {
    let m = model();
    let spell = m.v1() as u32;
    let (c0, eow) = (spell + 2, spell + 1);
    let question_mark = c0 + 10; // the spell symbols are the digits, then '?'
    let spelled = [spell, c0 + 4, question_mark, c0 + 5, question_mark, eow];
    for (name, word) in [
        ("vocabulary", vec![id("4?5!")]),
        ("spelled", spelled.to_vec()),
    ] {
        let mut s = session();
        let end = m.end() as u32;
        let mut ids: Vec<u32> = ["question", ":", "3", "and"].map(id).to_vec();
        ids.extend(&word);
        ids.extend(["and", "3", "?"].map(id));
        ids.extend([end, id("answer"), id(":")]);
        for &y in &ids {
            s.next_log_probs().unwrap();
            s.push_unscored(y).unwrap();
        }
        s.next_log_probs().unwrap();
        let written = all_mentions(&s);
        assert_eq!(written, 4, "{name}: 3, 4, 5 and 3, once each");
        // more reads of the same frame write nothing and read each quantity once
        for y in [id("-"), id("-")] {
            s.push_unscored(y).unwrap();
            s.next_log_probs().unwrap();
        }
        assert_eq!(all_mentions(&s), written, "{name}");
        let vals: Vec<String> = offered(&s).iter().take(4).map(|x| x.0.clone()).collect();
        assert_eq!(vals, ["3", "4", "5", "3"], "{name}: the records, once each");
    }
}

/// The mention budget: a session whose every pushed word is a number, pushed to its last id, refuses nothing, and
/// gives the distributions of a session with four times the room.
#[test]
fn mentions_fit_the_documents_budget_at_capacity() {
    let m = model();
    let mut words: Vec<&str> = vec!["question", ":"];
    while words.len() < 40 {
        words.extend(["3", "and", "4", "?"]);
    }
    words.push("?");
    let ids: Vec<u32> = words.iter().map(|w| id(w)).collect();
    let make = |max: usize| {
        let top = Composition::new(
            config(&m, vec![TopStageConfig::Numeric(numeric_cfg(0.0))]),
            data(&m, true),
            m.v1(),
        )
        .unwrap();
        top.session_with(
            m.clone(),
            Policy::Threshold,
            max,
            Some(Box::new(Flat { begun: 0 })),
        )
        .unwrap()
    };
    let (mut tight, mut roomy) = (make(ids.len()), make(4 * ids.len()));
    for (i, &y) in ids.iter().enumerate() {
        assert_eq!(
            tight.next_log_probs().unwrap(),
            roomy.next_log_probs().unwrap(),
            "position {i}"
        );
        tight.push_unscored(y).unwrap();
        roomy.push_unscored(y).unwrap();
    }
    assert_eq!(all_mentions(&tight), all_mentions(&roomy));
    assert!(all_mentions(&tight) >= 20);
}

/// A bound Result stays the operand while later offers come and expire: engine writers never expire or reject a
/// committed Result, so only a direct graph edit could make a bound operand stale.
#[test]
fn a_bound_result_stays_the_operand_through_later_offers() {
    let m = model();
    let end = m.end() as u32;
    let mut s = session();
    let observed = |s: &mut Session, w: &[&str]| {
        for x in w {
            s.next_log_probs().unwrap();
            let y = if *x == "END" { end } else { id(x) };
            s.push_unscored_from(y, Mode::Observed).unwrap();
        }
    };
    observed(
        &mut s,
        &["question", ":", "3", "and", "4", "?", "END", "answer", ":"],
    );
    s.next_log_probs().unwrap();
    s.push_unscored_from(id("7"), Mode::Statistical).unwrap();
    observed(&mut s, &["END", "and", "4", "?", "END", "answer", ":"]);
    s.next_log_probs().unwrap();
    let bound = mention_at(&s, 9);
    let operand = |s: &Session| {
        let g = s.document().graph();
        qlm_block::cycle::identity::targets(&g, mention_at(s, 9))
            .first()
            .copied()
    };
    let first = operand(&s).expect("the produced 7 is a Result");
    assert_eq!(s.document().graph().kind(first), Some(NodeKind::Result));
    // more offers: answered, expired, offered again
    observed(
        &mut s,
        &["-", "END", "and", "3", "?", "END", "answer", ":", "-"],
    );
    s.next_log_probs().unwrap();
    assert_eq!(mention_at(&s, 9), bound);
    assert_eq!(
        operand(&s),
        Some(first),
        "the same Result, after later offers expired"
    );
}

/// Malformed mentions are refused by the next read, never read as something else: a mention without an integer
/// offset, a mention whose several identities (an unresolved set, D2) do not carry its value, and two mentions of
/// one token.
#[test]
fn a_malformed_mention_is_refused() {
    let base = || {
        let mut s = session();
        push_words(&mut s, &QUESTION);
        s
    };
    let next_fails = |mut s: Session, why: &str| {
        let r = (|| -> Result<(), String> {
            for w in ANSWER {
                s.next_log_probs()?;
                let y = if w == "END" {
                    model().end() as u32
                } else {
                    id(w)
                };
                s.push_unscored(y)?;
            }
            s.next_log_probs().map(|_| ())
        })();
        let e = r.expect_err(why);
        assert!(e.contains(why), "{e}");
    };
    // no integer offset
    let s = base();
    {
        let mut g = s.document().graph_mut();
        let t = MentionTypes::lookup(&g).unwrap();
        let m = g.edges(g.token_nodes()[2], t.mentions)[0].dst;
        g.set_attr(m, t.offset, Value::Bool(true)).unwrap();
    }
    next_fails(s, "a mention without its offset");
    // several Results of other values than the mention's (a set of witnesses must carry the mention's value)
    let s = base();
    {
        let mut g = s.document().graph_mut();
        let t = MentionTypes::lookup(&g).unwrap();
        let qt = QuantityTypes::lookup(&g).unwrap();
        let m = g.edges(g.token_nodes()[2], t.mentions)[0].dst;
        let prov = Provenance {
            mode: Mode::Supplied,
            by: None,
            op: "ADD".into(),
        };
        let mut rs = Vec::new();
        for v in ["5", "6"] {
            let r = write_result(
                &mut g,
                (qt.value, qt.derived_from),
                v.parse().unwrap(),
                &[],
                prov.clone(),
            )
            .unwrap();
            // committed, so they are held: an unheld witness retires with the offer that reaches it (D2 lifetime)
            g.set_attr(r, qt.committed, Value::Bool(true)).unwrap();
            rs.push(r);
        }
        identify(&mut g, m, &rs, IdentityReason::Said);
    }
    next_fails(s, "a mention whose identities differ in value from it");
    // two mentions of one token
    let s = base();
    {
        let mut g = s.document().graph_mut();
        let t = MentionTypes::lookup(&g).unwrap();
        let tok = g.token_nodes()[2];
        let m = g.edges(tok, t.mentions)[0].dst;
        let prov = g.provenance(m).unwrap().clone();
        let qt = QuantityTypes::lookup(&g).unwrap();
        let twin = g.add_node(NodeKind::Quantity, prov).unwrap();
        for ty in [qt.value, t.offset, t.word, t.skip] {
            if let Some(v) = g.attr(m, ty).cloned() {
                g.set_attr(twin, ty, v).unwrap();
            }
        }
        g.add_edge(tok, t.mentions, twin, 1.0).unwrap();
    }
    next_fails(s, "two mentions of one token");
}

/// On the push path, a said span's author covers every word of it: a typed sign word followed by a generated number
/// ("-" then a spelled 1, saying read 1's 3 - 4) is not the session's own saying; produced whole, it is.
#[test]
fn a_typed_sign_word_and_a_generated_number_are_not_produced() {
    let m = model();
    let (end, spell) = (m.end() as u32, m.v1() as u32);
    let (c0, eow) = (spell + 2, spell + 1);
    let author_of = |sign_produced: bool| -> Option<qlm_block::state::Mode> {
        let mut s = session();
        let mut push = |y: u32, produced: bool| {
            s.next_log_probs().unwrap();
            let o = if produced {
                Mode::Statistical
            } else {
                Mode::Observed
            };
            s.push_unscored_from(y, o).unwrap();
        };
        for w in ["question", ":", "3", "and", "4", "?"] {
            push(id(w), false);
        }
        for y in [end, id("answer"), id(":")] {
            push(y, false);
        }
        push(id("-"), sign_produced);
        for y in [spell, c0 + 1, eow] {
            push(y, true);
        }
        push(end, false);
        let g = s.document().graph();
        let t = qlm_block::quantity::graph::QuantityTypes::lookup(&g).unwrap();
        let said = g.types.get(SAID_AUTHOR)?;
        let saying = (g.token_nodes().iter())
            .find(|&&n| g.attr(n, t.said_value) == Some(&"-1".parse().unwrap()))
            .copied()
            .expect("the span says -1");
        g.attr(saying, said).and_then(author::decode)
    };
    assert_eq!(author_of(false), Some(Mode::Observed), "a typed sign word");
    assert!(
        author_of(true).is_some_and(author::produced),
        "produced whole"
    );
}

/// No silent fallback when a closed segment's mentions do not fit (plan #218, DB-11): the read is refused, typed,
/// and never reads them from the text instead. The question is pushed with its last segment closed and not yet
/// written; the node budget is then set to what the graph already holds, and the read that would write the mentions
/// is refused with [`ROOM_REFUSED`].
#[test]
fn mentions_that_do_not_fit_refuse_the_read_never_fall_back_to_text() {
    use qlm_block::compose::ROOM_REFUSED;
    let mut s = session();
    for w in QUESTION {
        s.next_log_probs().unwrap();
        s.push_unscored(id(w)).unwrap();
    }
    {
        let mut g = s.document().graph_mut();
        let mut b = g.state_budgets().expect("the session sets budgets");
        b.max_nodes = g.len() - g.token_nodes().len();
        g.set_state_budgets(b);
    }
    let e = s
        .next_log_probs()
        .map(|_| ())
        .expect_err("no room for the mentions");
    assert!(e.contains(ROOM_REFUSED), "{e}");
}

/// No invented confidence (plan #218, DB-11): a saying whose every explanation has zero weight supports none of them,
/// so the read that would identify its mention is refused, typed ([`UNSUPPORTED_REFUSED`]), never given equal weights.
#[test]
fn a_saying_with_no_supported_explanation_refuses_the_read_never_uniform_weights() {
    use qlm_block::compose::UNSUPPORTED_REFUSED;
    let (_, _, m) = pair(0.0);
    let end = m.end() as u32;
    let mut ids: Vec<u32> = ["question", ":", "3", "and", "4", "?"].map(id).to_vec();
    ids.push(end);
    ids.extend(["answer", ":", "7"].map(id));
    let seven = ids.len() - 1;
    let (mut s, _) = bound_session(false);
    for (i, &y) in ids.iter().enumerate() {
        s.next_log_probs().unwrap();
        let origin = if i == seven {
            Mode::Statistical
        } else {
            Mode::Observed
        };
        s.push_unscored_from(y, origin).unwrap();
    }
    {
        let mut g = s.document().graph_mut();
        let t = QuantityTypes::lookup(&g).unwrap();
        let token = *g.token_nodes().last().unwrap();
        let held: Vec<NodeId> = g.edges(token, t.expresses).iter().map(|e| e.dst).collect();
        assert!(!held.is_empty(), "the said 7 holds its explanations");
        g.remove_edges(token, t.expresses).unwrap();
        for r in held {
            g.add_edge(token, t.expresses, r, 0.0).unwrap();
        }
    }
    let r = (|| -> Result<(), String> {
        s.next_log_probs()?;
        s.push_unscored(end)?;
        for w in ["and", "4", "?"] {
            s.next_log_probs()?;
            s.push_unscored(id(w))?;
        }
        s.next_log_probs()?;
        s.push_unscored(end)?;
        s.next_log_probs().map(|_| ())
    })();
    let e = r.expect_err("the 7's mention has no supported identity");
    assert!(e.contains(UNSUPPORTED_REFUSED), "{e}");
}

#[test]
fn changing_one_use_invalidates_its_offer_without_invalidating_shared_arithmetic() {
    use qlm_block::cycle::{identity, selection::is_eligible};
    let mut s = session();
    push_words(&mut s, &QUESTION);
    let m = mention_at(&s, 2);
    let (source, other, pin) = {
        let mut g = s.document().graph_mut();
        let t = QuantityTypes::intern(&mut g);
        let make = |g: &mut Graph| {
            let n = write_result(
                g,
                (t.value, t.derived_from),
                Value::int(3),
                &[],
                Provenance {
                    mode: Mode::Supplied,
                    by: None,
                    op: "ADD".into(),
                },
            )
            .unwrap();
            g.set_attr(n, t.committed, Value::Bool(true)).unwrap();
            n
        };
        let (source, other) = (make(&mut g), make(&mut g));
        identify(&mut g, m, &[source], IdentityReason::Said);
        (source, other, identity::revision(&g, m).unwrap().unwrap())
    };
    push_words(&mut s, &ANSWER);
    let goal = s.reads().pop().unwrap().goal;
    let mut g = s.document().graph_mut();
    let t = QuantityTypes::lookup(&g).unwrap();
    assert_eq!(g.edges(goal, t.candidate)[0].dst, source);
    assert!(is_eligible(&g, goal).unwrap());
    identify(&mut g, m, &[other], IdentityReason::Intervention);
    assert!(!is_eligible(&g, goal).unwrap());
    assert!(is_eligible(&g, source).unwrap());
    assert!(is_eligible(&g, other).unwrap());
    assert_eq!(
        g.edges(goal, t.derived_from)
            .iter()
            .map(|e| e.dst)
            .collect::<Vec<_>>(),
        [m, pin]
    );
    assert_eq!(g.edges(goal, t.candidate)[0].dst, source);
}
