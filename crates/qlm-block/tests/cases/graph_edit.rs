//! Graph edits through ComposedSession's API (the access a Python acceptance harness has): typed edits between pushes,
//! each logged in the record, checked whole before anything is written. With the text held constant they change the
//! read as the direct graph edits do (identity.rs); unused, the record is unchanged; an edited session makes no
//! fitting rows.
use super::*;
use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest as R};
use qlm_block::compose::edit_route::EditRouteError;
use qlm_block::compose::graph_edit::{
    keys, GraphEdit, MentionEditError, OpenRead, HELD_BY_OPEN_READ, NODE_MARK, PROVENANCE,
    RECORD_KEY,
};
use qlm_block::compose::{InvokeRowsConfig, RowPositions};
use qlm_block::quantity::graph::{write_result, QuantityTypes};
use qlm_block::state::NodeId;
use qlm_block::state::{Mode, NodeKind, Provenance};

type Session = ComposedSession<Arc<Model>>;

fn session() -> Session {
    pair(0.0).0
}

/// Pushes `words`, reading before each (the read of a word start is made there); the position after the last is
/// left unread.
fn push_words(s: &mut Session, words: &[&str]) {
    let end = model().end() as u32;
    for w in words {
        s.next_log_probs().unwrap();
        let t = if *w == "END" { end } else { id(w) };
        s.push_unscored(t).unwrap();
    }
}

/// The question, through the end of its sentence. A read holds the mentions it read from the moment it is made until
/// its offer expires, and the read of the current word start holds every mention until the next word
/// ([`HELD_BY_OPEN_READ`]), so [`push_words`] reads before each word and not after the last: a test edits the
/// mentions the reads wrote at a position not yet read.
const QUESTION: [&str; 7] = ["question", ":", "3", "and", "4", "?", "END"];
const ANSWER: [&str; 2] = ["answer", ":"];

/// A Result of value `v` on the session's graph (as a fixture writes one), committed or not, derived from `from`.
fn result(s: &Session, v: &str, committed: bool, from: &[NodeId]) -> NodeId {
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
        from,
        prov,
    )
    .unwrap();
    g.set_attr(r, t.committed, Value::Bool(committed)).unwrap();
    r
}

/// The question pushed with committed Results of the given values written before its mentions (as earlier Results
/// a mention can be): (the session, the Results).
fn with_earlier_results(values: &[&str]) -> (Session, Vec<NodeId>) {
    let mut s = session();
    push_words(&mut s, &QUESTION[..2]);
    let rs = values.iter().map(|v| result(&s, v, true, &[])).collect();
    push_words(&mut s, &QUESTION[2..]);
    (s, rs)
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
    b.apply_graph_edit(R::MentionValue {
        mention: three,
        value: "40".parse().unwrap(),
    })
    .unwrap();
    push_words(&mut b, &ANSWER);
    assert_eq!(
        a.document().tokens(),
        b.document().tokens(),
        "the same text"
    );
    assert_ne!(a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
    assert!(a.record().get(RECORD_KEY).is_none());
    let r = b.record();
    let edits = r[RECORD_KEY].as_array().unwrap();
    assert_eq!(edits.len(), 1);
    assert_eq!(edits[0][keys::PROVENANCE], PROVENANCE);
    assert_eq!(edits[0][keys::KIND], keys::MENTION_VALUE);
    assert_eq!(
        (edits[0][keys::OLD].as_str(), edits[0][keys::NEW].as_str()),
        (Some("3"), Some("40"))
    );
    // the provenance is on the graph too: the edited node carries the index of its edit
    {
        let g = b.document().graph();
        assert_eq!(
            g.attr(three, g.types.get(NODE_MARK).unwrap()),
            Some(&Value::int(0))
        );
        assert_eq!(
            g.attr(b.mentions()[1].node, g.types.get(NODE_MARK).unwrap()),
            None
        );
    }
    assert!(
        a.document().graph().types.get(NODE_MARK).is_none(),
        "unedited: no mark"
    );
    assert_eq!(
        b.graph_edits(),
        [GraphEdit::MentionValue {
            mention: three,
            version: b.mentions()[0].node,
            old: "3".parse().unwrap(),
            new: "40".parse().unwrap()
        }]
    );
}

#[test]
fn a_repoint_to_an_earlier_result_changes_the_operand_and_is_recorded() {
    let run = |target: Option<&str>| {
        let (mut s, rs) = with_earlier_results(&target.into_iter().collect::<Vec<_>>());
        if let Some(&r) = rs.first() {
            let m = s.mentions()[0].node;
            s.apply_graph_edit(R::MentionRepoint { mention: m, to: r })
                .unwrap();
            assert_eq!(s.mentions()[0].is, Some(r));
            assert_eq!(
                s.graph_edits(),
                [GraphEdit::Repoint {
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
    assert_eq!(rec10[RECORD_KEY][0][keys::KIND], keys::REPOINT);
}

#[test]
fn refused_edits_change_nothing() {
    let mut s = session();
    let e = s
        .apply_graph_edit(R::MentionValue {
            mention: 0,
            value: "1".parse().unwrap(),
        })
        .unwrap_err();
    assert!(e.to_string().contains("not a mention"), "{e}");
    let (mut s, rs) = with_earlier_results(&["9", "8"]);
    let (m, token) = (s.mentions()[0].node, s.mentions()[0].token);
    let n = s.document().graph().len();
    let refused = |r: Result<(), GraphEditError>, want: &str| {
        let e = r.unwrap_err().to_string();
        assert!(e.contains(want), "{want}: {e}");
    };
    // unknown nodes, wrong types, wrong values
    refused(
        s.apply_graph_edit(R::MentionValue {
            mention: n + 100,
            value: "1".parse().unwrap(),
        }),
        "no node",
    );
    refused(
        s.apply_graph_edit(R::MentionValue {
            mention: token,
            value: "1".parse().unwrap(),
        }),
        "not a mention",
    );
    refused(
        s.apply_graph_edit(R::MentionValue {
            mention: m,
            value: Value::Bool(true),
        }),
        "must be a number",
    );
    refused(
        s.apply_graph_edit(R::MentionRepoint {
            mention: m,
            to: n + 100,
        }),
        "no node",
    );
    refused(
        s.apply_graph_edit(R::MentionRepoint {
            mention: m,
            to: token,
        }),
        "not a Result",
    );
    // targets: not held (neither committed nor expressed by a saying), written after the mention, derived from the mention (a cycle)
    let loose = result(&s, "9", false, &[]);
    refused(
        s.apply_graph_edit(R::MentionRepoint {
            mention: m,
            to: loose,
        }),
        "not held",
    );
    let later = result(&s, "9", true, &[]);
    refused(
        s.apply_graph_edit(R::MentionRepoint {
            mention: m,
            to: later,
        }),
        "written after mention",
    );
    {
        let mut g = s.document().graph_mut();
        let t = QuantityTypes::lookup(&g).unwrap();
        g.add_edge(rs[1], t.derived_from, m, 1.0).unwrap();
    }
    refused(
        s.apply_graph_edit(R::MentionRepoint {
            mention: m,
            to: rs[1],
        }),
        "would make a cycle",
    );
    // The synthetic cycle witness above is itself committed. Even a
    // different target must refuse until that fixture edge is removed.
    let snapshot = s.document().graph().clone();
    assert_eq!(
        s.apply_graph_edit(R::MentionRepoint {
            mention: m,
            to: rs[0]
        }),
        Err(GraphEditError::Mention(MentionEditError::Committed {
            mention: m,
            result: rs[1]
        }))
    );
    assert_eq!(
        s.document().graph().first_difference(&snapshot, &|_| false),
        None
    );
    {
        let mut g = s.document().graph_mut();
        let t = QuantityTypes::lookup(&g).unwrap();
        assert_eq!(g.remove_edges(rs[1], t.derived_from).unwrap(), 1);
    }
    // a value edit of a mention that is a Result; then a refused re-point keeps the identity it had (atomic)
    s.apply_graph_edit(R::MentionRepoint {
        mention: m,
        to: rs[0],
    })
    .unwrap();
    refused(
        s.apply_graph_edit(R::MentionValue {
            mention: m,
            value: "1".parse().unwrap(),
        }),
        "re-point its identity",
    );
    refused(
        s.apply_graph_edit(R::MentionRepoint {
            mention: m,
            to: loose,
        }),
        "not held",
    );
    assert_eq!(s.mentions()[0].is, Some(rs[0]), "unchanged");
    // during a read or a push: the graph is borrowed
    {
        let held = s.document().shared();
        let _read = held.borrow();
        let e = s.apply_graph_edit(R::MentionRepoint {
            mention: m,
            to: rs[0],
        });
        assert_eq!(e, Err(GraphEditError::Route(EditRouteError::GraphBorrowed)));
        refused(e, "during a push or a read");
    }
    assert_eq!(s.graph_edits().len(), 1, "only the accepted edit is logged");
}

/// Everything a refused edit must leave unchanged: the graph's nodes, edges and attributes of the mentions, the
/// session's distribution (every bit), its record and its edit log.
fn snapshot(
    s: &mut Session,
) -> (
    usize,
    Vec<usize>,
    Vec<qlm_block::compose::graph_edit::MentionView>,
    Vec<u64>,
    String,
) {
    let (len, edges) = {
        let g = s.document().graph();
        let edges = (0..g.len())
            .map(|n| g.outgoing(n as NodeId).as_slice().len())
            .collect();
        (g.len(), edges)
    };
    let p = s
        .next_log_probs()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect();
    (len, edges, s.mentions(), p, s.record().to_string())
}

/// A read holds its records from the moment it is made until its offer expires (here, when the next word is pushed): an edit of a mention
/// it holds (its value, or a re-point) is refused, typed, with every part of the session unchanged; the session goes on,
/// and the same edit is accepted once the offer has expired.
#[test]
fn an_edit_of_a_mention_an_open_read_holds_is_refused_until_it_settles() {
    let (mut s, rs) = with_earlier_results(&["9"]);
    s.next_log_probs().unwrap();
    let m = s.mentions()[0].node;
    let before = snapshot(&mut s);
    let held = match s.apply_graph_edit(R::MentionValue {
        mention: m,
        value: "40".parse().unwrap(),
    }) {
        Err(GraphEditError::Mention(MentionEditError::Held(h))) => h,
        other => panic!("the read made here holds the mention: {other:?}"),
    };
    assert_eq!(held.mention, m);
    for e in [
        s.apply_graph_edit(R::MentionValue {
            mention: m,
            value: "40".parse().unwrap(),
        })
        .unwrap_err(),
        s.apply_graph_edit(R::MentionRepoint {
            mention: m,
            to: rs[0],
        })
        .unwrap_err(),
    ] {
        assert_eq!(e, GraphEditError::Mention(MentionEditError::Held(held)));
        assert!(matches!(held.by, OpenRead::Offer { .. }));
        assert!(e.to_string().contains(HELD_BY_OPEN_READ), "{e}");
    }
    assert_eq!(snapshot(&mut s), before, "a refused edit changes nothing");
    assert!(s.graph_edits().is_empty());
    // the session goes on; once the next word is pushed the offer has expired and the same edits are accepted
    s.push_unscored(id(ANSWER[0])).unwrap();
    s.apply_graph_edit(R::MentionValue {
        mention: m,
        value: "40".parse().unwrap(),
    })
    .unwrap();
    let m2 = s.mentions()[1].node;
    s.apply_graph_edit(R::MentionRepoint {
        mention: m2,
        to: rs[0],
    })
    .unwrap();
    assert_eq!(s.graph_edits().len(), 2);
    push_words(&mut s, &ANSWER[1..]);
    s.next_log_probs().unwrap();
}

#[test]
fn an_edit_past_the_budget_is_refused_and_leaves_the_mention() {
    let (mut s, rs) = with_earlier_results(&["9"]);
    let m = s.mentions()[0].node;
    {
        let mut g = s.document().graph_mut();
        let max = g.state_budgets().unwrap().max_edges;
        let rel = g.types.id("test/filler");
        while g.outgoing(m).as_slice().len() < max {
            g.add_edge(m, rel, rs[0], 1.0).unwrap();
        }
    }
    let e = s
        .apply_graph_edit(R::MentionRepoint {
            mention: m,
            to: rs[0],
        })
        .unwrap_err();
    assert!(
        matches!(&e, GraphEditError::Mention(MentionEditError::Refused(m)) if m.contains("max_edges")),
        "{e}"
    );
    assert_eq!(s.mentions()[0].is, None, "unchanged");
    assert!(s.graph_edits().is_empty());
}

/// Edited values never reach fitting rows: a session with an edit makes none.
#[test]
fn an_edited_session_makes_no_fitting_rows() {
    let cfg = InvokeRowsConfig {
        top_k: 3,
        every: false,
        positions: RowPositions::All,
        classes: None,
        evidence: None,
    };
    let ids: Vec<u32> = ANSWER.iter().map(|w| id(w)).collect();
    let mut a = session();
    push_words(&mut a, &QUESTION);
    assert!(a.invoke_rows(&ids, &cfg).is_ok(), "unedited: rows");
    let mut b = session();
    push_words(&mut b, &QUESTION);
    b.apply_graph_edit(R::MentionValue {
        mention: b.mentions()[0].node,
        value: "40".parse().unwrap(),
    })
    .unwrap();
    let e = b.invoke_rows(&ids, &cfg).unwrap_err();
    assert!(e.to_string().contains("graph edits"), "{e}");
}

/// The mention edits' records, byte for byte what `ComposedSession::set_mention_value` and `repoint_mention` wrote
/// before they moved onto `apply_graph_edit` (captured from those methods on 16 Dec 2026, on this fixture;
/// the mentions' node ids are after the lexical forms, which the graph has held since).
#[test]
fn the_mention_edits_records_are_those_of_the_methods_they_replaced() {
    const VALUE_RECORD: &str = r#"[{"kind":"mention_value","mention":28,"new":"40","old":"3","provenance":"intervention"}]"#;
    const REPOINT_RECORD: &str =
        r#"[{"from":null,"kind":"repoint","mention":29,"provenance":"intervention","to":5}]"#;
    let mut s = session();
    push_words(&mut s, &QUESTION);
    let mention = s.mentions()[0].node;
    assert_eq!(mention, 28, "the fixture's first mention");
    s.apply_graph_edit(R::MentionValue {
        mention,
        value: "40".parse().unwrap(),
    })
    .unwrap();
    let record = serde_json::to_string(&s.record()[RECORD_KEY]).unwrap();
    assert_eq!(record, VALUE_RECORD);
    let (mut s, rs) = with_earlier_results(&["10"]);
    let mention = s.mentions()[0].node;
    assert_eq!(
        (mention, rs[0]),
        (29, 5),
        "the fixture's mention and Result"
    );
    s.apply_graph_edit(R::MentionRepoint { mention, to: rs[0] })
        .unwrap();
    let record = serde_json::to_string(&s.record()[RECORD_KEY]).unwrap();
    assert_eq!(record, REPOINT_RECORD);
    // a refusal of the edit itself is the mention family's, its text unchanged
    let mut s = session();
    assert_eq!(
        s.apply_graph_edit(R::MentionValue {
            mention: 0,
            value: "1".parse().unwrap(),
        }),
        Err(GraphEditError::Mention(MentionEditError::Refused(
            "node 0 is not a mention (a Sentence)".into()
        )))
    );
}

/// The said 7 after the question: its Token, the Results it holds (each held and uncommitted), and for each the
/// operand nodes it was derived from, by value.
fn said_seven(s: &Session) -> (NodeId, Vec<(NodeId, Vec<Value>)>) {
    let g = s.document().graph();
    let t = QuantityTypes::lookup(&g).unwrap();
    let token = *g.token_nodes().last().unwrap();
    assert_eq!(g.attr(token, t.said_value), Some(&Value::int(7)));
    let held = (g.edges(token, t.expresses).iter())
        .map(|e| {
            let r = e.dst;
            assert!(qlm_block::cycle::selection::is_held(&g, r));
            assert_ne!(
                g.attr(r, t.committed),
                Some(&Value::Bool(true)),
                "held, not committed"
            );
            assert_eq!(g.attr(r, t.value), Some(&Value::int(7)));
            let ops = (g.edges(r, t.derived_from).iter())
                .map(|o| g.attr(o.dst, t.value).unwrap().clone())
                .collect();
            (r, ops)
        })
        .collect();
    (token, held)
}

/// Pushes the question (with `and` replaced by `middle`), the answer label, then says 7.
fn say_seven(middle: &str) -> Session {
    let mut s = session();
    let mut q = QUESTION;
    q[3] = middle;
    push_words(&mut s, &q);
    push_words(&mut s, &ANSWER);
    s.next_log_probs().unwrap();
    s.push(id("7")).unwrap();
    s
}

/// The history an edit leaves on the graph beside its mark: the form of `word`, retired.
fn retired_form(g: &mut qlm_block::state::Graph, word: u32) {
    use qlm_block::lexical::{row_name, FORM, FORM_STATE};
    let said = Provenance {
        mode: Mode::Observed,
        by: None,
        op: FORM.into(),
    };
    let form = g.add_node(NodeKind::Form, said).unwrap();
    g.set_model_ref(form, row_name(word)).unwrap();
    let state = g.types.id(FORM_STATE);
    g.set_attr(form, state, Value::int(1)).unwrap();
}

/// A Token edit that changes the operands of held Results rederives them (D1, deferred commitment), traced end to
/// end. A real offered value is said: 7, held as 3 + 4 and 4 + 3, neither committed. The edit makes `and` (word 3 of
/// the completed question) a `4`, so that Token now supplies an operand. The reconstruction rederives the said 7's
/// explanations from 3, 4 and 4: it is held by more Results, some derived from the new mention on the edited Token.
/// The graph (but the edit's mark, and the retired form of the word no longer said) and the next distribution equal a
/// fresh session of the edited text, bit for bit. (A numeral's own Token is not Token-edited: its mention is edited, and that edit is prospective; and what it
/// was computed from becomes history: see `a_mention_edit_makes_held_results_computed_from_it_ineligible_history`.)
#[test]
fn a_token_edit_that_changes_held_results_operands_rederives_them() {
    let mut s = say_seven("and");
    let edited = s.document().graph().token_nodes()[3];
    let (_, before) = said_seven(&s);
    assert_eq!(before.len(), 2, "7 is held twice");
    for (_, ops) in &before {
        let mut ops = ops.clone();
        ops.sort_by_key(|v| v.to_string());
        assert_eq!(ops, [Value::int(3), Value::int(4)]);
    }
    assert!(
        s.mentions().iter().all(|m| m.token != edited),
        "the edited Token supplies no operand yet"
    );
    s.apply_graph_edit(R::TokenSet {
        node: edited,
        token: id("4"),
    })
    .unwrap();
    let (_, after) = said_seven(&s);
    assert!(
        after.len() > before.len(),
        "the second 4 explains 7 too: {after:?}"
    );
    {
        let g = s.document().graph();
        let t = QuantityTypes::lookup(&g).unwrap();
        let new_mention = (s.mentions().into_iter())
            .find(|m| m.token == g.token_nodes()[3])
            .expect("the edited Token supplies an operand")
            .node;
        assert!(
            after.iter().any(|(r, _)| g
                .edges(*r, t.derived_from)
                .iter()
                .any(|e| e.dst == new_mention)),
            "a held explanation is derived from the edited Token's mention"
        );
    }
    let mut fresh = say_seven("4");
    {
        let (eg, mut fg) = (s.document().graph(), fresh.document().graph().clone());
        retired_form(&mut fg, id("and"));
        assert_eq!(eg.first_difference(&fg, &|n| n == NODE_MARK), None);
    }
    let bits = |s: &mut Session| -> Vec<u64> {
        (s.next_log_probs().unwrap().iter())
            .map(|x| x.to_bits())
            .collect()
    };
    assert_eq!(bits(&mut s), bits(&mut fresh));
}

/// The guardian's live stale-witness regression (#216, 18 Dec), permanent: a mention edit makes what was computed from
/// the old value history, never a current operand (plan #218, C6). 7 is said, held as 3 + 4 and 4 + 3. Setting the
/// mention of 3 to 4 keeps both held (they explain what was observed, and stay inspectable) but makes them ineligible.
/// The question is asked again: the new read's frame has the said 7 as its third operand, and that operand is the
/// observed 7 itself, not a stale Result whose operands now both read 4; nothing the read computes depends on either
/// stale Result. Replay reproduces the edited session.
#[test]
fn a_mention_edit_makes_held_results_computed_from_it_ineligible_history() {
    let mut s = say_seven("and");
    let (_, before) = said_seven(&s);
    assert_eq!(before.len(), 2, "7 is held twice");
    let three = s.mentions()[0].node;
    s.apply_graph_edit(R::MentionValue {
        mention: three,
        value: "4".parse().unwrap(),
    })
    .unwrap();
    {
        let g = s.document().graph();
        for (r, _) in &before {
            assert!(
                qlm_block::cycle::selection::is_held(&g, *r),
                "kept as history"
            );
            assert!(
                !qlm_block::cycle::selection::is_eligible(&g, *r).unwrap(),
                "Result {r} was computed from the old 3"
            );
        }
    }
    assert_eq!(
        s.mentions()[0].value,
        Some(Value::int(4)),
        "later reads see the edit"
    );
    push_words(&mut s, &["END", "and", "4", "?", "END", "answer", ":"]);
    s.next_log_probs().unwrap();
    let g = s.document().graph();
    let t = QuantityTypes::lookup(&g).unwrap();
    let goal = *g.nodes_of(NodeKind::Goal).last().unwrap();
    let stale: Vec<NodeId> = before.iter().map(|r| r.0).collect();
    let candidates: Vec<NodeId> = g.edges(goal, t.candidate).iter().map(|e| e.dst).collect();
    assert!(!candidates.is_empty(), "the new read made an offer");
    for &c in &candidates {
        assert!(!stale.contains(&c), "a stale Result is never an operand");
        // nothing the read computed depends on a stale Result
        let (mut seen, mut todo) = (std::collections::HashSet::new(), vec![c]);
        while let Some(x) = todo.pop() {
            assert!(
                !stale.contains(&x),
                "candidate {c} depends on stale Result {x}"
            );
            if seen.insert(x) {
                todo.extend(g.edges(x, t.derived_from).iter().map(|e| e.dst));
            }
        }
        if g.kind(c) == Some(NodeKind::Result) {
            assert!(
                qlm_block::cycle::selection::is_eligible(&g, c).unwrap(),
                "every new Result is current"
            );
        }
    }
    // the said 7 is still an operand of the new read: as the observed value (a mention), with its own value
    assert!(
        candidates
            .iter()
            .any(|&c| g.kind(c) == Some(NodeKind::Quantity)
                && g.attr(c, t.value) == Some(&Value::int(7))),
        "the observed 7 is an operand"
    );
    drop(g);
    assert_eq!(
        s.replay_difference().unwrap(),
        None,
        "replay reproduces the edited session"
    );
}

/// A mention edit that would make a committed Result stale is refused, typed, before any mutation: a committed
/// Result is authoritative. Without the commitment the same edit is accepted (the held Results become history).
#[test]
fn a_mention_edit_under_a_committed_result_is_refused_with_nothing_changed() {
    let mut s = say_seven("and");
    let (_, before) = said_seven(&s);
    {
        let mut g = s.document().graph_mut();
        let t = QuantityTypes::lookup(&g).unwrap();
        g.set_attr(before[0].0, t.committed, Value::Bool(true))
            .unwrap();
    }
    let three = s.mentions()[0].node;
    let record = s.record().to_string();
    let e = s
        .apply_graph_edit(R::MentionValue {
            mention: three,
            value: "4".parse().unwrap(),
        })
        .unwrap_err();
    assert_eq!(
        e,
        GraphEditError::Mention(MentionEditError::Committed {
            mention: three,
            result: before[0].0,
        })
    );
    assert_eq!(s.record().to_string(), record, "nothing was logged");
    assert_eq!(
        s.mentions()[0].value,
        Some(Value::int(3)),
        "nothing was written"
    );
    let mut held = say_seven("and");
    let three = held.mentions()[0].node;
    held.apply_graph_edit(R::MentionValue {
        mention: three,
        value: "4".parse().unwrap(),
    })
    .unwrap();
}

#[test]
fn graph_dependence_001_arithmetic() {
    use super::score::{compare, measure, Expect};
    let run = |which: usize, control: bool| {
        measure(|| {
            // Identical supplied Results in both graphs. Only the chosen endpoint changes.
            let (mut s, results) = with_earlier_results(&["3", "10"]);
            let mention = s.mentions()[0].node;
            let to = results[which];
            s.apply_graph_edit(R::MentionRepoint { mention, to })
                .unwrap();
            assert_eq!(s.mentions()[0].is, Some(to));
            if control {
                let order = s.document().graph().token_sequence().unwrap();
                s.apply_graph_edit(R::ControlEdge {
                    from: order[2],
                    to: order[0],
                })
                .unwrap();
            }
            push_words(&mut s, &ANSWER);
            let p = s.next_log_probs().unwrap();
            let g = s.document().graph();
            (
                vec![p],
                serde_json::json!({"supplied":results,"mention":mention,"to":to,
            "mode":g.provenance(to).unwrap().mode.name(),"work":s.step_costs().work,"control":control}),
            )
        })
    };
    let full = run(0, false);
    compare(
        "arithmetic/control",
        &[id("7")],
        &full,
        &run(0, true),
        Expect::Equal,
    );
    compare(
        "arithmetic/redirect",
        &[id("7")],
        &full,
        &run(1, false),
        Expect::Lower,
    );
}

/// The guardian's as-of regression (#216, finding 3): an edit writes a new version of the mention, so successive edits
/// 3 → 4 → 5 leave a chain of versions, each keeping the value it held. Each read computes from the version current
/// at its time, and every Result reaches exactly the value it read: the first read's from 3, the second's from 4, the
/// third's from 5. Only the newest are current; the earlier ones are held history, and none is an operand.
#[test]
fn successive_mention_edits_keep_each_version_and_each_result_reads_its_own() {
    use qlm_block::cycle::selection::is_eligible;
    let version_of = |s: &Session| s.document().graph().types.get("version_of").unwrap();
    // the Results of the newest Goal derived from a version of the first mention, with that version's value
    let read_from = |s: &Session, chain: &[NodeId]| -> Vec<(NodeId, Value)> {
        let g = s.document().graph();
        let t = QuantityTypes::lookup(&g).unwrap();
        let goal = *g.nodes_of(NodeKind::Goal).last().unwrap();
        (g.edges(goal, t.candidate).iter().map(|e| e.dst))
            .filter(|&r| g.kind(r) == Some(NodeKind::Result))
            .flat_map(|r| {
                (g.edges(r, t.derived_from).into_iter())
                    .filter(|e| chain.contains(&e.dst))
                    .map(move |e| (r, e.dst))
                    .collect::<Vec<_>>()
            })
            .map(|(r, v)| (r, g.attr(v, t.value).unwrap().clone()))
            .collect()
    };
    let edit = |s: &mut Session, v: &str| {
        let m = s.mentions()[0].node;
        s.apply_graph_edit(R::MentionValue {
            mention: m,
            value: v.parse().unwrap(),
        })
        .unwrap();
    };
    let again = ["and", "4", "?", "END", "answer", ":"];
    let mut s = say_seven("and");
    let v0 = s.mentions()[0].node;
    // the first read's offer has expired: its Results are the ones the said 7 holds
    let first: Vec<(NodeId, Value)> = {
        let g = s.document().graph();
        let t = QuantityTypes::lookup(&g).unwrap();
        (said_seven(&s).1.into_iter())
            .filter(|(r, _)| g.edges(*r, t.derived_from).iter().any(|e| e.dst == v0))
            .map(|(r, _)| (r, g.attr(v0, t.value).unwrap().clone()))
            .collect()
    };
    edit(&mut s, "4");
    let v1 = s.mentions()[0].node;
    push_words(&mut s, &["END"]);
    push_words(&mut s, &again);
    s.next_log_probs().unwrap();
    let second = read_from(&s, &[v1]);
    push_words(&mut s, &["7", "END"]);
    edit(&mut s, "5");
    let v2 = s.mentions()[0].node;
    push_words(&mut s, &again);
    s.next_log_probs().unwrap();
    let third = read_from(&s, &[v2]);
    let g = s.document().graph();
    let t = QuantityTypes::lookup(&g).unwrap();
    // the chain: each version supersedes the one before and keeps its own value
    let vo = version_of(&s);
    assert_eq!(
        g.edges(v1, vo).iter().map(|e| e.dst).collect::<Vec<_>>(),
        [v0]
    );
    assert_eq!(
        g.edges(v2, vo).iter().map(|e| e.dst).collect::<Vec<_>>(),
        [v1]
    );
    for (v, want) in [(v0, 3), (v1, 4), (v2, 5)] {
        assert_eq!(
            g.attr(v, t.value),
            Some(&Value::int(want)),
            "version {v} keeps its value"
        );
    }
    // each read's Results reach exactly the value they read
    for (stage, results, want) in [(0, &first, 3), (1, &second, 4), (2, &third, 5)] {
        assert!(
            !results.is_empty(),
            "read {stage} computed from the mention"
        );
        for (r, v) in results.iter() {
            assert_eq!(v, &Value::int(want), "read {stage}'s Result {r}");
        }
    }
    // only the newest read's Results are current
    for (r, _) in first.iter().chain(second.iter()) {
        assert_eq!(is_eligible(&g, *r), Ok(false), "Result {r} is history");
    }
    for (r, _) in third.iter() {
        assert_eq!(is_eligible(&g, *r), Ok(true), "Result {r} is current");
    }
    drop(g);
    assert_eq!(
        s.replay_difference().unwrap(),
        None,
        "replay reproduces the chain"
    );
}

/// S3 §3 (LI-9), the stale-dependency gate on a quantity mention re-pointed between Results. What was derived from
/// the mention as an observation (before it was identified) is not eligible once it is identified. What was derived
/// under its first identity pins that revision and is not eligible once it is re-pointed to another. The pins still
/// name what was read, and the history keeps the old identity.
#[test]
fn a_repoint_between_results_makes_what_was_derived_under_the_old_one_ineligible() {
    use qlm_block::cycle::identity::{history, revision, revision_candidates};
    use qlm_block::cycle::selection::{is_eligible, names::DERIVED_FROM};
    let (mut s, rs) = with_earlier_results(&["9", "8"]);
    let m = s.mentions()[0].node;
    // a Result derived from the mention while it is an observation (no identity): nothing to pin, eligible
    let observed = result(&s, "3", false, &[m]);
    assert!(is_eligible(&s.document().graph(), observed).unwrap());
    s.apply_graph_edit(R::MentionRepoint {
        mention: m,
        to: rs[0],
    })
    .unwrap();
    let first = {
        let g = s.document().graph();
        assert!(
            !is_eligible(&g, observed).unwrap(),
            "it read the mention before it was identified"
        );
        revision(&g, m).unwrap().unwrap()
    };
    // a Result computed under the first identity pins its revision, and is eligible until the next re-point
    let pinned = result(&s, "9", false, &[m]);
    {
        let g = s.document().graph();
        let from = g.types.get(DERIVED_FROM).unwrap();
        assert!(
            g.edges(pinned, from).iter().any(|e| e.dst == first),
            "it pins the revision it read"
        );
        assert!(is_eligible(&g, pinned).unwrap());
    }
    s.apply_graph_edit(R::MentionRepoint {
        mention: m,
        to: rs[1],
    })
    .unwrap();
    {
        let g = s.document().graph();
        assert!(
            !is_eligible(&g, pinned).unwrap(),
            "computed under the old referent: no stale ownership"
        );
        let chain = history(&g, m).unwrap();
        assert_eq!(chain.len(), 2);
        assert_eq!(chain[1], first);
        let old: Vec<NodeId> = (revision_candidates(&g, m, first).unwrap().iter())
            .map(|c| c.node)
            .collect();
        assert_eq!(old, [rs[0]]);
    }
    // replay equality is shown on the slot consumer (written by transitions alone): these Results are supplied by
    // the test outside the transition log, which replay does not key
}

#[test]
fn offered_identity_is_pinned_until_expiry_and_remains_readable_after_an_edit() {
    use qlm_block::cycle::{identity, selection::is_eligible};
    let (mut s, rs) = with_earlier_results(&["3", "3"]);
    let mention = s.mentions()[0].node;
    let change = |to| R::MentionRepoint { mention, to };
    s.apply_graph_edit(change(rs[0])).unwrap();
    push_words(&mut s, &ANSWER);
    s.next_log_probs().unwrap();
    let (goal, pin) = {
        let g = s.document().graph();
        let goal = s.reads().pop().unwrap().goal;
        let t = QuantityTypes::lookup(&g).unwrap();
        assert_eq!(g.edges(goal, t.candidate)[0].dst, rs[0]);
        (goal, identity::revision(&g, mention).unwrap().unwrap())
    };
    assert!(s
        .apply_graph_edit(change(rs[1]))
        .unwrap_err()
        .to_string()
        .contains(HELD_BY_OPEN_READ));
    push_words(&mut s, &["END"]);
    assert!(is_eligible(&s.document().graph(), goal).unwrap());
    s.apply_graph_edit(change(rs[1])).unwrap();
    let g = s.document().graph();
    assert!(!is_eligible(&g, goal).unwrap());
    assert!(is_eligible(&g, rs[0]).unwrap());
    assert!(is_eligible(&g, rs[1]).unwrap());
    let t = QuantityTypes::lookup(&g).unwrap();
    assert_eq!(
        g.edges(goal, t.derived_from)
            .iter()
            .map(|e| e.dst)
            .collect::<Vec<_>>(),
        [mention, pin]
    );
    // Expiry releases unselected candidates. The use is still readable
    // through the exact revision that selected the original Result.
    assert!(g.edges(goal, t.candidate).is_empty());
    assert_eq!(
        identity::revision_candidates(&g, mention, pin).unwrap()[0].node,
        rs[0]
    );
    assert_eq!(identity::candidates(&g, mention).unwrap()[0].node, rs[1]);
    let old = identity::reference::uses(&g, goal).unwrap();
    assert_eq!(old[0].revision, pin);
    assert_eq!(old[0].candidates[0].node, rs[0]);
    assert!(
        matches!(identity::reference::target(&g,pin), Err(identity::reference::Refusal::Ineligible(n)) if n==pin)
    );
    let current = identity::revision(&g, mention).unwrap().unwrap();
    assert_eq!(identity::reference::target(&g, current), Ok(rs[1]));
}

#[test]
fn two_independent_offers_share_arithmetic_but_only_one_loses_eligibility() {
    use qlm_block::cycle::selection::is_eligible;
    let run = |edit| {
        let (mut s, rs) = with_earlier_results(&["3", "9"]);
        let mention = s.mentions()[0].node;
        let repoint = |mention, to| R::MentionRepoint { mention, to };
        s.apply_graph_edit(repoint(mention, rs[0])).unwrap();
        push_words(&mut s, &ANSWER);
        s.next_log_probs().unwrap();
        let first = s.reads().pop().unwrap();
        assert_eq!(first.operands[0], rs[0]);
        push_words(&mut s, &["END"]);
        push_words(&mut s, &QUESTION);
        let other = s.mentions()[2].node;
        assert_ne!(mention, other);
        s.apply_graph_edit(repoint(other, rs[0])).unwrap();
        push_words(&mut s, &ANSWER);
        s.next_log_probs().unwrap();
        let second = s.reads().pop().unwrap();
        assert_ne!(first.goal, second.goal);
        assert_eq!(second.operands[0], rs[0]);
        push_words(&mut s, &["END"]);
        if edit {
            s.apply_graph_edit(repoint(mention, rs[1])).unwrap();
        }
        {
            let g = s.document().graph();
            assert_eq!(is_eligible(&g, first.goal).unwrap(), !edit);
            assert!(is_eligible(&g, second.goal).unwrap());
            assert!(is_eligible(&g, rs[0]).unwrap());
        }
        // The open-read guard requires expiry before an edit. Read the
        // second frame again and compare every prediction bit to the control.
        push_words(&mut s, &ANSWER);
        let bits: Vec<_> = s
            .next_log_probs()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect();
        let repeated = s.reads().pop().unwrap();
        assert_ne!(repeated.goal, second.goal);
        assert_eq!(repeated.operands, second.operands);
        bits
    };
    assert_eq!(run(true), run(false));
}

/// Guardian finding G-1 at e324a565: a value edit supersedes the mention, so the whole-graph operands, their ranks and
/// the state features read the current versions only. The superseded version keeps its value and its Results as
/// history, and an unedited session is as it was.
#[test]
fn a_superseded_mention_is_history_and_never_a_whole_graph_operand() {
    use qlm_block::invoke::{operands, state_features};
    let read = |s: &Session| {
        let g = s.document().graph();
        let t = QuantityTypes::lookup(&g).unwrap();
        let ops = operands(&g, &t, &|_| vec![]).unwrap();
        (ops, state_features(&g, &t).unwrap())
    };
    let mut s = say_seven("and");
    let (before, features) = read(&s);
    let old = s.mentions()[0].node;
    assert!(before.iter().any(|o| o.node == old), "current: an operand");
    let held = said_seven(&s).1;
    s.apply_graph_edit(R::MentionValue {
        mention: old,
        value: Value::int(4),
    })
    .unwrap();
    let new = s.mentions()[0].node;
    let (after, edited) = read(&s);
    let quantities = |ops: &[qlm_block::invoke::Operand]| {
        (ops.iter())
            .filter(|o| o.feats[0] == "kind:quantity")
            .map(|o| (o.node, o.feats[1].clone()))
            .collect::<Vec<_>>()
    };
    let nodes: Vec<NodeId> = quantities(&after).iter().map(|q| q.0).collect();
    assert!(!nodes.contains(&old), "superseded: {after:?}");
    assert!(nodes.contains(&new), "its new version: {after:?}");
    // as many quantities as before the edit, ranked without a gap
    assert_eq!(nodes.len(), quantities(&before).len());
    for (rank, (_, feature)) in quantities(&after).iter().enumerate() {
        assert_eq!(feature, &format!("rank:{rank}"));
    }
    assert_eq!(edited[0], features[0], "the count of quantities");
    {
        let g = s.document().graph();
        let t = QuantityTypes::lookup(&g).unwrap();
        assert_eq!(g.attr(old, t.value), Some(&Value::int(3)));
        for (r, _) in &held {
            assert_eq!(g.attr(*r, t.value), Some(&Value::int(7)), "history");
        }
    }
    assert_eq!(s.replay_difference().unwrap(), None);
    // the control: no edit, the same operands, ranks and features
    assert_eq!(read(&say_seven("and")), (before, features));
}

/// A Token's `mentions` edge that names a mention something has superseded (an edit re-points the Token in the same
/// list, so only a damaged graph has one) refuses the numeric read: history is never read as the current mention.
#[test]
fn a_token_that_names_a_superseded_mention_refuses_the_frame_read() {
    use qlm_block::compose::HISTORY_REFUSED;
    use qlm_block::cycle::{apply_writes, GraphWrite, Place};
    use qlm_block::slots::{supersede, NotCurrentCause};
    let damaged = |supersedes: bool| {
        let mut s = session();
        push_words(&mut s, &QUESTION);
        push_words(&mut s, &ANSWER);
        let old = s.mentions()[0].node;
        {
            let mut g = s.document().graph_mut();
            let mut writes = vec![GraphWrite::Node {
                kind: NodeKind::Quantity,
                provenance: g.provenance(old).unwrap().clone(),
            }];
            if supersedes {
                writes.push(supersede(Place::Node(old), Place::New(0)));
            }
            apply_writes(&mut g, None, &writes).unwrap();
        }
        (old, s.next_log_probs().map(|_| ()))
    };
    let (old, read) = damaged(true);
    let e = read.expect_err("a superseded mention");
    let cause = NotCurrentCause::Superseded;
    assert_eq!(e, format!("{HISTORY_REFUSED}: mention {old} is {cause}"));
    // the control: the same node without the `version_of` edge is no part of the mention's chain
    assert_eq!(damaged(false).1, Ok(()));
}

// The identity and downstream commitment are supplied in this fixture.
// Only the mutation under test is an ordinary session transition.
#[test]
fn committed_reference_uses_protect_the_numeric_mention() {
    use qlm_block::cycle::{apply_writes, identity::reference, selection};
    for which in 0..3 {
        for committed in [false, true] {
            let (mut s, rs) = with_earlier_results(&["3", "3", "4"]);
            let mention = s.mentions()[0].node;
            let edit = |to| R::MentionRepoint { mention, to };
            s.apply_graph_edit(edit(rs[0])).unwrap();
            let pin = qlm_block::cycle::identity::revision(&s.document().graph(), mention)
                .unwrap()
                .unwrap();
            let operand = result(&s, "3", false, &[mention, rs[0]]);
            assert_eq!(
                reference::uses(&s.document().graph(), operand).unwrap()[0].revision,
                pin
            );
            let product = result(&s, "6", false, &[operand]);
            if committed {
                let mut g = s.document().graph_mut();
                let goal = g
                    .add_node(
                        NodeKind::Goal,
                        Provenance {
                            mode: Mode::Supplied,
                            op: "test".into(),
                            by: None,
                        },
                    )
                    .unwrap();
                let writes = selection::commit(&g, goal, product);
                apply_writes(&mut g, None, &writes).unwrap();
            }
            let before = s.document().graph().clone();
            let log = s.record().to_string();
            let emitted = s.transitions().count();
            let changed = s.apply_graph_edit(edit(rs[which]));
            let g = s.document().graph();
            if committed {
                assert!(
                    matches!(changed,Err(GraphEditError::Mention(MentionEditError::Committed{mention:n,..})) if n==mention),
                    "{changed:?}"
                );
                assert_eq!(g.first_difference(&before, &|_| false), None);
                assert_eq!(s.record().to_string(), log);
                assert_eq!(s.transitions().count(), emitted);
                assert_eq!(reference::target(&g, pin), Ok(rs[0]));
            } else {
                changed.unwrap();
                assert!(reference::target(&g, pin).is_err());
            }
            for node in [operand, product] {
                assert_eq!(selection::is_eligible(&g, node), Ok(committed));
            }
            let types = QuantityTypes::lookup(&g).unwrap();
            let visible = qlm_block::invoke::operands(&g, &types, &|_| vec![]).unwrap();
            for node in [operand, product] {
                assert_eq!(visible.iter().any(|v| v.node == node), committed);
            }
            drop(g);
            if committed {
                let peer = s.mentions()[1].node;
                for to in [rs[0], rs[which]] {
                    s.apply_graph_edit(R::MentionRepoint { mention: peer, to })
                        .unwrap();
                    assert_eq!(reference::target(&s.document().graph(), pin), Ok(rs[0]));
                }
            }
        }
    }
}

/// Supply the continuation in two modes. The greedy decoder does not
/// choose this word. Neither arm injects a graph operand or a binding.
#[test]
fn ordinary_result_use_reconstructs_from_the_session_log() {
    use qlm_block::compose::reconstruct::{ReadKind, Transition};
    use qlm_block::cycle::identity::reference;
    // Transport just this fixture's public inputs across process boundaries.
    // No node IDs, reference fields, graph, candidate sets or scores.
    const INPUT: &str = "QLM_TEST_ORDINARY_USE_INPUT";
    let inputs = |s: &Session| {
        s.transitions()
            .map(|t| match t {
                Transition::Read(ReadKind::Next) => None,
                Transition::Push { id, origin, .. } => Some((
                    *id,
                    match origin {
                        None => 0,
                        Some(Mode::Observed) => 1,
                        Some(Mode::Statistical) => 2,
                        _ => panic!("{t:?}"),
                    },
                )),
                _ => panic!("{t:?}"),
            })
            .collect::<Vec<_>>()
    };
    let inspect = |s: &mut Session, produced: bool| {
        let row = s.next_log_probs().unwrap();
        let mut reads = s.reads();
        let read = reads.pop().unwrap();
        let earlier = reads
            .into_iter()
            .rev()
            .find(|r| !r.said.is_empty())
            .unwrap();
        let uses = {
            let g = s.document().graph();
            let pins = reference::uses(&g, read.goal).unwrap();
            if produced {
                assert_eq!(pins.len(), 1);
                let u = &pins[0];
                let endpoint = reference::target(&g, u.revision).unwrap();
                assert_eq!(u.owner, s.mentions()[2].node);
                assert_eq!(g.kind(endpoint), Some(NodeKind::Result));
                assert_eq!(read.operands[2], endpoint);
                let t = QuantityTypes::lookup(&g).unwrap();
                assert_eq!(g.attr(endpoint, t.value), Some(&Value::int(4)));
                assert_ne!(earlier.goal, read.goal);
                assert!(earlier.results.iter().any(|&(n, _)| n == endpoint));
                // The second goal offers a new computation whose first
                // operand is exactly the first goal's retained result.
                assert!(read.results.iter().any(|&(n, _)| !earlier
                    .results
                    .iter()
                    .any(|&(old, _)| old == n)
                    && g.edges(n, t.derived_from)
                        .first()
                        .is_some_and(|e| e.dst == endpoint)));
            } else {
                assert!(pins.is_empty());
                assert_eq!(read.operands[2], s.mentions()[2].node);
            }
            pins
        };
        assert_eq!(s.replay_difference().unwrap(), None);
        assert!(
            s.unclassified_types().is_empty(),
            "{:?}",
            s.unclassified_types()
        );
        let bits = row.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        format!("observed {uses:?} {read:?} {bits:?}")
    };
    if let Ok(encoded) = std::env::var(INPUT) {
        let mut s = session();
        let mut produced = false;
        let saved: Vec<Option<(u32, u8)>> = serde_json::from_str(&encoded).unwrap();
        for step in &saved {
            match *step {
                None => {
                    s.next_log_probs().unwrap();
                }
                Some((id, 0)) => {
                    s.push_unscored(id).unwrap();
                }
                Some((id, 1)) => {
                    s.push_unscored_from(id, Mode::Observed).unwrap();
                }
                Some((id, 2)) => {
                    produced = true;
                    s.push_unscored_from(id, Mode::Statistical).unwrap();
                }
                _ => panic!(),
            }
        }
        assert_eq!(inputs(&s), saved);
        println!("{}", inspect(&mut s, produced));
        return;
    }
    for produced in [false, true] {
        let mut s = session();
        push_words(
            &mut s,
            &["question", ":", "7", "and", "3", "?", "END", "answer", ":"],
        );
        s.next_log_probs().unwrap();
        s.push_unscored_from(
            id("4"),
            if produced {
                Mode::Statistical
            } else {
                Mode::Observed
            },
        )
        .unwrap();
        push_words(&mut s, &["END", "and", "3", "?", "END", "answer", ":"]);
        let saved = serde_json::to_string(&inputs(&s)).unwrap();
        let expected = inspect(&mut s, produced);
        for _ in 0..2 {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "graph_edit::ordinary_result_use_reconstructs_from_the_session_log",
                    "--nocapture",
                ])
                .env(INPUT, &saved)
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            let output = String::from_utf8(result.stdout).unwrap();
            assert!(output.lines().any(|x| x.ends_with(&expected)), "{output}");
        }
    }
}
