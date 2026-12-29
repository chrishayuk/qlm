//! Token edits through the one generic entry point (ComposedSession::apply_graph_edit, GraphEditRequest::TokenSet):
//! a completed sentence's Token takes another word, logged and marked as every graph edit is, the session's cached
//! distributions dropped; refused, typed, with nothing changed, on the open sentence, END, the spelled-word stand-in,
//! a token outside the vocabulary, a Token that mentions a quantity, and a node that is not a Token.
use super::*;
use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest};
use qlm_block::compose::graph_edit::{keys, GraphEdit, NODE_MARK, RECORD_KEY};
use qlm_block::compose::reconstruct::Epoch;
use qlm_block::state::NodeId;

type Session = ComposedSession<Arc<Model>>;

/// A completed sentence then an open one, read before each word and not after the last.
const DONE: [&str; 7] = ["question", ":", "3", "and", "4", "?", "END"];
const OPEN: [&str; 2] = ["answer", ":"];

fn pushed() -> Session {
    let mut s = pair(0.0).0;
    let end = model().end() as u32;
    for w in DONE.iter().chain(&OPEN) {
        s.next_log_probs().unwrap();
        let t = if *w == "END" { end } else { id(w) };
        s.push_unscored(t).unwrap();
    }
    s
}

/// The Token node of word `i` of [`DONE`] followed by [`OPEN`].
fn token_node(s: &Session, i: usize) -> NodeId {
    s.document().graph().token_nodes()[i]
}

fn set(node: NodeId, token: u32) -> GraphEditRequest {
    GraphEditRequest::TokenSet { node, token }
}

/// Everything a refused edit leaves unchanged: the graph's size and edges, its Tokens' words, the distribution (every
/// bit), the record and the edit log.
fn snapshot(s: &mut Session) -> (usize, Vec<usize>, Vec<Option<i64>>, Vec<u64>, String) {
    // read first: the read of the position writes to the graph once
    let p = s
        .next_log_probs()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect();
    let (len, edges, words) = {
        let g = s.document().graph();
        let edges = (0..g.len())
            .map(|n| g.outgoing(n).as_slice().len())
            .collect();
        let words = g.token_nodes().iter().map(|&n| g.token(n)).collect();
        (g.len(), edges, words)
    };
    (len, edges, words, p, s.record().to_string())
}

#[test]
fn a_token_edit_is_refused_typed_with_nothing_changed() {
    let mut s = pushed();
    let end = model().end() as u32;
    let before = snapshot(&mut s);
    let (question, three, end_node, answer) = (
        token_node(&s, 0),
        token_node(&s, 2),
        token_node(&s, 6),
        token_node(&s, 7),
    );
    let mention = s.mentions()[0].node;
    let refusals = [
        (
            set(answer, id("and")),
            GraphEditError::OpenSentence { node: answer },
        ),
        (set(end_node, id("and")), GraphEditError::End),
        (set(question, end), GraphEditError::End),
        (
            set(question, end + 7),
            GraphEditError::OutsideVocabulary { token: end + 7 },
        ),
        (
            set(question, UNK),
            GraphEditError::SpelledWord { token: UNK },
        ),
        (
            set(three, id("and")),
            GraphEditError::MentionsQuantity { node: three },
        ),
        (set(mention, id("and")), GraphEditError::NotAToken(mention)),
    ];
    for (edit, expected) in refusals {
        assert_eq!(
            s.apply_graph_edit(edit.clone()),
            Err(expected.clone()),
            "{edit:?}"
        );
        assert!(!expected.to_string().is_empty());
        assert_eq!(snapshot(&mut s), before, "{edit:?} changed nothing");
    }
    assert!(s.graph_edits().is_empty());
    // the snapshots read the current word start: every Token is held until the next word
    match s.apply_graph_edit(set(question, id("and"))) {
        Err(GraphEditError::Held { node, .. }) => assert_eq!(node, question),
        other => panic!("not held: {other:?}"),
    }
    assert_eq!(snapshot(&mut s), before);
}

#[test]
fn a_token_edit_is_logged_marked_and_changes_the_tokens_word() {
    let mut s = pushed();
    let question = token_node(&s, 0);
    s.apply_graph_edit(set(question, id("and"))).unwrap();
    assert_eq!(s.document().graph().token(question), Some(id("and") as i64));
    // the node's token rows are the new word's: those of the node pushed with "and" (word 3)
    {
        let g = s.document().graph();
        let and_node = token_node(&s, 3);
        for name in [qlm_block::token_graph::KEY, qlm_block::token_graph::VALUE] {
            let t = g.types.get(name).unwrap();
            assert_eq!(g.dense(question, t), g.dense(and_node, t), "{name}");
        }
    }
    let expected = GraphEdit::TokenSet {
        node: question,
        old: id("question"),
        new: id("and"),
    };
    assert_eq!(s.graph_edits(), std::slice::from_ref(&expected));
    let logged = &s.record()[RECORD_KEY];
    assert_eq!(logged[0], expected.to_json());
    assert_eq!(logged[0][keys::KIND], keys::TOKEN_SET);
    let g = s.document().graph();
    assert!(
        g.attr(question, g.types.get(NODE_MARK).unwrap()).is_some(),
        "the edited Token is marked"
    );
    drop(g);
    // an edited session makes no fitting rows (its distributions are not the text's)
    let cfg = qlm_block::compose::InvokeRowsConfig {
        top_k: 3,
        every: false,
        positions: qlm_block::compose::RowPositions::All,
        classes: None,
        evidence: None,
    };
    assert!(s.invoke_rows(&[id("7")], &cfg).is_err());
}

/// A read holds every Token (H1, #191 review): an edit after the current word start was read, or while an offer is
/// active, is refused, typed, with nothing changed, as a mention edit is; once the next word is pushed and no offer
/// is active, the same edit is accepted and the next read is computed from the edited graph (the same as a session
/// that never read before the edit).
#[test]
fn a_token_edit_is_held_by_an_open_read_until_the_next_word() {
    let mut s = pushed();
    let question = token_node(&s, 0);
    let before = snapshot(&mut s); // reads the current word start
    match s.apply_graph_edit(set(question, id("and"))) {
        Err(GraphEditError::Held { node, .. }) => assert_eq!(node, question),
        other => panic!("not held: {other:?}"),
    }
    assert_eq!(snapshot(&mut s), before, "the held edit changed nothing");
    // the next word: the read is no longer open
    let mut fresh = pushed();
    for t in [&mut s, &mut fresh] {
        t.push_unscored(id("and")).unwrap();
    }
    for t in [&mut s, &mut fresh] {
        t.apply_graph_edit(set(question, id("and"))).unwrap();
    }
    let bits = |p: Vec<f64>| p.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(s.next_log_probs().unwrap()),
        bits(fresh.next_log_probs().unwrap())
    );
}

/// An edit and its inverse leave the graph's words, edges and the next read as an unedited session's (the log holds
/// both).
#[test]
fn a_token_edit_and_its_inverse_restore_the_distribution() {
    let mut s = pushed();
    let mut unedited = pushed();
    let question = token_node(&s, 0);
    s.apply_graph_edit(set(question, id("and"))).unwrap();
    // the Token's id was taken in epoch 0 (an authoritative node: it resolves to the same Token)
    s.apply_graph_edit(set(question, id("question")).at(Epoch(0)))
        .unwrap();
    let (mut a, mut b) = (snapshot(&mut s), snapshot(&mut unedited));
    // the record differs only by the two logged edits
    (a.4, b.4) = (String::new(), String::new());
    assert_eq!(a, b);
    assert_eq!(s.graph_edits().len(), 2);
}

/// Every type a numeric session's graph holds (mentions, Results, the read's rows, the cycle's types) is authoritative
/// or derived: none keeps hidden authority.
#[test]
fn every_type_on_a_numeric_graph_is_authoritative_or_derived() {
    use qlm_block::compose::reconstruct::category;
    let mut s = pushed();
    s.next_log_probs().unwrap();
    let declared = s.derived_types();
    let g = s.document().graph();
    let unclassified: Vec<String> = (0..g.types.len())
        .map(|t| g.types.name(t as _).to_string())
        .filter(|n| category(n, &declared).is_none())
        .collect();
    assert_eq!(unclassified, Vec::<String>::new());
}

/// Whether the computation reads derive at every word start is committed (fitting rows set it for their
/// transitions): a session that made fitting rows is still its own reconstruction.
#[test]
fn fitting_rows_commit_their_setting_and_reconstruct() {
    use qlm_block::compose::reconstruct::Transition;
    let mut s = pushed();
    let cfg = qlm_block::compose::InvokeRowsConfig {
        top_k: 3,
        every: true,
        positions: qlm_block::compose::RowPositions::All,
        classes: None,
        evidence: None,
    };
    s.invoke_rows(&[id("7")], &cfg).unwrap();
    let settings: Vec<bool> = (s.transitions())
        .filter_map(|t| match t {
            Transition::DeriveEvery(b) => Some(*b),
            _ => None,
        })
        .collect();
    assert_eq!(settings, vec![true, false]);
    assert_eq!(s.replay_difference(), Ok(None));
}

/// What the session emitted (the values said) is history: a Token edit keeps it as it was.
#[test]
fn a_token_edit_keeps_the_values_said() {
    let mut s = pushed();
    let question = token_node(&s, 0);
    s.push_unscored(id("and")).unwrap();
    let said: Vec<String> = s.traces().iter().map(|t| t.value.clone()).collect();
    s.apply_graph_edit(set(question, id("and"))).unwrap();
    let after: Vec<String> = s.traces().iter().map(|t| t.value.clone()).collect();
    assert_eq!(after, said);
}

/// An earlier mention edit whose mention the Token edit unmakes (the question's "?" taken away: its numbers are no
/// longer a question's mentions) is refused, typed (TargetGone, naming the mention by its logical key and the
/// transition), with nothing changed: the edit cannot be reconstructed without dropping the earlier one.
#[test]
fn a_token_edit_that_unmakes_an_edited_mention_is_refused_as_target_gone() {
    use qlm_block::compose::reconstruct::ReconstructError;
    let mut s = pushed();
    let mention = s.mentions()[0].node;
    s.apply_graph_edit(GraphEditRequest::MentionValue {
        mention,
        value: qlm_alu::Value::int(5),
    })
    .unwrap();
    s.push_unscored(id("and")).unwrap();
    // (not read here: a read's open offer would hold every Token)
    let state = |s: &Session| {
        let g = s.document().graph();
        let words: Vec<_> = g.token_nodes().iter().map(|&n| g.token(n)).collect();
        (
            g.len(),
            words,
            s.record().to_string(),
            s.transitions().count(),
        )
    };
    let before = state(&s);
    let transitions = s.transitions().count();
    let mark = token_node(&s, DONE.iter().position(|w| *w == "?").unwrap());
    let e = s
        .apply_graph_edit(set(mark, id("and")).at(s.epoch()))
        .unwrap_err();
    match e {
        GraphEditError::Reconstruct(ReconstructError::TargetGone { at, key }) => {
            assert!(at < transitions, "names a committed transition ({at})");
            assert_eq!(key, "mention 0 of Token 2");
        }
        other => panic!("expected TargetGone, got {other:?}"),
    }
    assert_eq!(state(&s), before, "nothing changed");
    assert_eq!(s.epoch(), Epoch(0), "no reconstruction was adopted");
}

/// A mention edit that fails after it was applied (its marking, refused by an injected fault) is rolled back with
/// its request: refused, typed, with nothing changed (the mention's value, the graph, the record, the log), the
/// session goes on, and the same edit is accepted afterwards.
#[test]
fn a_graph_edit_that_fails_after_writing_is_rolled_back() {
    use qlm_block::compose::edit_route::EditRouteError;
    let mut s = pushed();
    let mention = s.mentions()[0].node;
    let state = |s: &Session| {
        let g = s.document().graph();
        let edges: Vec<usize> = (0..g.len())
            .map(|n| g.outgoing(n).as_slice().len())
            .collect();
        (
            g.len(),
            edges,
            s.record().to_string(),
            s.transitions().count(),
        )
    };
    let before = state(&s);
    let value = s.mentions()[0].value.clone();
    s.inject_mark_fault();
    let edit = GraphEditRequest::MentionValue {
        mention,
        value: qlm_alu::Value::int(5),
    };
    let e = s.apply_graph_edit(edit.clone()).unwrap_err();
    assert!(
        matches!(e, GraphEditError::Route(EditRouteError::NotMarked { .. })),
        "{e:?}"
    );
    assert!(!s.broken(), "rolled back, not ended");
    assert_eq!(state(&s), before, "nothing changed");
    assert_eq!(s.mentions()[0].value, value);
    assert_eq!(
        s.epoch(),
        Epoch(0),
        "the same epoch: every id still names its node"
    );
    s.apply_graph_edit(edit).unwrap();
    assert_eq!(s.mentions()[0].value, Some(qlm_alu::Value::int(5)));
}

/// An authoritative fact written on a Token outside the logged route (a test-only write: outside this crate's tests
/// the graph is written only by the engine) is never taken as the session's: the replay check reports the difference
/// and the next rebuild refuses it, with nothing changed. A Token's word has no such write: the graph sets it once. An unlogged intervention cannot become authoritative.
#[test]
fn a_fact_written_outside_the_logged_route_is_refused_on_the_next_rebuild() {
    use qlm_block::compose::reconstruct::ReconstructError;
    let mut s = pushed();
    let colon = token_node(&s, 1);
    {
        let mut g = s.document().graph_mut();
        let committed = g.types.id(qlm_block::quantity::graph::names::COMMITTED);
        g.set_attr(colon, committed, qlm_alu::Value::Bool(true))
            .unwrap();
    }
    assert!(
        s.replay_difference().unwrap().is_some(),
        "the replay (from the log) differs from the live graph"
    );
    let transitions = s.transitions().count();
    let question = token_node(&s, 0);
    let e = s
        .apply_graph_edit(set(question, id("and")).at(s.epoch()))
        .unwrap_err();
    assert!(
        matches!(
            e,
            GraphEditError::Reconstruct(ReconstructError::AuthoritativeStateDiffers { .. })
        ),
        "{e:?}"
    );
    assert_eq!(s.transitions().count(), transitions, "nothing committed");
    assert_eq!(s.epoch(), Epoch(0), "no reconstruction adopted");
}

#[test]
fn historical_evidence_is_unchanged_after_an_edit() {
    let m = model();
    let composition = Composition::new(config(&m, vec![]), data(&m, false), m.v1()).unwrap();
    let session = || {
        composition
            .session(m.clone(), Policy::Threshold, 64)
            .unwrap()
    };
    // the edited session and its unedited control
    let mut s = session();
    let mut control = session();
    for w in DONE.iter().chain(&OPEN) {
        let tok = if *w == "END" { m.end() as u32 } else { id(w) };
        for run in [&mut s, &mut control] {
            run.push_unscored(tok).unwrap();
        }
    }
    let p = DONE.len() + OPEN.len();
    let count = s.transitions().count();
    let mut stream = session();
    let mut ordinary = session();
    for w in DONE.iter().chain(&OPEN) {
        let tok = if *w == "END" { m.end() as u32 } else { id(w) };
        let expected = ordinary.evidence(ordinary.pushed()).unwrap();
        let (lp, e) = stream.next_with_evidence().unwrap();
        assert_eq!(e, expected);
        assert_eq!(lp, ordinary.next_log_probs().unwrap());
        assert!(matches!(
            stream.next_with_evidence(),
            Err(EvidenceRefusal::AlreadyRead)
        ));
        assert_eq!(stream.transitions().count(), ordinary.transitions().count());
        assert_eq!(
            stream.push(tok).unwrap().to_bits(),
            ordinary.push(tok).unwrap().to_bits()
        );
        assert_eq!(stream.evidence(e.position).unwrap(), e);
    }
    let before = s.evidence(p).unwrap();
    assert_eq!(s.transitions().count(), count);
    assert_eq!(before.covered.len() + before.refused.len(), 15);
    assert!(matches!(
        s.evidence(p + 1),
        Err(EvidenceRefusal::Position { .. })
    ));
    let primary = |e: &PositionEvidence| {
        e.reads
            .iter()
            .find(|r| r.source == ReadSource::Primary)
            .expect("the primary read's evidence")
            .clone()
    };
    // a retrieved value that is not its terms' sum is refused, naming the column
    let mut corrupt = primary(&before);
    corrupt.check().unwrap();
    corrupt.retrieved[0] = f64::from_bits(corrupt.retrieved[0].to_bits() ^ 1);
    assert!(matches!(
        corrupt.check(),
        Err(EvidenceRefusal::Sum {
            source: ReadSource::Primary,
            column: 0
        })
    ));
    for run in [&mut s, &mut control] {
        run.push_unscored(id("answer")).unwrap();
    }
    let node = token_node(&s, 0);
    s.apply_graph_edit(set(node, id("and"))).unwrap();
    let record = s.record();
    assert_eq!(before, s.evidence(p).unwrap());
    let after = s.evidence(p + 1).unwrap();
    let (lp, live) = s.next_with_evidence().unwrap();
    assert_eq!(after, live);
    assert_eq!(live.epoch, 1);
    // against the unedited control: the evidence carries the edited word at its Token, and nothing else differs. The
    // primary read addresses the open sentence only, so its candidates, values and retrieved row are the control's,
    // bit for bit (a node id belongs to its epoch, so each candidate is read as its Token's position), as is the
    // distribution
    let plain = control.evidence(p + 1).unwrap();
    let words = |e: &PositionEvidence| e.tokens.iter().map(|&(_, w)| w).collect::<Vec<_>>();
    let (edited, unedited) = (words(&after), words(&plain));
    assert_ne!(edited, unedited);
    assert_eq!((edited[0], unedited[0]), (id("and"), id("question")));
    assert_eq!(edited[1..], unedited[1..]);
    let (a, b) = (primary(&after), primary(&plain));
    let read = |s: &Session, r: &ReadEvidence| {
        let tokens = s.document().graph().token_nodes().to_vec();
        let at = |n| {
            tokens
                .iter()
                .position(|&t| t == n)
                .expect("a primary candidate is a Token")
        };
        let candidates: Vec<_> = r
            .candidates
            .iter()
            .map(|c| (at(c.node), c.token, c.value.clone()))
            .collect();
        (
            candidates,
            r.terms.clone(),
            r.retrieved.clone(),
            r.contribution.clone(),
        )
    };
    assert_eq!(read(&s, &a), read(&control, &b));
    let unedited_lp = control.next_log_probs().unwrap();
    assert_eq!(
        lp.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        unedited_lp.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(s.record(), record);
    assert_eq!(s.replay_difference().unwrap(), None);
}

/// The committed-state refusal contract, kept with a direct regression test now that the numeric read commits
/// nothing (deferred commitment). A Result marked committed (as a fixture writes it: one the said 7 holds) is
/// authoritative: a reconstruction that does not keep it as it is is refused, typed, naming the Result, and the
/// session is left as it was. The edit here is of the question's first word, which supplies no operand: the
/// refusal is not causal rederivation; the replay has no transition that reproduces the commitment, so it would
/// lose it. Without the mark the same edit is accepted (the held Results are derived state, regenerated by the
/// replay). Causal rederivation through an edited operand is `graph_edit::
/// a_token_edit_that_changes_held_results_operands_rederives_them`.
#[test]
fn a_token_edit_that_would_change_a_committed_result_is_refused_with_nothing_changed() {
    use qlm_block::compose::reconstruct::ReconstructError;
    use qlm_block::quantity::graph::QuantityTypes;
    let said = || {
        let mut s = pushed();
        s.next_log_probs().unwrap();
        s.push(id("7")).unwrap();
        s
    };
    let commit = |s: &Session| {
        let mut g = s.document().graph_mut();
        let t = QuantityTypes::lookup(&g).unwrap();
        let token = *g.token_nodes().last().unwrap();
        let r = g.edges(token, t.expresses)[0].dst;
        g.set_attr(r, t.committed, qlm_alu::Value::Bool(true))
            .unwrap();
    };
    let (mut s, mut twin) = (said(), said());
    commit(&s);
    commit(&twin);
    // no read before the edit: the read of the current word start would hold every Token
    let state = |s: &Session| {
        let g = s.document().graph();
        (s.record().to_string(), s.transitions().count(), g.len())
    };
    let before = state(&s);
    let first = token_node(&s, 0);
    assert!(
        s.mentions().iter().all(|m| m.token != first),
        "the edited word supplies no operand"
    );
    let e = s
        .apply_graph_edit(set(token_node(&s, 0), id("and")))
        .unwrap_err();
    assert!(
        matches!(
            &e,
            GraphEditError::Reconstruct(ReconstructError::AuthoritativeStateDiffers { key, .. })
                if key.starts_with("Result")
        ),
        "{e:?}"
    );
    assert_eq!(state(&s), before, "nothing changed");
    assert_eq!(
        snapshot(&mut s),
        snapshot(&mut twin),
        "the session is its untouched twin"
    );
    // the same edit without the commitment: the held Results are derived, and the edit is accepted
    let mut held = said();
    held.apply_graph_edit(set(token_node(&held, 0), id("and")))
        .unwrap();
}
