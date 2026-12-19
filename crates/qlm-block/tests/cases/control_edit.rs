//! The control edit (GraphEditRequest::ControlEdge): an edge of a relation no read addresses, between two Token
//! nodes, through the one edit entry point. On a numeric composed session (the block, the token graph, the numeric
//! read): every later prediction is bit-identical to an unedited twin's, what the session derived (mentions, reads)
//! is unchanged, the edge is logged, marked and survives a reconstruction, and each refusal is typed with nothing
//! changed.
use super::*;
use qlm_block::compose::control_edit::{ControlEditError, CONTROL_RELATION};
use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest};
use qlm_block::compose::graph_edit::{keys, GraphEdit, NODE_MARK, RECORD_KEY};
use qlm_wgraph::basics::NodeId;

type Session = ComposedSession<Arc<Model>>;

/// A completed sentence then an open one.
const DONE: [&str; 7] = ["question", ":", "3", "and", "4", "?", "END"];
const OPEN: [&str; 2] = ["answer", ":"];
/// Words pushed after the edit, each scored on both sessions.
const AFTER: [&str; 4] = ["3", "and", "4", "?"];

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

fn token_node(s: &Session, i: usize) -> NodeId {
    s.document().graph().token_nodes()[i]
}

fn control(from: NodeId, to: NodeId) -> GraphEditRequest {
    GraphEditRequest::ControlEdge { from, to }
}

fn bits(p: Vec<f64>) -> Vec<u64> {
    p.iter().map(|x| x.to_bits()).collect()
}

/// The control edges on the session's graph.
fn control_edges(s: &Session) -> Vec<(NodeId, NodeId)> {
    let g = s.document().graph();
    let Some(rel) = g.types.get(CONTROL_RELATION) else {
        return Vec::new();
    };
    (0..g.len())
        .flat_map(|n| g.edges(n, rel).into_iter().map(move |e| (n, e.dst)))
        .collect()
}

/// What the session derived, as its record has it, without the interventions it was given.
fn derived(s: &Session) -> serde_json::Value {
    let mut r = s.record();
    r.as_object_mut().unwrap().remove(RECORD_KEY);
    r
}

#[test]
fn a_control_edge_changes_no_prediction_and_nothing_derived() {
    let (mut s, mut twin) = (pushed(), pushed());
    let (from, to) = (token_node(&s, 0), token_node(&s, 3));
    s.apply_graph_edit(control(from, to)).unwrap();
    assert_eq!(control_edges(&s), vec![(from, to)]);
    assert_eq!(
        bits(s.next_log_probs().unwrap()),
        bits(twin.next_log_probs().unwrap()),
        "the next read"
    );
    for w in AFTER {
        let (a, b) = (s.push(id(w)).unwrap(), twin.push(id(w)).unwrap());
        assert_eq!(a.to_bits(), b.to_bits(), "{w}");
        assert_eq!(
            bits(s.next_log_probs().unwrap()),
            bits(twin.next_log_probs().unwrap()),
            "after {w}"
        );
    }
    // nothing that depends on the graph changed: the mentions, the reads and the rest of the record
    assert_eq!(s.mentions(), twin.mentions());
    assert_eq!(derived(&s), derived(&twin));
}

#[test]
fn a_control_edge_is_logged_marked_and_survives_reconstruction() {
    let mut s = pushed();
    let (from, to) = (token_node(&s, 0), token_node(&s, 3));
    s.apply_graph_edit(control(from, to)).unwrap();
    let expected = GraphEdit::ControlEdge { from, to };
    assert_eq!(s.graph_edits(), std::slice::from_ref(&expected));
    let logged = &s.record()[RECORD_KEY];
    assert_eq!(logged[0], expected.to_json());
    assert_eq!(logged[0][keys::KIND], keys::CONTROL_EDGE);
    {
        let g = s.document().graph();
        let mark = g.types.get(NODE_MARK).unwrap();
        assert!(g.attr(from, mark).is_some() && g.attr(to, mark).is_some());
    }
    // a Token edit is answered by reconstruction: the logged control edge is applied again, between the same Tokens
    s.push_unscored(id("3")).unwrap();
    let question = token_node(&s, 0);
    s.apply_graph_edit(
        GraphEditRequest::TokenSet {
            node: question,
            token: id("and"),
        }
        .at(s.epoch()),
    )
    .unwrap();
    assert_eq!(
        control_edges(&s),
        vec![(token_node(&s, 0), token_node(&s, 3))]
    );
}

#[test]
fn a_control_edit_is_refused_typed_with_nothing_changed() {
    let mut s = pushed();
    let question = token_node(&s, 0);
    let mention = s.mentions()[0].node;
    let before = (
        bits(s.next_log_probs().unwrap()),
        s.document().graph().len(),
        s.record().to_string(),
    );
    let colon = token_node(&s, 1);
    let mut refusals = vec![
        (
            control(mention, question),
            ControlEditError::NotAToken(mention),
        ),
        (
            control(question, mention),
            ControlEditError::NotAToken(mention),
        ),
        (
            control(question, question),
            ControlEditError::SelfLoop(question),
        ),
    ];
    for (edit, expected) in refusals.drain(..) {
        assert_eq!(
            s.apply_graph_edit(edit.clone()),
            Err(GraphEditError::Control(expected)),
            "{edit:?}"
        );
        let after = (
            bits(s.next_log_probs().unwrap()),
            s.document().graph().len(),
            s.record().to_string(),
        );
        assert_eq!(after, before, "{edit:?} changed nothing");
    }
    assert!(control_edges(&s).is_empty() && s.graph_edits().is_empty());
    // the same edge twice: the second is refused, typed, and the first stays the only one
    s.push_unscored(id("3")).unwrap();
    s.apply_graph_edit(control(question, colon)).unwrap();
    assert_eq!(
        s.apply_graph_edit(control(question, colon)),
        Err(GraphEditError::Control(ControlEditError::Duplicate {
            from: question,
            to: colon
        }))
    );
    assert_eq!(control_edges(&s), vec![(question, colon)]);
}
