//! [`super::write_segment`]: a closed segment's mentions are one checked list, whose budgets are counted where each
//! edge lands (a mentions edge on its anchor Token, identity edges on the new mention), all or nothing.
use super::*;
use qlm_wgraph::{Mode, Predict, Provenance, StateBudgets};

fn prov() -> Provenance {
    Provenance {
        mode: Mode::Supplied,
        by: None,
        op: "test".into(),
    }
}

/// A graph with two Tokens and three Results, under `max_edges` per node.
fn graph(max_edges: usize) -> (Graph, Vec<NodeId>, Vec<NodeId>) {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 32,
        max_edges,
        max_dense_values: 0,
    });
    g.add(1);
    g.add(2);
    let tokens = g.token_nodes().to_vec();
    let results = (0..3)
        .map(|_| g.add_node(NodeKind::Result, prov()).unwrap())
        .collect();
    (g, tokens, results)
}

fn mention(anchor: NodeId, held: &[(NodeId, f64)]) -> MentionWrite<'_> {
    MentionWrite {
        value: Value::int(7),
        word: false,
        skip: false,
        offset: 0,
        anchor,
        held,
    }
}

fn write(
    g: &mut Graph,
    segment: &[MentionWrite],
    last: NodeId,
) -> Result<Vec<NodeId>, WriteRefusal> {
    let (qt, mt, seg) = (
        QuantityTypes::intern(g),
        MentionTypes::intern(g),
        g.types.id(SEGMENT),
    );
    write_segment(g, (&qt, &mt, seg), segment, last, Value::int(1))
}

#[test]
fn an_anchor_with_room_for_its_mentions_edge_is_written_whatever_the_mentions_identity_set() {
    // the anchor Token has room for exactly one more edge; the mention's three identity edges land on the new node
    let (mut g, tk, rs) = graph(3);
    let held: Vec<(NodeId, f64)> = rs.iter().map(|&r| (r, 1.0)).collect();
    let mt = MentionTypes::intern(&mut g);
    for _ in 0..2 {
        let n = g.add_node(NodeKind::Quantity, prov()).unwrap();
        g.add_edge(tk[0], mt.mentions, n, 1.0).unwrap();
    }
    let written = write(&mut g, &[mention(tk[0], &held)], tk[1]).unwrap();
    let [m] = written[..] else {
        panic!("one mention")
    };
    assert_eq!(g.edges(tk[0], mt.mentions).len(), 3);
    assert_eq!(crate::cycle::identity::targets(&g, m), rs);
}

#[test]
fn an_anchor_without_room_is_refused_by_the_budget_and_nothing_is_written() {
    let (mut g, tk, rs) = graph(2);
    let held = [(rs[0], 1.0)];
    let mt = MentionTypes::intern(&mut g);
    for _ in 0..2 {
        let n = g.add_node(NodeKind::Quantity, prov()).unwrap();
        g.add_edge(tk[0], mt.mentions, n, 1.0).unwrap();
    }
    let (len, seg) = (g.len(), g.types.id(SEGMENT));
    assert_eq!(
        write(&mut g, &[mention(tk[0], &held)], tk[1]),
        Err(WriteRefusal::Budget("max_edges"))
    );
    assert_eq!(g.len(), len);
    assert_eq!(g.edges(tk[0], mt.mentions).len(), 2);
    assert_eq!(g.attr(tk[1], seg), None, "the segment is not marked");
}

#[test]
fn an_identity_set_larger_than_a_node_may_hold_is_refused_and_nothing_is_written() {
    let (mut g, tk, rs) = graph(2);
    let held: Vec<(NodeId, f64)> = rs.iter().map(|&r| (r, 1.0)).collect();
    let len = g.len();
    assert_eq!(
        write(&mut g, &[mention(tk[0], &held)], tk[1]),
        Err(WriteRefusal::Budget("max_edges"))
    );
    assert_eq!(g.len(), len);
}

#[test]
fn two_mentions_on_one_anchor_count_two_edges_there() {
    let (mut g, tk, _) = graph(1);
    let len = g.len();
    assert_eq!(
        write(&mut g, &[mention(tk[0], &[]), mention(tk[0], &[])], tk[1]),
        Err(WriteRefusal::Budget("max_edges"))
    );
    assert_eq!(g.len(), len);
    let (mut g, tk, _) = graph(2);
    assert_eq!(
        write(&mut g, &[mention(tk[0], &[]), mention(tk[0], &[])], tk[1]).map(|w| w.len()),
        Ok(2)
    );
}
