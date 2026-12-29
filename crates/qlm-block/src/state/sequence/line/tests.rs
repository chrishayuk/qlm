//! The marks against the walk they stand for: after every edit, a graph with its marks and one without them must give
//! the same order or the same refusal.
use super::*;
use crate::state::{Mode, Provenance, StateBudgets, StateError, WriteWork};

const TOKENS: usize = 6;

fn node(g: &mut Graph) -> NodeId {
    let provenance = Provenance {
        mode: Mode::Observed,
        by: None,
        op: "test".into(),
    };
    g.add_node(NodeKind::Sentence, provenance).unwrap()
}

/// A document of `n` equal words in two sentences.
fn document(n: usize) -> (Graph, Vec<NodeId>, [NodeId; 2]) {
    let mut g = Graph::new();
    g.set_state_budgets(StateBudgets {
        max_nodes: 8,
        max_edges: 8,
        max_dense_values: 0,
    });
    let first = node(&mut g);
    let mut second = first;
    let mut tokens = vec![];
    for i in 0..n {
        if i == n / 2 {
            second = node(&mut g);
        }
        g.add(7);
        let t = g.current().unwrap();
        let (next, member) = (g.types.id(PRECEDES), g.types.id(IN_SENTENCE));
        g.add_edge(t, member, second, 1.).unwrap();
        if let Some(&p) = tokens.last() {
            g.add_edge(p, next, t, 1.).unwrap();
        }
        tokens.push(t);
    }
    (g, tokens, [first, second])
}

/// Every read of the order agrees with the one that has no marks.
fn agrees(g: &Graph, sentences: &[NodeId]) {
    let mut bare = g.clone();
    bare.state.line = Line::default();
    assert_eq!(g.token_sequence(), bare.token_sequence());
    assert_eq!(g.check_sentences(), bare.check_sentences());
    for &s in sentences {
        assert_eq!(g.sentence_order(s), bare.sentence_order(s));
    }
}

#[test]
fn an_appended_document_is_known_without_a_walk() {
    for n in 2..=TOKENS {
        let (g, tokens, [a, b]) = document(n);
        assert_eq!(g.known_order(), Some(&tokens[..]));
        assert_eq!(g.known_members(a), Some(&tokens[..n / 2]));
        assert_eq!(g.known_members(b), Some(&tokens[n / 2..]));
        agrees(&g, &[a, b]);
    }
}

/// The first Token has no link yet. It is known all the same, until something is linked to it.
#[test]
fn a_single_token_is_known_until_it_is_linked() {
    let (g, tokens, [_, s]) = document(1);
    assert_eq!(g.known_order(), Some(&tokens[..]));
    assert_eq!(g.known_members(s), Some(&tokens[..]));
    agrees(&g, &[s]);
    let next = g.types.get(PRECEDES).unwrap();
    for (src, dst) in [(tokens[0], tokens[0]), (tokens[0], s), (s, tokens[0])] {
        let mut linked = g.clone();
        linked.add_edge(src, next, dst, 1.).unwrap();
        assert_eq!(linked.known_order(), None);
        agrees(&linked, &[s]);
    }
}

#[test]
fn a_pending_token_is_unknown_until_it_is_linked() {
    let (mut g, tokens, [a, b]) = document(TOKENS);
    let (next, member) = (g.types.id(PRECEDES), g.types.id(IN_SENTENCE));
    g.add(7);
    let t = g.current().unwrap();
    assert_eq!(g.known_order(), None);
    assert!(!g.has_known_sentences());
    agrees(&g, &[a, b]);
    g.add_edge(tokens[TOKENS - 1], next, t, 1.).unwrap();
    assert_eq!(g.known_order().map(<[_]>::len), Some(TOKENS + 1));
    assert_eq!(g.known_members(b), None);
    g.add_edge(t, member, b, 1.).unwrap();
    assert_eq!(g.known_members(b).map(<[_]>::len), Some(TOKENS / 2 + 1));
    agrees(&g, &[a, b]);
}

/// Every single link removed, doubled or added, in turn: a gap, a branch, a second start, a loop, a second or missing
/// sentence. Undoing the edit by hand makes the order known again.
#[test]
fn every_single_edit_agrees_with_the_walk() {
    let (g, tokens, [a, b]) = document(TOKENS);
    let next = g.types.get(PRECEDES).unwrap();
    let member = g.types.get(IN_SENTENCE).unwrap();
    for &t in &tokens {
        for rel in [next, member] {
            let mut cut = g.clone();
            let old = cut.edges(t, rel);
            cut.remove_edges(t, rel).unwrap();
            agrees(&cut, &[a, b]);
            for e in &old {
                cut.add_edge(t, rel, e.dst, 1.).unwrap();
            }
            agrees(&cut, &[a, b]);
            assert_eq!(cut.known_order(), Some(&tokens[..]));
            assert!(cut.has_known_sentences());
        }
        for dst in tokens.iter().copied().chain([a, b]) {
            for rel in [next, member] {
                let mut more = g.clone();
                more.add_edge(t, rel, dst, 1.).unwrap();
                agrees(&more, &[a, b]);
                more.remove_edges(t, rel).unwrap();
                more.add_edge(t, rel, dst, 1.).unwrap();
                agrees(&more, &[a, b]);
            }
        }
    }
    for s in [a, b] {
        let mut led = g.clone();
        led.add_edge(s, next, tokens[2], 1.).unwrap();
        assert_eq!(led.known_order(), None);
        agrees(&led, &[a, b]);
    }
}

#[test]
fn equal_words_put_in_another_order_are_read_by_their_links() {
    let (mut g, mut tokens, [a, b]) = document(TOKENS);
    let next = g.types.get(PRECEDES).unwrap();
    for &t in &tokens {
        g.remove_edges(t, next).unwrap();
    }
    tokens.swap(0, 1);
    for pair in tokens.windows(2) {
        g.add_edge(pair[0], next, pair[1], 1.).unwrap();
    }
    assert_eq!(g.known_order(), None);
    assert_eq!(g.token_sequence().unwrap(), tokens);
    agrees(&g, &[a, b]);
}

#[test]
fn a_refused_transaction_leaves_the_order_as_known_as_it_was() {
    let (mut g, tokens, [a, b]) = document(TOKENS);
    let next = g.types.get(PRECEDES).unwrap();
    let before = g.state.line;
    let refused = g.try_typed(64, &mut WriteWork::default(), |mut tx| {
        tx.remove_edges(tokens[1], next)?;
        assert_eq!(tx.known_order(), None);
        Err::<(), _>(StateError::Malformed("refused"))
    });
    assert!(refused.is_err());
    assert_eq!(g.state.line, before);
    assert_eq!(g.known_order(), Some(&tokens[..]));
    agrees(&g, &[a, b]);
}

/// The type table is public. Another one gives the same ids other meanings.
#[test]
fn another_type_table_makes_the_order_unknown() {
    let (mut g, _, [a, b]) = document(TOKENS);
    let mut other = crate::state::Types::default();
    other.id(IN_SENTENCE);
    other.id(PRECEDES);
    let original = std::mem::replace(&mut g.types, other);
    assert_eq!(g.known_order(), None);
    assert!(!g.has_known_sentences());
    agrees(&g, &[a, b]);
    g.types = original;
    assert!(g.known_order().is_some());
}
