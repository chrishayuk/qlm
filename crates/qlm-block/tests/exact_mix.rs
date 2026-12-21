//! The exact-context memory as a distribution-step operator (qlm_block::exact::ExactMixStep):
//! - its output is the memory's distribution for the context read from the graph's Token nodes (the configured
//!   prefix first, while the document is shorter than the context), mixed log-linearly into the input row:
//!   bit-identical to [`ExactMemory::dist`] and [`mix::log_linear`] applied by hand;
//! - it keeps its declared work and physical bounds;
//! - its content id covers the tables and the mixture; a bad mixture or prefix is refused.

use qlm_block::cycle::Operator;
use qlm_block::exact::{ExactConfig, ExactMemory, ExactMixConfig, ExactMixStep};
use qlm_block::mix;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, NodeKind, Predict, Provenance, StateBudgets, StateError};
use std::sync::Arc;

const V: usize = 7;

fn memory(order: usize) -> Arc<ExactMemory> {
    let stream: Vec<u32> = (0..400u32).map(|i| (i * i + i / 3) % V as u32).collect();
    let config = ExactConfig {
        order,
        discount: 0.6,
        floor: 0.5,
    };
    Arc::new(ExactMemory::build(&stream, V, config).unwrap())
}

fn params(prefix: Vec<u32>) -> ExactMixConfig {
    ExactMixConfig {
        k_base: 0.7,
        w: 0.3,
        floor: 1e-30,
        prefix,
    }
}

fn graph(words: &[u32]) -> Graph {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 64,
        max_edges: 2,
        max_dense_values: 0,
    });
    let next = g.types.id(qlm_wgraph::sequence::PRECEDES);
    words.iter().for_each(|&w| {
        let prev = g.current();
        g.add(w as i64);
        if let Some(n) = prev {
            g.add_edge(n, next, g.current().unwrap(), 1.).unwrap();
        }
    });
    g
}

/// The node a prediction is made at: no Token, so it stands after the last one.
fn pending(g: &mut Graph) -> NodeId {
    let provenance = Provenance {
        mode: Mode::Statistical,
        by: None,
        op: "position".into(),
    };
    g.add_node(NodeKind::Result, provenance).unwrap()
}

fn row() -> Vec<f64> {
    let p: Vec<f64> = (0..V)
        .map(|i| (i as f64 + 1.0) * (i as f64 + 2.0))
        .collect();
    let z: f64 = p.iter().sum();
    p.iter().map(|x| (x / z).ln()).collect()
}

#[test]
fn the_operator_reads_its_context_from_the_token_nodes() {
    let mem = memory(4);
    let op = ExactMixStep::new(mem.clone(), params(vec![5, 6])).unwrap();
    let doc = [3u32, 1, 4, 1, 5, 2, 6];
    // the context: the last 3 words of prefix + document
    for (n, want) in [
        (0, vec![5, 6]),
        (1, vec![5, 6, 3]),
        (2, vec![6, 3, 1]),
        (3, vec![3, 1, 4]),
        (7, vec![5, 2, 6]),
    ] {
        let mut g = graph(&doc[..n]);
        let at = pending(&mut g);
        let read = op.read(&g, at).unwrap();
        assert_eq!(read.context, want);
        assert_eq!(read.nodes, g.token_nodes()[n - n.min(3)..]);
        let out = op.apply(&g, at, at, &row()).unwrap();
        let by_hand = mix::log_linear(&row(), &mem.dist(&want).unwrap(), 0.7, 0.3, 1e-30).unwrap();
        assert_eq!(out.row, by_hand);
        let bound = op.physical(&g);
        assert!(out.work <= op.work());
        assert!(out.counted.nodes_read <= bound.nodes_read && out.counted.held <= bound.held);
        // Two order traversals and the bounded suffix.
        assert_eq!(out.counted.nodes_read, (2 * n + n.min(3)) as u64);
    }
    // a memory of order 1 reads no word at all
    let unigram = ExactMixStep::new(memory(1), params(vec![])).unwrap();
    let mut g = graph(&doc);
    let at = pending(&mut g);
    assert!(unigram.address(&g, at).unwrap().is_empty());
    assert_eq!(unigram.physical(&g).nodes_read, 0);
}

#[test]
fn the_content_id_covers_the_tables_and_the_mixture() {
    let id = |m: Arc<ExactMemory>, p: ExactMixConfig| ExactMixStep::new(m, p).unwrap().content();
    let base = id(memory(3), params(vec![6]));
    assert_eq!(base, id(memory(3), params(vec![6])));
    assert_ne!(base, id(memory(4), params(vec![6])));
    assert_ne!(base, id(memory(3), params(vec![5])));
    for change in [
        |p: &mut ExactMixConfig| p.k_base = 0.8,
        |p: &mut ExactMixConfig| p.w = 0.2,
        |p: &mut ExactMixConfig| p.floor = 1e-20,
    ] {
        let mut p = params(vec![6]);
        change(&mut p);
        assert_ne!(base, id(memory(3), p));
    }
}

#[test]
fn a_bad_mixture_or_prefix_is_refused() {
    let bad = |f: fn(&mut ExactMixConfig)| {
        let mut p = params(vec![6]);
        f(&mut p);
        ExactMixStep::new(memory(3), p).is_err()
    };
    assert!(bad(|p| p.k_base = f64::NAN));
    assert!(bad(|p| p.w = f64::INFINITY));
    assert!(bad(|p| p.floor = 0.0));
    assert!(bad(|p| p.prefix = vec![V as u32]));
    // a row of another width than the memory's vocabulary
    let op = ExactMixStep::new(memory(3), params(vec![6])).unwrap();
    let mut g = graph(&[1, 2]);
    let at = pending(&mut g);
    assert!(op.apply(&g, at, at, &row()).is_ok());
    assert!(op.apply(&g, at, at, &[0.0; V + 1]).is_err());
}

#[test]
fn exact_context_follows_edges_and_refuses_a_broken_chain() {
    let op = ExactMixStep::new(memory(3), params(vec![])).unwrap();
    let mut g = graph(&[4, 1, 3]);
    let [a, b, c] = *g.token_nodes() else {
        unreachable!()
    };
    let at = pending(&mut g);
    let next = g.types.get(qlm_wgraph::sequence::PRECEDES).unwrap();
    let before = op.read(&g, at).unwrap();
    assert_eq!((before.nodes, before.context), (vec![b, c], vec![1, 3]));
    g.remove_edges(a, next).unwrap();
    assert!(matches!(op.address(&g, at), Err(StateError::Malformed(_))));
    assert!(op.apply(&g, at, at, &row()).is_err());
    // the same words and nodes in another order: only the relation changed
    g.add_edge(c, next, a, 1.).unwrap();
    let after = op.read(&g, at).unwrap();
    assert_eq!((after.nodes, after.context), (vec![c, a], vec![3, 4]));
    let mut same = graph(&[1, 3, 4]);
    let end = pending(&mut same);
    assert_eq!(
        op.apply(&g, at, at, &row()).unwrap().row,
        op.apply(&same, end, end, &row()).unwrap().row
    );
}

#[test]
fn a_reading_names_the_occurrences_it_read_and_a_token_reads_only_what_came_before_it() {
    let op = ExactMixStep::new(memory(3), params(vec![5, 6])).unwrap();
    let mut g = graph(&[2, 4, 2, 4]);
    let nodes = g.token_nodes().to_vec();
    let at = pending(&mut g);
    // equal words, different occurrences
    let last = op.read(&g, at).unwrap();
    let third = op.read(&g, nodes[2]).unwrap();
    assert_eq!(last.context, third.context);
    assert_eq!(last.memory, third.memory);
    assert_eq!(last.nodes, nodes[2..]);
    assert_eq!(third.nodes, nodes[..2]);
    let first = op.read(&g, nodes[0]).unwrap();
    assert_eq!((first.nodes, first.context), (vec![], vec![5, 6]));
    let absent = g.len();
    assert_eq!(op.address(&g, absent), Err(StateError::NoNode(absent)));
}
