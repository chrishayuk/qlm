//! The exact-context memory as a distribution-step operator (qlm_block::exact::ExactMixStep):
//! - its output is the memory's distribution for the context read from the graph's Token nodes (the configured
//!   prefix first, while the document is shorter than the context), mixed log-linearly into the input row:
//!   bit-identical to [`ExactMemory::dist`] and [`mix::log_linear`] applied by hand;
//! - it keeps its declared work and physical bounds;
//! - its content id covers the tables and the mixture; a bad mixture or prefix is refused.

use qlm_block::cycle::Operator;
use qlm_block::exact::{ExactConfig, ExactMemory, ExactMixConfig, ExactMixStep};
use qlm_block::mix;
use qlm_block::mix::ExactMix;
use qlm_wgraph::{Graph, Predict, StateBudgets};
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
    ExactMixConfig::log_linear(0.7, 0.3, 1e-30, prefix)
}

fn graph(words: &[u32]) -> Graph {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 64,
        max_edges: 0,
        max_dense_values: 0,
    });
    words.iter().for_each(|&w| {
        g.add(w as i64);
    });
    g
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
        let g = graph(&doc[..n]);
        assert_eq!(op.context(&g).unwrap(), want);
        let out = op.apply(&g, 0, 0, &row()).unwrap();
        let by_hand = mix::log_linear(&row(), &mem.dist(&want).unwrap(), 0.7, 0.3, 1e-30).unwrap();
        assert_eq!(out.row, by_hand);
        let bound = op.physical(&g);
        assert!(out.work <= op.work());
        assert!(out.counted.nodes_read <= bound.nodes_read && out.counted.held <= bound.held);
        // only the document's words are read from nodes; the prefix is model data
        assert_eq!(out.counted.nodes_read, n.min(3) as u64);
    }
    // a memory of order 1 reads no word at all
    let unigram = ExactMixStep::new(memory(1), params(vec![])).unwrap();
    let g = graph(&doc);
    assert!(unigram.context(&g).unwrap().is_empty());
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
        |p: &mut ExactMixConfig| {
            p.mix = ExactMix::LogLinear {
                k_base: 0.8,
                w: 0.3,
                floor: 1e-30,
            }
        },
        |p: &mut ExactMixConfig| {
            p.mix = ExactMix::LogLinear {
                k_base: 0.7,
                w: 0.2,
                floor: 1e-30,
            }
        },
        |p: &mut ExactMixConfig| {
            p.mix = ExactMix::LogLinear {
                k_base: 0.7,
                w: 0.3,
                floor: 1e-20,
            }
        },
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
    assert!(bad(|p| p.mix = ExactMix::LogLinear {
        k_base: f64::NAN,
        w: 0.3,
        floor: 1e-30
    }));
    assert!(bad(|p| p.mix = ExactMix::LogLinear {
        k_base: 0.7,
        w: f64::INFINITY,
        floor: 1e-30
    }));
    assert!(bad(|p| p.mix = ExactMix::LogLinear {
        k_base: 0.7,
        w: 0.3,
        floor: 0.0
    }));
    assert!(bad(|p| p.prefix = vec![V as u32]));
    // a row of another width than the memory's vocabulary
    let op = ExactMixStep::new(memory(3), params(vec![6])).unwrap();
    assert!(op.apply(&graph(&[1, 2]), 0, 0, &[0.0; V + 1]).is_err());
}
