//! Measure one pending gap with a fixed graph and an eight-token demand.
//! Compile once against each pinned release rlib. Set --cfg materialise on
//! the graph-edge build only. Report process peak RSS externally.
//! The observable checksum includes every occurrence, including zero runs.
use qlm_wgraph::{Graph, Mode, NodeKind, Predict, Provenance, StateBudgets};
use std::time::Instant;

fn main() {
    let width = 4;
    let n = std::env::args().nth(1).unwrap().parse::<usize>().unwrap();
    assert!(n > 0);
    let mut g = Graph::new(&[], vec![], vec![0; width], 3, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 2,
        max_edges: n + 2,
        max_dense_values: 0,
    });
    let form = g
        .add_node(
            NodeKind::Form,
            Provenance {
                mode: Mode::Observed,
                by: None,
                op: "fixture".into(),
            },
        )
        .unwrap();
    let link = g.types.id("form");
    let next = g.types.id(qlm_wgraph::sequence::PRECEDES);
    for _ in 0..n {
        let prev = g.token_nodes().last().copied();
        g.add(1);
        let t = *g.token_nodes().last().unwrap();
        if let Some(p) = prev {
            g.add_edge(p, next, t, 1.).unwrap();
        }
        g.add_edge(t, link, form, 1.).unwrap();
    }
    let start = Instant::now();
    #[cfg(materialise)]
    g.prepare_runs(
        "form",
        qlm_wgraph::occurrence::Demand {
            width,
            input_width: width,
            limit: n,
            depth: 8,
        },
    )
    .unwrap();
    let read = g.occurrences("form", width, n).unwrap().runs(8).unwrap();
    #[cfg(materialise)]
    assert!(read.stored());
    let mut checksum = 0usize;
    for i in 0..n {
        let (token, span) = read.at(i).unwrap();
        assert_eq!(token, g.token_nodes()[i]);
        assert_eq!(span.length, i.min(8));
        checksum += span.length;
    }
    println!(
        "tokens={n} checksum={checksum} us={}",
        start.elapsed().as_micros()
    );
}
