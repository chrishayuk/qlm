//! occurrence_space TOKENS [one|prefix]. Eight-token demand on a repeated form.
//! With --cfg standalone and qlm_block + qlm_alu linked, also accepts
//! TOKENS document or TOKENS attributes FIELDS, without running a read.
//! one starts after appends. prefix includes appends and all follower checks.
//! scan_us measures only the independent verification loop. engine_us measures
//! prepare and read. Total also includes drops, timer overhead and appends in prefix.
//! Compile once against each pinned release rlib. Set --cfg materialise on
//! the graph-edge build only. Report process peak RSS externally.
//! The observable checksum includes every occurrence, including zero runs.
use qlm_wgraph::{Graph, Mode, NodeKind, Predict, Provenance, StateBudgets};
use std::time::{Duration, Instant};

fn main() {
    let width = 4;
    let n = std::env::args().nth(1).unwrap().parse::<usize>().unwrap();
    assert!(n > 0);
    #[cfg(standalone)]
    if std::env::args().nth(2).as_deref() == Some("attributes") {
        assert_eq!(std::env::args().len(), 4);
        let fields = std::env::args().nth(3).unwrap().parse().unwrap();
        assert!(fields > 0);
        return attributes(n, fields);
    }
    assert!(std::env::args().len() <= 3);
    let every = match std::env::args().nth(2).as_deref() {
        None | Some("one") => false,
        Some("prefix") => true,
        #[cfg(standalone)]
        Some("document") => return document(n),
        _ => panic!("unrecognised occurrence_space mode"),
    };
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
    let mut start = Instant::now();
    let mut checksum = 0u128;
    let mut verified = 0u128;
    let mut engine = Duration::ZERO;
    let mut scan = Duration::ZERO;
    for prefix in 1..=n {
        let prev = g.token_nodes().last().copied();
        g.add(1);
        let t = *g.token_nodes().last().unwrap();
        if let Some(p) = prev {
            g.add_edge(p, next, t, 1.).unwrap();
        }
        g.add_edge(t, link, form, 1.).unwrap();
        if !every {
            if prefix != n {
                continue;
            }
            start = Instant::now();
        }
        let before = Instant::now();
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
        engine += before.elapsed();
        let before = Instant::now();
        for i in 0..prefix {
            let (token, span) = read.at(i).unwrap();
            assert_eq!(token, g.token_nodes()[i]);
            assert_eq!(span.length, i.min(8));
            checksum += span.length as u128;
        }
        verified += prefix as u128;
        scan += before.elapsed();
    }
    let total = start.elapsed();
    let size = n as u128;
    assert_eq!(verified, if every { size * (size + 1) / 2 } else { size });
    println!(
        "tokens={n} checksum={checksum} us={} mode={} verified={verified} engine_us={} scan_us={}",
        total.as_micros(),
        if every { "prefix" } else { "one" },
        engine.as_micros(),
        scan.as_micros()
    );
}

#[cfg(standalone)]
fn document(n: usize) {
    use qlm_block::{compose::Document, lexical::cause};
    let mut d = Document::new(StateBudgets {
        max_nodes: 0,
        max_edges: 1,
        max_dense_values: 0,
    });
    let start = Instant::now();
    for i in 0..n {
        d.push((i % 23) as u32).unwrap();
    }
    let micros = start.elapsed().as_micros();
    let g = d.graph();
    assert_eq!(g.len(), n);
    assert_eq!((0..n).map(|k| g.out_edges(k).len()).sum::<usize>(), n - 1);
    let labelled = g
        .token_nodes()
        .iter()
        .filter(|&&k| cause(&g, k).is_some())
        .count();
    println!(
        "tokens={n} us={micros} revision={} causes={labelled}",
        g.mutation_revision()
    );
}

#[cfg(standalone)]
fn attributes(n: usize, fields: usize) {
    use qlm_alu::Value;
    let mut g = Graph::new(&[], vec![], vec![0; 10], 10, false, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: n,
        max_edges: 0,
        max_dense_values: 0,
    });
    let keys = (0..fields)
        .map(|j| g.types.id(&format!("field{j}")))
        .collect::<Vec<_>>();
    let start = Instant::now();
    for i in 0..n {
        g.add((i % 7) as i64);
        for &t in &keys {
            g.set_attr(i, t, Value::int((i % 11) as i64)).unwrap();
        }
    }
    let micros = start.elapsed().as_micros();
    for &t in &keys {
        for k in 0..11 {
            assert!(g
                .matching_nodes(t, &Value::int(k))
                .eq((k as usize..n).step_by(11)));
        }
    }
    println!(
        "tokens={n} us={micros} revision={} fields={fields}",
        g.mutation_revision()
    );
}
