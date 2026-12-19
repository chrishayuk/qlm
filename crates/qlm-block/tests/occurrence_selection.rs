//! Frozen conditional-read witnesses. Only the endpoint reduction is under test.
//! No rule search, task gate, or policy acquisition occurs here.
use qlm_block::cycle::selection::{occurrence::*, Empty, Opens, Selection};
use qlm_block::mix::Floor;
use qlm_wgraph::policies::{Combine, EdgeScore, Relations, Walk};
use qlm_wgraph::{sequence::PRECEDES, Graph, Predict, StateBudgets, StateError};

const SELECT: Selection = Selection {
    opens: Opens::Always,
    floor: Floor::None,
    empty: Empty::Skip,
};
const LIMITS: Limits = Limits {
    families: 4,
    paths_per_family: 4,
    tokens: 15,
};

fn graph() -> Graph {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 32,
        max_edges: 5,
        max_dense_values: 0,
    });
    let order = g.types.id(PRECEDES);
    for n in 0..15 {
        g.add(match n {
            4 => 0,
            10 => 1,
            _ => 2,
        });
        if n > 0 {
            g.add_edge(n - 1, order, n, 1.).unwrap();
        }
    }
    let local = g.types.id("local");
    let recipient = g.types.id("second");
    for (n, rel, t) in [(3, local, 4), (9, local, 10), (2, recipient, 4)] {
        g.add_edge(n, rel, t, 1.).unwrap();
    }
    g
}

fn read<'a>(
    query: usize,
    starts: &'a [usize],
    rels: &'a [qlm_wgraph::basics::TypeId],
    gate: f64,
) -> Contribution<'a> {
    Contribution {
        query,
        gate,
        branch: None,
        suppressed_by: None,
        address: Walk {
            starts,
            exclude: &[],
            second: None,
            combine: Combine::Max,
            relations: Relations::Only(rels),
            through: None,
            scoring: EdgeScore::Weight,
        },
    }
}

fn base() -> [f64; 3] {
    // Original case 0's two unseen output probabilities and the remaining vocabulary.
    let (x, y) = (2f64.powi(-47), 2f64.powi(-38));
    [x.ln(), y.ln(), (1. - x - y).ln()]
}

#[test]
fn distinct_sealed_controls_replay_the_negative_and_positive_cases() {
    let mut g = graph();
    let a = [g.types.get("local").unwrap()];
    let b = [g.types.get("second").unwrap()];
    let unused = g.types.id("unused");
    let run = |g: &Graph, added: bool| {
        let mut reads = vec![read(14, &[3, 9], &a, 0.25)];
        if added {
            reads.push(read(12, &[2], &b, 0.875));
        }
        let result = SELECT
            .reconcile_occurrences(g, &base(), &reads, LIMITS, &|| false)
            .unwrap();
        assert_eq!(result.support[0].paths.len(), 2);
        assert!((result.row.iter().map(|x| x.exp()).sum::<f64>() - 1.).abs() < 1e-14);
        [result.row[0].exp(), result.row[1].exp()]
    };
    // Graph trials 48231 (003-D) and 125335 (004-D) on the same prompt.
    let negative = [0.12500000000000536, 0.1250000000027285];
    let positive = [0.8571428571428579, 0.020408163265751584];
    assert_eq!(run(&g, false), negative);
    assert_eq!(run(&g, true), positive);
    g.add_edge(2, unused, 10, 1.).unwrap();
    assert_eq!(run(&g, true), positive);
    g.set_edge(2, b[0], 10, 1.).unwrap();
    assert_eq!(run(&g, false), negative);
    assert_eq!(run(&g, true), [0.020408163265306985, 0.8571428571433024]);
    g.remove_edges(2, b[0]).unwrap();
    assert_eq!(run(&g, true), negative);
    g.add_edge(2, b[0], 4, 1.).unwrap();
    assert_eq!(run(&g, true), positive);
}

#[test]
fn duplicates_suppression_and_namesakes_preserve_every_path() {
    let mut g = graph();
    let a = [g.types.get("local").unwrap()];
    let b = [g.types.get("second").unwrap()];
    let mut veto = read(12, &[2], &b, 0.875);
    veto.suppressed_by = Some(1);
    let reads = [
        read(14, &[9, 3, 3], &a, 0.25),
        veto,
        read(14, &[3, 9], &a, 0.25),
    ];
    let result = SELECT
        .reconcile_occurrences(&g, &base(), &reads, LIMITS, &|| false)
        .unwrap();
    assert_eq!(
        result
            .support
            .iter()
            .map(|s| s.paths.len())
            .collect::<Vec<_>>(),
        [3, 1, 2]
    );
    assert_eq!(result.support[1].suppressed_by, Some(1));
    assert_eq!(result.endpoints, [(4, 1. / 6.), (10, 1. / 6.)]);
    assert_eq!(
        result.row,
        SELECT
            .reconcile_occurrences(&g, &base(), &reads[2..], LIMITS, &|| false)
            .unwrap()
            .row
    );
    // Equal symbols at different occurrences. Keep both masses until projection.
    g.set_edge(3, a[0], 6, 1.).unwrap();
    g.set_edge(9, a[0], 8, 1.).unwrap();
    let names = SELECT
        .reconcile_occurrences(&g, &base(), &reads, LIMITS, &|| false)
        .unwrap();
    assert_eq!(names.endpoints, [(6, 1. / 6.), (8, 1. / 6.)]);
    assert_eq!(names.support[0].paths[0].destination(), 8);
}

#[test]
fn no_evidence_and_refusals_never_partially_apply() {
    let g = graph();
    let a = [g.types.get("local").unwrap()];
    let run = |reads: &[Contribution<'_>], limits| {
        SELECT.reconcile_occurrences(&g, &base(), reads, limits, &|| false)
    };
    assert_eq!(run(&[], LIMITS).unwrap().row, base());
    assert_eq!(
        run(&[read(2, &[3], &a, 0.), read(3, &[], &a, 0.75)], LIMITS)
            .unwrap()
            .row,
        base()
    );
    let mut reads = [read(14, &[3, 9], &a, 0.25), read(12, &[3], &a, 0.75)];
    reads[0].suppressed_by = Some(2);
    assert!(matches!(
        run(
            &reads,
            Limits {
                paths_per_family: 1,
                ..LIMITS
            }
        ),
        Err(Refusal::Graph(StateError::Budget(_)))
    ));
    assert!(matches!(
        run(
            &reads,
            Limits {
                families: 1,
                ..LIMITS
            }
        ),
        Err(Refusal::Graph(StateError::Budget(_)))
    ));
    assert!(matches!(
        SELECT.reconcile_occurrences(&g, &base(), &reads, LIMITS, &|| true),
        Err(Refusal::Cancelled)
    ));
    reads[1].branch = Some(4);
    assert_eq!(run(&reads, LIMITS).unwrap_err(), Refusal::MixedBranches);
    for w in [-1., 1., f64::NAN] {
        assert_eq!(
            run(&[read(2, &[3], &a, w)], LIMITS).unwrap_err(),
            Refusal::InvalidGate
        );
    }
}

#[test]
fn real_edges_and_limits_are_checked_even_when_a_read_is_suppressed() {
    let mut g = graph();
    let a = [g.types.get("local").unwrap()];
    let mut reads = [read(14, &[3, 9], &a, 0.5)];
    reads[0].suppressed_by = Some(2);
    let refuse = |g: &Graph, r: &[Contribution<'_>], b: Limits| {
        SELECT
            .reconcile_occurrences(g, &base(), r, b, &|| false)
            .unwrap_err()
    };
    assert!(matches!(
        refuse(
            &g,
            &reads,
            Limits {
                tokens: 14,
                ..LIMITS
            }
        ),
        Refusal::Graph(StateError::Budget(_))
    ));
    reads[0].query = 100;
    assert_eq!(
        refuse(&g, &reads, LIMITS),
        Refusal::Graph(StateError::NoNode(100))
    );
    reads[0].query = 14;
    g.set_edge(3, a[0], 4, 0.5).unwrap();
    assert_eq!(refuse(&g, &reads, LIMITS), Refusal::UnsupportedWeight);
    g.set_edge(3, a[0], 4, 1.).unwrap();
    reads[0].suppressed_by = None;
    assert!(matches!(
        SELECT.reconcile_occurrences(&g, &[0.], &reads, LIMITS, &|| false),
        Err(Refusal::Selection(_))
    ));
}
