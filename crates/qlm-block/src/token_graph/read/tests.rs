//! The weighted read against an independent reference, and what it refuses.

use super::weighted_rows;
use crate::maths::Matrix;
use crate::state::NodeId;
use crate::state::{Graph, Mode, NodeKind, Provenance, StateBudgets, StateError};
use serde_json::Value;

const REFERENCE: &str = include_str!("../../../tests/fixtures/dense_read_synth.json");
const TOLERANCE: f64 = 1e-12;

fn graph() -> Graph {
    let mut g = Graph::new();
    g.set_state_budgets(StateBudgets {
        max_nodes: 32,
        max_edges: 4,
        max_dense_values: 1_000,
    });
    g
}

fn node(g: &mut Graph) -> NodeId {
    let made = Provenance {
        mode: Mode::Supplied,
        by: None,
        op: "test".into(),
    };
    g.add_node(NodeKind::Entity, made).unwrap()
}

fn matrix(v: &Value) -> Matrix {
    let rows: Vec<Vec<f64>> = serde_json::from_value(v.clone()).unwrap();
    Matrix::new(rows.len(), rows[0].len(), rows.concat()).unwrap()
}

fn assert_near(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    assert!(got
        .iter()
        .zip(want)
        .all(|(a, b)| (a - b).abs() <= TOLERANCE));
}

/// Read, transform and write, then read what was written.
#[test]
fn successive_reads_and_transforms_match_the_reference() {
    let reference: Value = serde_json::from_str(REFERENCE).unwrap();
    let [values, weights, read, output, map] =
        ["node_vectors", "weights", "read", "output", "V"].map(|k| matrix(&reference[k]));
    let mut g = graph();
    let first = g.declare_dense("first", values.cols()).unwrap();
    let second = g.declare_dense("second", map.cols()).unwrap();
    let mut keys = vec![];
    for i in 0..values.rows() {
        let n = node(&mut g);
        g.set_dense(n, first, values.row(i)).unwrap();
        keys.push(n);
    }
    let mut written = vec![];
    for i in 0..weights.rows() {
        let weighted: Vec<_> = keys.iter().copied().zip(weights.row(i).to_vec()).collect();
        let x = weighted_rows(&g, &weighted, first).unwrap();
        assert_near(&x, read.row(i));
        // another order of the same nodes adds the same terms, found through the node map
        let reversed: Vec<_> = weighted.into_iter().rev().collect();
        assert_near(&weighted_rows(&g, &reversed, first).unwrap(), read.row(i));
        let n = node(&mut g);
        let mapped: Vec<f64> = (0..map.cols())
            .map(|c| x.iter().enumerate().map(|(r, v)| v * map.row(r)[c]).sum())
            .collect();
        g.set_dense(n, second, &mapped).unwrap();
        assert_near(g.dense(n, second).unwrap(), output.row(i));
        written.push(n);
    }
    let scores: Vec<f64> = (0..written.len()).map(|i| i as f64 / 4.).collect();
    let shares = crate::softmax(&scores).unwrap();
    let mut want = vec![0.; map.cols()];
    for (i, share) in shares.iter().enumerate() {
        for (w, x) in want.iter_mut().zip(output.row(i)) {
            *w += share * x;
        }
    }
    let weighted: Vec<_> = written.into_iter().zip(shares).collect();
    assert_near(&weighted_rows(&g, &weighted, second).unwrap(), &want);
}

#[test]
fn a_read_is_exact_or_refused() {
    let mut g = graph();
    let t = g.declare_dense("x", 2).unwrap();
    let other = g.declare_dense("y", 2).unwrap();
    let log = g.declare_dense_log("log", 2).unwrap();
    let plain = g.types.id("plain");
    let (a, b) = (node(&mut g), node(&mut g));
    g.set_dense(a, t, &[1.0, 2.0]).unwrap();
    g.set_dense(b, t, &[10.0, 20.0]).unwrap();
    g.set_dense(a, other, &[1.0, 1.0]).unwrap();
    g.set_dense(a, log, &[f64::NEG_INFINITY, -1.5]).unwrap();
    let read = |weights: &[(NodeId, f64)], t| weighted_rows(&g, weights, t);
    assert_eq!(read(&[(a, 0.25), (b, 0.5)], t), Ok(vec![5.25, 10.5]));
    assert_eq!(read(&[], t), Ok(vec![0.0, 0.0]));
    let malformed = |what| Err(StateError::Malformed(what));
    let missing = "a read node without the dense type";
    assert_eq!(read(&[(a, 0.5), (b, 0.5)], other), malformed(missing));
    assert_eq!(read(&[(7, 1.0)], t), malformed(missing));
    assert_eq!(read(&[(a, f64::NAN)], t), Err(StateError::Weight));
    assert_eq!(
        read(&[(a, 1.0)], plain),
        malformed("an undeclared dense type")
    );
    assert_eq!(
        read(&[(a, 1.0)], log),
        malformed("a weighted sum of log-values")
    );
}
