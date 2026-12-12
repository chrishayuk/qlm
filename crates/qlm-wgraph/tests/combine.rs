//! The general dense combination ([`qlm_wgraph::Combination`]): its definition computed
//! independently, its refusals, and its graph write.

use qlm_wgraph::basics::{NodeId, TypeId};
use qlm_wgraph::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
}

fn rand(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| lcg(&mut s)).collect()
}

fn mat(r: usize, c: usize, seed: u64) -> Matrix {
    Matrix::new(r, c, rand(r * c, seed)).unwrap()
}

fn on(input: usize, map: Option<Matrix>) -> Projection {
    Projection { input, map }
}

/// A state (4), a read (3) and a token (6): linear in the state and the token, and a product of
/// the state and the read, with a constant.
fn parts() -> CombinationParts {
    CombinationParts {
        inputs: vec![4, 3, 6],
        width: 5,
        constant: Some(rand(5, 1)),
        terms: vec![
            Term::Linear(on(0, Some(mat(4, 5, 2)))),
            Term::Linear(on(2, Some(mat(6, 5, 3)))),
            Term::Product {
                left: on(0, Some(mat(4, 2, 4))),
                right: on(1, Some(mat(3, 2, 5))),
                out: Some(mat(2, 5, 6)),
            },
        ],
        to_distribution: false,
    }
}

#[test]
fn it_is_its_definition() {
    let c = Combination::new(parts()).unwrap();
    let (s, r) = (rand(4, 7), rand(3, 8));
    let token = [(2, 1.0)];
    let y = c
        .apply(&[Input::Dense(&s), Input::Dense(&r), Input::Sparse(&token)])
        .unwrap();
    let at = |m: &Matrix, i: usize, j: usize| m.data()[i * m.cols() + j];
    let (a, t, l, q, o) = (
        mat(4, 5, 2),
        mat(6, 5, 3),
        mat(4, 2, 4),
        mat(3, 2, 5),
        mat(2, 5, 6),
    );
    for j in 0..5 {
        let mut want = rand(5, 1)[j] + at(&t, 2, j);
        want += (0..4).map(|i| s[i] * at(&a, i, j)).sum::<f64>();
        for k in 0..2 {
            let u: f64 = (0..4).map(|i| s[i] * at(&l, i, k)).sum();
            let v: f64 = (0..3).map(|i| r[i] * at(&q, i, k)).sum();
            want += u * v * at(&o, k, j);
        }
        assert!((y[j] - want).abs() < 1e-14, "{j}: {} {want}", y[j]);
    }
    // a sparse input is the dense vector it stands for, a repeated index adding
    let dense = [0.0, 0.25, 1.5, 0.0, 0.0, 0.0];
    let sparse = [(2, 1.0), (1, 0.25), (2, 0.5)];
    let with = |x| c.apply(&[Input::Dense(&s), Input::Dense(&r), x]).unwrap();
    let (a, b) = (with(Input::Dense(&dense)), with(Input::Sparse(&sparse)));
    assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-15));
    assert_eq!(c.work(), 4 * 5 + 6 * 5 + 4 * 2 + 3 * 2 + 2 + 2 * 5);
}

#[test]
fn malformed_combinations_are_refused() {
    let bad = |f: &dyn Fn(&mut CombinationParts)| {
        let mut p = parts();
        f(&mut p);
        assert!(Combination::new(p.clone()).is_err(), "{p:?}");
    };
    bad(&|p| p.width = 4);
    bad(&|p| p.width = 0);
    bad(&|p| p.inputs[0] = 5);
    bad(&|p| p.inputs.push(2)); // an input nothing reads
    bad(&|p| p.terms[0] = Term::Linear(on(3, None))); // an input it does not have
    bad(&|p| p.terms[0] = Term::Linear(on(0, None))); // the input itself, of another width
    bad(&|p| p.constant = Some(vec![0.0; 4]));
    bad(&|p| p.constant = Some(vec![f64::NAN; 5]));
    bad(&|p| {
        p.terms[2] = Term::Product {
            left: on(0, Some(mat(4, 2, 4))),
            right: on(1, None), // factors of widths 2 and 3
            out: Some(mat(2, 5, 6)),
        }
    });
    let empty = CombinationParts {
        inputs: vec![],
        width: 2,
        constant: None,
        terms: vec![],
        to_distribution: false,
    };
    assert!(Combination::new(empty).is_err());

    let c = Combination::new(parts()).unwrap();
    let (s, r, t) = (rand(4, 7), rand(3, 8), [(6, 1.0)]);
    assert!(c.apply(&[Input::Dense(&s), Input::Dense(&r)]).is_err());
    let out = [Input::Dense(&s), Input::Dense(&r), Input::Sparse(&t)];
    assert!(c.apply(&out).is_err(), "a sparse index out of range");
    let short = [Input::Dense(&r), Input::Dense(&r), Input::Sparse(&[])];
    assert!(c.apply(&short).is_err());
    let nan = [0.0, f64::NAN, 0.0, 0.0];
    let x = [Input::Dense(&nan), Input::Dense(&r), Input::Sparse(&[])];
    assert_eq!(c.apply(&x), Err(StateError::Weight));
}

#[test]
fn a_distribution_is_normalised_or_refused() {
    let c = Combination::new(CombinationParts {
        inputs: vec![3],
        width: 3,
        constant: None,
        terms: vec![Term::Linear(on(0, None))],
        to_distribution: true,
    })
    .unwrap();
    let y = c.apply(&[Input::Dense(&[1.0, 0.0, 3.0])]).unwrap();
    assert_eq!(y, vec![0.25, 0.0, 0.75]);
    for x in [[0.0; 3], [2.0, -1.0, 1.0], [f64::INFINITY, 1.0, 1.0]] {
        assert!(c.apply(&[Input::Dense(&x)]).is_err(), "{x:?}");
    }
}

fn graph(b: StateBudgets) -> (Graph, TypeId, TypeId) {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(b);
    let s = g.declare_dense("state", 2).unwrap();
    let r = g.declare_dense("read", 2).unwrap();
    (g, s, r)
}

fn prov() -> Provenance {
    Provenance {
        mode: Mode::Statistical,
        by: None,
        op: "step".into(),
    }
}

/// A recurrence is a chain of nodes: s_t = s_{t-1} ⊙ x_t + s_{t-1}, each naming its sources.
#[test]
fn a_recurrence_is_written_as_a_chain_with_its_sources() {
    let (mut g, state, read) = graph(StateBudgets {
        max_nodes: 5,
        max_edges: 2,
        max_dense_values: 10,
    });
    let rel = g.types.id("derived_from");
    let c = Combination::new(CombinationParts {
        inputs: vec![2, 2],
        width: 2,
        constant: None,
        terms: vec![
            Term::Product {
                left: on(0, None),
                right: on(1, None),
                out: None,
            },
            Term::Linear(on(0, None)),
        ],
        to_distribution: false,
    })
    .unwrap();
    let node = |g: &mut Graph, t, v: [f64; 2]| {
        let n = g.add_node(NodeKind::Result, prov()).unwrap();
        g.set_dense(n, t, &v).unwrap();
        n
    };
    let s0 = node(&mut g, state, [1.0, 2.0]);
    let x1 = node(&mut g, read, [1.0, -0.5]);
    let x2 = node(&mut g, read, [2.0, 3.0]);
    let write = |g: &mut Graph, s, x| {
        g.write_combined(
            NodeKind::Result,
            prov(),
            &c,
            &[(s, state), (x, read)],
            rel,
            state,
        )
    };
    let s1 = write(&mut g, s0, x1).unwrap();
    assert_eq!(g.dense(s1, state), Some(&[2.0, 1.0][..]));
    assert!(
        write(&mut g, s0, s0).is_err(),
        "a source without its vector"
    );
    assert_eq!(g.dense_values(), 8);
    let s2 = write(&mut g, s1, x2).unwrap();
    assert_eq!(g.dense(s2, state), Some(&[6.0, 4.0][..]));
    let sources: Vec<NodeId> = g.edges(s2, rel).iter().map(|e| e.dst).collect();
    assert_eq!(sources, vec![s1, x2], "sources in input order");
    assert_eq!(g.provenance(s2), Some(&prov()));
    assert_eq!(write(&mut g, s2, x2), Err(StateError::Budget("max_nodes")));
}

#[test]
fn a_refused_write_changes_nothing() {
    for (b, want) in [
        ((1, 2, 8), "max_nodes"),
        ((4, 1, 8), "max_edges"),
        ((4, 2, 3), "max_dense_values"),
    ] {
        let (mut g, state, _) = graph(StateBudgets {
            max_nodes: b.0,
            max_edges: b.1,
            max_dense_values: b.2,
        });
        let rel = g.types.id("derived_from");
        let n = g.add_node(NodeKind::Result, prov()).unwrap();
        g.set_dense(n, state, &[1.0, 1.0]).unwrap();
        let c = Combination::new(CombinationParts {
            inputs: vec![2, 2],
            width: 2,
            constant: None,
            terms: vec![Term::Linear(on(0, None)), Term::Linear(on(1, None))],
            to_distribution: false,
        })
        .unwrap();
        let from = [(n, state), (n, state)];
        let e = g.write_combined(NodeKind::Result, prov(), &c, &from, rel, state);
        assert_eq!(e, Err(StateError::Budget(want)));
        assert_eq!((g.kind(n + 1), g.dense_values()), (None, 2));
    }
}
