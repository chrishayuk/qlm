//! Contracts of dense node features (`qlm_wgraph::dense`, `dense_address`, `linalg`): parity with a synthetic
//! reference, storage errors and limits, budgets, region lifetime, successive computation and isolation from token
//! prediction.

use qlm_alu::{BigInt, Value as Exact};
use qlm_wgraph::basics::{NodeId, TypeId};
use qlm_wgraph::*;

const FIXTURE: &str = include_str!("fixtures/dense_read_synth.json");

fn prov(op: &str) -> Provenance {
    Provenance {
        mode: Mode::Supplied,
        by: None,
        op: op.into(),
    }
}

fn budgets(max_nodes: usize, max_dense_values: usize) -> StateBudgets {
    StateBudgets {
        max_nodes,
        max_edges: 4,
        max_dense_values,
    }
}

fn typed(b: StateBudgets) -> Graph {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(b);
    g
}

fn int(i: i64) -> Exact {
    Exact::Int(BigInt::from(i))
}

fn rows(v: &serde_json::Value) -> Vec<Vec<f64>> {
    (v.as_array().unwrap().iter())
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        })
        .collect()
}

fn vector(v: &serde_json::Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// The fixture on a graph: 11 key nodes (dense "key" and "value", a `dist` attribute) and 7 query nodes (dense
/// "query" only).
struct Synth {
    g: Graph,
    keys: Vec<NodeId>,
    queries: Vec<NodeId>,
    tq: TypeId,
    tk: TypeId,
    tx: TypeId,
    dist: TypeId,
    qmap: Matrix,
    kmap: Matrix,
    vmap: Matrix,
    beta: Vec<f64>,
    fx: serde_json::Value,
}

fn synth() -> Synth {
    let fx: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
    let mut g = typed(budgets(32, 1_000));
    let tq = g.declare_dense("query", 5).unwrap();
    let tk = g.declare_dense("key", 4).unwrap();
    let tx = g.declare_dense("value", 6).unwrap();
    let dist = g.types.id("dist");
    let (kv, xv) = (rows(&fx["keys"]), rows(&fx["node_vectors"]));
    let dists: Vec<i64> = (fx["node_distance"].as_array().unwrap().iter())
        .map(|x| x.as_i64().unwrap())
        .collect();
    let mut keys = Vec::new();
    for i in 0..11 {
        let n = g.add_node(NodeKind::Entity, prov("key")).unwrap();
        g.set_dense(n, tk, &kv[i]).unwrap();
        g.set_dense(n, tx, &xv[i]).unwrap();
        g.set_attr(n, dist, int(dists[i])).unwrap();
        keys.push(n);
    }
    let mut queries = Vec::new();
    for q in rows(&fx["query"]) {
        let n = g.add_node(NodeKind::Goal, prov("query")).unwrap();
        g.set_dense(n, tq, &q).unwrap();
        queries.push(n);
    }
    Synth {
        g,
        keys,
        queries,
        tq,
        tk,
        tx,
        dist,
        qmap: Matrix::from_rows(&rows(&fx["Q"])).unwrap(),
        kmap: Matrix::from_rows(&rows(&fx["K"])).unwrap(),
        vmap: Matrix::from_rows(&rows(&fx["V"])).unwrap(),
        beta: vector(&fx["beta"]),
        fx,
    }
}

/// Address → softmax → read → transform, against the reference arithmetic, to 1e-12.
#[test]
fn parity_with_the_synthetic_reference() {
    let mut s = synth();
    let (want_s, want_w) = (rows(&s.fx["scores"]), rows(&s.fx["weights"]));
    let (want_r, want_o) = (rows(&s.fx["read"]), rows(&s.fx["output"]));
    let a = DenseBilinear {
        q: s.tq,
        k: s.tk,
        qmap: &s.qmap,
        kmap: &s.kmap,
        bias: Some((s.dist, &s.beta)),
        causal: false,
    };
    let (mut ds, mut dw, mut dr, mut d_o) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (i, &qn) in s.queries.clone().iter().enumerate() {
        let scored = a.address(&mut s.g, qn).unwrap();
        assert_eq!(scored.len(), 11, "every key node is a candidate");
        assert!(scored.windows(2).all(|w| w[0].1 >= w[1].1), "highest first");
        // Scores and weights by key index.
        let by_key = |xs: &[(NodeId, f64)]| -> Vec<f64> {
            (s.keys.iter())
                .map(|k| xs.iter().find(|x| x.0 == *k).unwrap().1)
                .collect()
        };
        ds = ds.max(max_diff(&by_key(&scored), &want_s[i]));
        let w = normalise(&scored, Norm::Softmax { temperature: 1.0 }).unwrap();
        dw = dw.max(max_diff(&by_key(&w), &want_w[i]));
        let read = s.g.read_dense(&w, s.tx).unwrap();
        dr = dr.max(max_diff(&read, &want_r[i]));
        let out = s.vmap.apply(&read).unwrap();
        d_o = d_o.max(max_diff(&out, &want_o[i]));
    }
    println!(
        "dense parity max abs diff: scores {ds:e}, weights {dw:e}, read {dr:e}, output {d_o:e}"
    );
    for d in [ds, dw, dr, d_o] {
        assert!(d <= 1e-12, "max abs diff {d:e}");
    }
}

#[test]
fn declarations() {
    let mut g = typed(budgets(4, 100));
    let t = g.declare_dense("h", 3).unwrap();
    assert_eq!(
        g.declare_dense("h", 3),
        Ok(t),
        "re-declared with the same width"
    );
    assert_eq!(g.dense_width(t), Some(3));
    assert!(matches!(
        g.declare_dense("h", 4),
        Err(StateError::Malformed(_))
    ));
    assert!(matches!(
        g.declare_dense("z", 0),
        Err(StateError::Malformed(_))
    ));
    assert_eq!(
        g.types.get("z"),
        None,
        "a refused declaration interns nothing"
    );
    // A name already used for other state is a separate dense declaration of that name.
    let a = g.types.id("attr");
    assert_eq!(g.declare_dense("attr", 2), Ok(a));
    let never = g.types.id("never");
    assert_eq!(g.dense_width(never), None);
}

#[test]
fn writes_are_checked_and_refusals_change_nothing() {
    let mut g = typed(budgets(4, 100));
    let t = g.declare_dense("h", 3).unwrap();
    let undeclared = g.types.id("plain");
    let n = g.add_node(NodeKind::Entity, prov("n")).unwrap();
    let declared = g.mutation_revision();
    assert!(matches!(
        g.set_dense(n, t, &[1.0, 2.0]),
        Err(StateError::Malformed(_))
    ));
    assert!(matches!(
        g.set_dense(n, t, &[1.0, 2.0, 3.0, 4.0]),
        Err(StateError::Malformed(_))
    ));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(g.set_dense(n, t, &[1.0, bad, 3.0]), Err(StateError::Weight));
    }
    assert!(matches!(
        g.set_dense(n, undeclared, &[1.0]),
        Err(StateError::Malformed(_))
    ));
    assert_eq!(
        g.set_dense(99, t, &[1.0, 2.0, 3.0]),
        Err(StateError::NoNode(99))
    );
    assert_eq!(g.dense(n, t), None);
    assert_eq!(g.dense_values(), 0);
    assert_eq!(g.mutation_revision(), declared);
    g.set_dense(n, t, &[1.0, 2.0, 3.0]).unwrap();
    let inserted = g.mutation_revision();
    assert_ne!(inserted, declared);
    g.set_dense(n, t, &[4.0, 5.0, 6.0]).unwrap();
    assert_ne!(g.mutation_revision(), inserted);
    assert_eq!(g.dense(n, t), Some(&[4.0, 5.0, 6.0][..]));
    assert_eq!(
        g.set_dense(n, t, &[0.0, f64::NAN, 0.0]),
        Err(StateError::Weight)
    );
    assert_eq!(g.dense(n, t), Some(&[4.0, 5.0, 6.0][..]));
    assert_eq!(g.dense_values(), 3);
    assert_eq!(g.dense_nodes(t), vec![n]);
}

#[test]
fn writes_need_budgets_and_honour_them() {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.add(1);
    let t = g.declare_dense("h", 2).unwrap();
    assert_eq!(g.set_dense(0, t, &[1.0, 2.0]), Err(StateError::NoBudgets));
    g.set_state_budgets(budgets(4, 5));
    g.set_dense(0, t, &[1.0, 2.0]).unwrap(); // a token node: any kind can carry dense features
    let a = g.add_node(NodeKind::Entity, prov("a")).unwrap();
    g.set_dense(a, t, &[3.0, 4.0]).unwrap(); // 4 of 5
    let b = g.add_node(NodeKind::Entity, prov("b")).unwrap();
    assert_eq!(
        g.set_dense(b, t, &[5.0, 6.0]),
        Err(StateError::Budget("max_dense_values"))
    );
    assert_eq!(g.dense(b, t), None);
    // An overwrite adds no values, so it fits a full budget.
    g.set_dense(a, t, &[7.0, 8.0]).unwrap();
    assert_eq!(g.dense_values(), 4);
    // A budget of 0 refuses every dense write.
    let mut z = typed(budgets(4, 0));
    let tz = z.declare_dense("h", 1).unwrap();
    let n = z.add_node(NodeKind::Entity, prov("n")).unwrap();
    assert_eq!(
        z.set_dense(n, tz, &[1.0]),
        Err(StateError::Budget("max_dense_values"))
    );
}

#[test]
fn read_dense_contract() {
    let mut g = typed(budgets(4, 100));
    let t = g.declare_dense("x", 2).unwrap();
    let other = g.declare_dense("y", 2).unwrap();
    let a = g.add_node(NodeKind::Entity, prov("a")).unwrap();
    let b = g.add_node(NodeKind::Entity, prov("b")).unwrap();
    g.set_dense(a, t, &[1.0, 2.0]).unwrap();
    g.set_dense(b, t, &[10.0, 20.0]).unwrap();
    g.set_dense(a, other, &[1.0, 1.0]).unwrap();
    assert_eq!(
        g.read_dense(&[(a, 0.25), (b, 0.5)], t),
        Ok(vec![5.25, 10.5])
    );
    assert_eq!(g.read_dense(&[], t), Ok(vec![0.0, 0.0]));
    // b has no `other` vector; 7 is not a node.
    assert!(matches!(
        g.read_dense(&[(a, 0.5), (b, 0.5)], other),
        Err(StateError::Malformed(_))
    ));
    assert!(g.read_dense(&[(7, 1.0)], t).is_err());
    assert_eq!(g.read_dense(&[(a, f64::NAN)], t), Err(StateError::Weight));
    let undeclared = g.types.id("plain");
    assert!(g.read_dense(&[(a, 1.0)], undeclared).is_err());
}

#[test]
fn bilinear_addressing_contract() {
    let mut g = typed(budgets(8, 100));
    let t = g.declare_dense("h", 1).unwrap();
    let bucket = g.types.id("bucket");
    let id = Matrix::new(1, 1, vec![1.0]).unwrap();
    let n: Vec<NodeId> = (0..5)
        .map(|i| g.add_node(NodeKind::Entity, prov(&format!("{i}"))).unwrap())
        .collect();
    for (&x, v) in n.iter().zip([1.0, 2.0, 2.0, 0.5]) {
        g.set_dense(x, t, &[v]).unwrap();
    }
    // n[4] carries no vector: not a candidate, and as a query it addresses nothing.
    g.set_attr(n[0], bucket, int(1)).unwrap();
    g.set_attr(n[3], bucket, int(7)).unwrap(); // outside the bias: none
    g.set_attr(n[1], bucket, Exact::Bool(true)).unwrap(); // not an integer: none
    let bias = [0.0, 10.0];
    let mut a = DenseBilinear {
        q: t,
        k: t,
        qmap: &id,
        kmap: &id,
        bias: Some((bucket, &bias)),
        causal: false,
    };
    // From n[1] (q = 2): n[0] 2 + 10, n[2] 4, n[3] 1. Equal scores by id: tested below.
    assert_eq!(
        a.address(&mut g, n[1]).unwrap(),
        vec![(n[0], 12.0), (n[2], 4.0), (n[3], 1.0)]
    );
    assert!(a.address(&mut g, n[4]).unwrap().is_empty());
    a.causal = true;
    assert_eq!(
        a.address(&mut g, n[2]).unwrap(),
        vec![(n[0], 12.0), (n[1], 4.0)]
    );
    a.causal = false;
    a.bias = None;
    // From n[3] (q = 0.5): n[1] and n[2] tie at 1, broken by id.
    assert_eq!(
        a.address(&mut g, n[3]).unwrap(),
        vec![(n[1], 1.0), (n[2], 1.0), (n[0], 0.5)]
    );
    // An addresser that does not fit the graph is refused by `scores` and addresses nothing.
    let wide = Matrix::new(2, 1, vec![1.0, 1.0]).unwrap();
    let rank2 = Matrix::new(1, 2, vec![1.0, 1.0]).unwrap();
    let undeclared = g.types.id("plain");
    for bad in [
        DenseBilinear { qmap: &wide, ..a },
        DenseBilinear { kmap: &rank2, ..a },
        DenseBilinear { k: undeclared, ..a },
        DenseBilinear {
            bias: Some((bucket, &[f64::NAN])),
            ..a
        },
    ] {
        assert!(bad.check(&g).is_err());
        assert!(bad.scores(&g, n[0]).is_err());
        assert!(bad.address(&mut g, n[0]).is_err());
    }
}

/// Discard releases a region's rows; commit keeps the kept nodes' rows under their new ids, and addressing follows.
#[test]
fn regions_release_and_remap_dense_rows() {
    let mut g = typed(budgets(16, 100));
    let t = g.declare_dense("h", 2).unwrap();
    let id = Matrix::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let base = g.add_node(NodeKind::Goal, prov("q")).unwrap();
    g.set_dense(base, t, &[1.0, 0.0]).unwrap();

    let r = g.open_region(budgets(4, 4)).unwrap();
    let a = g.add_node(NodeKind::Result, prov("a")).unwrap();
    g.set_dense(a, t, &[3.0, 0.0]).unwrap();
    // The region's own budget: 4 values.
    let b = g.add_node(NodeKind::Result, prov("b")).unwrap();
    g.set_dense(b, t, &[2.0, 0.0]).unwrap();
    let c = g.add_node(NodeKind::Result, prov("c")).unwrap();
    assert_eq!(
        g.set_dense(c, t, &[1.0, 1.0]),
        Err(StateError::Budget("max_dense_values"))
    );
    // Isolation: a node outside the region cannot be written.
    assert!(g.set_dense(base, t, &[0.0, 0.0]).is_err());
    assert_eq!(g.dense_values(), 6);
    g.discard_region(&r).unwrap();
    assert_eq!(g.dense_values(), 2);
    assert_eq!(g.dense_nodes(t), vec![base]);
    assert_eq!(g.dense(base, t), Some(&[1.0, 0.0][..]));

    // Commit: keep the second of two nodes; it is compacted to the region's start.
    let r = g.open_region(budgets(4, 8)).unwrap();
    let x = g.add_node(NodeKind::Result, prov("x")).unwrap();
    let y = g.add_node(NodeKind::Result, prov("y")).unwrap();
    g.set_dense(x, t, &[5.0, 0.0]).unwrap();
    g.set_dense(y, t, &[7.0, 1.0]).unwrap();
    let m = g.commit_region(&r, &[y]).unwrap();
    let y2 = m.get(y).unwrap();
    assert_eq!((m.get(x), y2), (None, x));
    assert_eq!(g.dense(y2, t), Some(&[7.0, 1.0][..]));
    assert_eq!(g.dense_values(), 4);
    let a = DenseBilinear {
        q: t,
        k: t,
        qmap: &id,
        kmap: &id,
        bias: None,
        causal: false,
    };
    assert_eq!(a.address(&mut g, base).unwrap(), vec![(y2, 7.0)]);

    // A commit must fit the enclosing scope's dense budget, and a refused commit changes nothing.
    let mut h = typed(budgets(16, 3));
    let th = h.declare_dense("h", 2).unwrap();
    let r = h.open_region(budgets(4, 4)).unwrap();
    let p = h.add_node(NodeKind::Result, prov("p")).unwrap();
    let q = h.add_node(NodeKind::Result, prov("q")).unwrap();
    h.set_dense(p, th, &[1.0, 1.0]).unwrap();
    h.set_dense(q, th, &[2.0, 2.0]).unwrap();
    assert_eq!(
        h.commit_region(&r, &[p, q]),
        Err(StateError::Budget("max_dense_values"))
    );
    assert_eq!((h.open_regions(), h.dense_values()), (1, 4));
    assert_eq!(h.dense(q, th), Some(&[2.0, 2.0][..]));
    let m = h.commit_region(&r, &[q]).unwrap();
    assert_eq!(h.dense(m.get(q).unwrap(), th), Some(&[2.0, 2.0][..]));
    assert_eq!(h.dense_values(), 2);
}

/// Nested regions: an inner commit's rows count against the outer region, and the outer discard releases them.
#[test]
fn nested_regions_count_and_release_rows() {
    let mut g = typed(budgets(16, 100));
    let t = g.declare_dense("h", 1).unwrap();
    let outer = g.open_region(budgets(8, 3)).unwrap();
    let a = g.add_node(NodeKind::Result, prov("a")).unwrap();
    g.set_dense(a, t, &[1.0]).unwrap();
    let inner = g.open_region(budgets(8, 8)).unwrap();
    let b = g.add_node(NodeKind::Result, prov("b")).unwrap();
    let c = g.add_node(NodeKind::Result, prov("c")).unwrap();
    let d = g.add_node(NodeKind::Result, prov("d")).unwrap();
    for (n, v) in [(b, 2.0), (c, 3.0), (d, 4.0)] {
        g.set_dense(n, t, &[v]).unwrap();
    }
    // 1 in the outer region + 3 kept would exceed its 3.
    assert_eq!(
        g.commit_region(&inner, &[b, c, d]),
        Err(StateError::Budget("max_dense_values"))
    );
    let m = g.commit_region(&inner, &[c, d]).unwrap();
    assert_eq!(g.dense(m.get(c).unwrap(), t), Some(&[3.0][..]));
    assert_eq!(g.dense(m.get(d).unwrap(), t), Some(&[4.0][..]));
    assert_eq!(g.dense(a, t), Some(&[1.0][..]));
    assert_eq!(g.dense_values(), 3);
    g.discard_region(&outer).unwrap();
    assert_eq!(g.dense_values(), 0);
    assert!(g.dense_nodes(t).is_empty());
}

/// Successive computation: read, transform, write; then address the written vectors, read and transform again.
#[test]
fn successive_computation_through_written_vectors() {
    let mut s = synth();
    let h1 = s.g.declare_dense("h1", 3).unwrap();
    let id3 = Matrix::new(3, 3, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
    let a = DenseBilinear {
        q: s.tq,
        k: s.tk,
        qmap: &s.qmap,
        kmap: &s.kmap,
        bias: Some((s.dist, &s.beta)),
        causal: false,
    };
    let soft = Norm::Softmax { temperature: 1.0 };
    // Round 1: every query node writes its transformed read as "h1".
    let mut out1 = Vec::new();
    for &qn in &s.queries {
        let w = normalise(&a.address(&mut s.g, qn).unwrap(), soft).unwrap();
        let read = s.g.read_dense(&w, s.tx).unwrap();
        s.g.set_dense_transformed(qn, h1, &s.vmap, &read).unwrap();
        out1.push(s.vmap.apply(&read).unwrap());
    }
    let want = rows(&s.fx["output"]);
    for (i, &qn) in s.queries.iter().enumerate() {
        assert!(max_diff(s.g.dense(qn, h1).unwrap(), &want[i]) <= 1e-12);
    }
    // Round 2: the last query node addresses the earlier ones (causal) by their written "h1", reads them and
    // transforms the read.
    let last = *s.queries.last().unwrap();
    let a2 = DenseBilinear {
        q: h1,
        k: h1,
        qmap: &id3,
        kmap: &id3,
        bias: None,
        causal: true,
    };
    let scored = a2.address(&mut s.g, last).unwrap();
    let earlier = &s.queries[..s.queries.len() - 1];
    assert_eq!(
        scored.len(),
        earlier.len(),
        "the six earlier written vectors"
    );
    let w = normalise(&scored, soft).unwrap();
    let read2 = s.g.read_dense(&w, h1).unwrap();
    // The reference for round 2, computed directly from round 1's outputs.
    let (q7, ks) = (&out1[6], &out1[..6]);
    let sc: Vec<f64> = ks
        .iter()
        .map(|k| q7.iter().zip(k).map(|(a, b)| a * b).sum())
        .collect();
    let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect();
    let z: f64 = e.iter().sum();
    let mut want2 = [0.0; 3];
    for (j, k) in ks.iter().enumerate() {
        for c in 0..3 {
            want2[c] += e[j] / z * k[c];
        }
    }
    assert!(max_diff(&read2, &want2) <= 1e-12);
    let h2 = s.g.declare_dense("h2", 3).unwrap();
    s.g.set_dense_transformed(last, h2, &id3, &read2).unwrap();
    assert!(max_diff(s.g.dense(last, h2).unwrap(), &want2) <= 1e-12);
    // A transform of the wrong shape is refused and writes nothing.
    assert!(s
        .g
        .set_dense_transformed(s.queries[0], h2, &s.vmap, &read2)
        .is_err());
    assert_eq!(s.g.dense(s.queries[0], h2), None);
}

/// Dense features on every token node change nothing about token prediction or lift addressing.
#[test]
fn dense_features_leave_token_prediction_unchanged() {
    let c = bench_data::corpus(3, 30, 6, 400);
    let l1 = count_lift(&c.stories[..20], &[], &[], "w", "w", &c.cls, c.end, false);
    let op = Op::new("w", "w", ValueKind::Successor);
    let prog = Program::new(
        std::slice::from_ref(&op),
        vec![l1.clone()],
        c.cls.clone(),
        c.end,
        false,
        Predict::Final,
    );
    let p_uni = c.p_uni.clone();
    let s = c.flat()[25].clone();
    let mut plain = Graph::from_program(prog.clone());
    let mut dense = Graph::from_program(prog);
    dense.set_state_budgets(budgets(0, 1_000_000));
    let t = dense.declare_dense("h", 4).unwrap();
    let w = dense.types.id("w");
    for (i, &tok) in s.iter().enumerate() {
        let a = plain.dist(&p_uni);
        let b = dense.dist(&p_uni);
        assert_eq!((a.rest, a.explicit), (b.rest, b.explicit));
        assert_eq!(plain.address(w, w, &l1), dense.address(w, w, &l1));
        plain.add(tok);
        dense.add(tok);
        let n = dense.current().unwrap();
        dense
            .set_dense(n, t, &[i as f64, 1.0, -1.0, tok as f64])
            .unwrap();
    }
    assert_eq!(plain.len(), dense.len());
    assert_eq!(dense.dense_nodes(t).len(), s.len());
}

/// A type of log-values holds −∞ (the log of zero) and nothing else that is not finite; it is stored and read
/// back, never summed; and a type is one kind or the other.
#[test]
fn a_log_valued_type_holds_negative_infinity_and_is_not_summed() {
    let mut g = typed(budgets(4, 16));
    let (plain, log) = (
        g.declare_dense("plain", 2).unwrap(),
        g.declare_dense_log("log", 2).unwrap(),
    );
    assert!(g.dense_is_log(log) && !g.dense_is_log(plain));
    let n = g.add_node(NodeKind::Result, prov("t")).unwrap();
    let row = [f64::NEG_INFINITY, -1.5];
    assert_eq!(g.set_dense(n, plain, &row), Err(StateError::Weight));
    assert!(g.dense(n, plain).is_none());
    g.set_dense(n, log, &row).unwrap();
    assert_eq!(g.dense(n, log).unwrap(), &row);
    for bad in [f64::INFINITY, f64::NAN] {
        assert_eq!(g.set_dense(n, log, &[bad, 0.0]), Err(StateError::Weight));
        assert_eq!(g.dense(n, log).unwrap(), &row);
    }
    assert!(matches!(
        g.read_dense(&[(n, 1.0)], log),
        Err(StateError::Malformed(_))
    ));
    // one kind or the other; the same kind again is the same type
    assert!(g.declare_dense("log", 2).is_err() && g.declare_dense_log("plain", 2).is_err());
    assert_eq!(g.declare_dense_log("log", 2), Ok(log));
}

#[test]
fn region_rows_and_commit_advance_the_graph_revision() {
    let mut g = typed(budgets(4, 100));
    let t = g.declare_dense("h", 1).unwrap();
    let region = g.open_region(budgets(2, 10)).unwrap();
    let n = g.add_node(NodeKind::Entity, prov("n")).unwrap();
    let before = g.mutation_revision();
    g.set_dense(n, t, &[2.0]).unwrap();
    let inserted = g.mutation_revision();
    assert_ne!(before, inserted);
    g.set_dense(n, t, &[3.0]).unwrap();
    let replaced = g.mutation_revision();
    assert_ne!(inserted, replaced);
    g.commit_region(&region, &[n]).unwrap();
    assert_ne!(g.mutation_revision(), replaced);
    assert_eq!(g.dense(n, t), Some(&[3.0][..]));
}

#[test]
fn successful_writes_advance_the_revision_and_refusals_preserve_it() {
    let mut g = typed(budgets(4, 100));
    let start = g.mutation_revision();
    let t = g.types.id("test");
    assert_ne!(g.mutation_revision(), start);
    let n = g.add_node(NodeKind::Entity, prov("n")).unwrap();
    let mut last = g.mutation_revision();
    let mut changed = |g: &Graph| {
        let next = g.mutation_revision();
        assert_ne!(last, next);
        last = next;
    };
    g.set_features(n, t, &[(3, 1.0)]).unwrap();
    changed(&g);
    g.set_attr(n, t, qlm_alu::Value::int(4)).unwrap();
    changed(&g);
    g.add_edge(n, t, n, 1.0).unwrap();
    changed(&g);
    g.remove_edges(n, t).unwrap();
    changed(&g);
    g.set_provenance(n, prov("new")).unwrap();
    changed(&g);
    let before = g.mutation_revision();
    assert!(g.add_edge(n, t, n, f64::NAN).is_err());
    assert!(g.set_features(n, t, &[(3, f64::NAN)]).is_err());
    assert_eq!(g.mutation_revision(), before);
}

#[test]
fn remapped_dense_owners_can_reuse_a_later_rows_old_id() {
    for target in [1, 2] {
        let mut g = typed(budgets(3, 6));
        let t = g.declare_dense_log("mass", 2).unwrap();
        let rel = g.types.id("source");
        g.add_node(NodeKind::Event, prov("prefix")).unwrap();
        g.set_dense(0, t, &[0.0, -0.0]).unwrap();
        let region = g.open_region(budgets(3, 6)).unwrap();
        for _ in 1..=3 {
            g.add_node(NodeKind::Event, prov("row")).unwrap();
        }
        // Only the destination changes. Row 3 will become 2 before the
        // old owner 2 has been visited in first-write order.
        g.add_edge(3, rel, target, 1.0).unwrap();
        for n in (1..=3).rev() {
            g.set_dense(n, t, &[n as f64, f64::NEG_INFINITY]).unwrap();
        }
        let map = g.commit_region(&region, &[3]).unwrap();
        assert_eq!(map.get(3), Some(2));
        assert_eq!(map.get(target), Some(1));
        assert_eq!(map.get(3 - target), None);
        let rows = g.dense_rows(t).unwrap();
        assert_eq!(rows.len(), 3);
        for (i, n) in [0, 2, 1].into_iter().enumerate() {
            assert_eq!(rows.owner(i), Some(n));
            assert_eq!(rows.row_of(n), Some(i));
        }
        assert_eq!(rows.row(0)[1].to_bits(), (-0.0f64).to_bits());
        assert_eq!(rows.row(1), &[3.0, f64::NEG_INFINITY]);
        assert_eq!(rows.row(2), &[target as f64, f64::NEG_INFINITY]);
        assert!(g.dense(3, t).is_none());
        g.set_dense(1, t, &[0.0, 0.0]).unwrap();
        assert_eq!(g.dense_values(), 6);
        assert_eq!(g.dense_rows(t).unwrap().row(2), &[0.0, 0.0]);
    }
}
