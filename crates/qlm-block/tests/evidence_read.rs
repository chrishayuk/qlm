//! The provenance-weighted evidence read (qlm_block::evidence_read):
//! - parity with an independent numpy reference written from the frozen contract text
//!   (fixtures/evidence_read.py, small random model data): the state, the evidence and the mixed distribution,
//!   over histories that cross the window, repeat words, cross sentence ends, mix origins and include the
//!   cleared word. Tolerance 1e-12 relative: the reference's matrix products are BLAS calls, the engine's are
//!   ordered sums;
//! - the history is read from the graph's Token nodes; a Token with no origin, and an origin with no weights,
//!   are refused;
//! - shape errors.

use qlm_block::evidence_read::{
    evidence, history, mix, state, EvidenceParams, EvidenceRead, Trust,
};
use qlm_block::state_read::{Projection, StateSpec};
use qlm_wgraph::{Graph, Mode, Predict, Provenance, StateBudgets};
use serde_json::Value;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/evidence_read.json")).unwrap()
}
fn f(v: &Value) -> Vec<f64> {
    (v.as_array().unwrap().iter())
        .map(|x| x.as_f64().unwrap())
        .collect()
}
fn n(v: &Value) -> usize {
    v.as_u64().unwrap() as usize
}

fn params(x: &Value) -> EvidenceParams {
    let t = &x["trust"];
    let buckets = x["edges"].as_array().unwrap().len() + 1;
    let groups = (x["groups"].as_array().unwrap().iter())
        .map(|g| Projection {
            row: (if g.get("base").is_some() {
                "block.base"
            } else {
                "block.read.story"
            })
            .into(),
            columns: (g.get("base")).map(|c| c.as_array().unwrap().iter().map(n).collect()),
            mean: f(&g["mean"]),
            matrix: f(&g["P"]),
        })
        .collect();
    EvidenceParams {
        words: n(&x["V"]),
        d: n(&x["D"]),
        vectors: f(&x["E"]),
        bias: f(&x["bias"]),
        rec: f(&x["rec"]),
        rec_word: f(&x["recw"]),
        word_free: f(&x["wfree"]),
        count: f(&x["cnt"]),
        gate: f(&x["gate"]),
        state_word: f(&x["sw"]),
        match1: f(&x["m1"]),
        match1_word: f(&x["m1w"]),
        match2: f(&x["m2"]),
        context: f(&x["ctx"]),
        topic: f(&x["top"]),
        topic_scale: f(&x["tsd"]),
        fades: f(&x["fades"]),
        scale: x["scale"].as_f64().unwrap(),
        floor: x["floor"].as_f64(),
        state_scale: f(&x["sst"]),
        edges: (x["edges"].as_array().unwrap().iter())
            .map(|e| e.as_i64().unwrap())
            .collect(),
        window: n(&x["window"]),
        end: n(&x["end"]) as u32,
        cleared: (x["cleared"].as_array().unwrap().iter())
            .map(|c| n(c) as u32)
            .collect(),
        trust: vec![
            (Mode::Observed, Trust::zero(buckets)),
            (
                Mode::Statistical,
                Trust {
                    recency: f(&t["tc"]),
                    count: f(&t["dcnt"]),
                    match1: f(&t["tm1"]),
                    match2: f(&t["tm2"]),
                    context: f(&t["tx"]),
                },
            ),
        ],
        state: StateSpec {
            leading: "block.x".into(),
            groups,
            scale: f(&x["zscale"]),
            single: true,
        },
    }
}

/// A graph whose Token nodes are `words`, each with its origin (`None`: no provenance).
fn graph(words: &[(u32, Option<Mode>)]) -> Graph {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 64,
        max_edges: 1,
        max_dense_values: 64,
    });
    for &(w, o) in words {
        let prior = g.current();
        g.add(w as i64);
        if let Some(before) = prior {
            let rel = g.types.id(qlm_wgraph::sequence::PRECEDES);
            g.add_edge(before, rel, g.current().unwrap(), 1.).unwrap();
        }
        if let Some(mode) = o {
            let n = *g.token_nodes().last().unwrap();
            g.set_provenance(n, origin(mode)).unwrap();
        }
    }
    g
}

fn origin(mode: Mode) -> Provenance {
    Provenance {
        mode,
        by: None,
        op: "test.push".into(),
    }
}

/// A position node carrying the block's rows.
fn position(g: &mut Graph, x: &[f64], base: &[f64], story: &[f64]) -> qlm_wgraph::basics::NodeId {
    let n = (g.add_node(qlm_wgraph::NodeKind::Result, origin(Mode::Statistical))).unwrap();
    for (name, row) in [
        ("block.x", x),
        ("block.base", base),
        ("block.read.story", story),
    ] {
        let t = g.declare_dense(name, row.len()).unwrap();
        g.set_dense(n, t, row).unwrap();
    }
    n
}

fn close(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let tol = 1e-12 * x.abs().max(y.abs()).max(1.0);
        assert!((x - y).abs() <= tol, "{what}[{i}]: {x} against {y}");
    }
}

#[test]
fn parity_with_the_independent_reference() {
    let x = fixture();
    let p = params(&x);
    p.check().unwrap();
    let cases = x["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 8);
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let words: Vec<(u32, Option<Mode>)> = (c["history"].as_array().unwrap().iter())
            .map(|u| (n(&u[0]) as u32, Mode::from_name(u[1].as_str().unwrap())))
            .collect();
        let g = graph(&words);
        let h = history(&g, p.end).unwrap();
        assert_eq!(h.uses.len(), words.len(), "{name}");
        // the position's rows are graph data: the read is handed the node and nothing else
        let mut g = g;
        let pos = position(&mut g, &f(&c["x"]), &f(&c["base"]), &f(&c["story"]));
        let st = state(&p, &g, pos).unwrap();
        close(&st, &f(&c["state"]), &format!("{name}: state"));
        let ev = evidence(&p, &h, &st).unwrap();
        close(&ev, &f(&c["evidence"]), &format!("{name}: evidence"));
        let out = mix(&p, &f(&c["lp"]), ev).unwrap();
        close(&out, &f(&c["out"]), &format!("{name}: out"));
        // a distribution: the reference's own running normaliser, so the sum is 1 to rounding
        let total: f64 = out.iter().map(|v| v.exp()).sum();
        assert!((total - 1.0).abs() < 1e-12, "{name}: sums to {total}");
    }
}

#[test]
fn the_history_is_the_graphs_token_nodes() {
    let end = 9;
    let g = graph(&[
        (4, Some(Mode::Observed)),
        (end, Some(Mode::Observed)),
        (4, Some(Mode::Statistical)),
        (5, Some(Mode::Statistical)),
    ]);
    let h = history(&g, end).unwrap();
    assert_eq!(h.sentences, 1);
    let got: Vec<_> = (h.uses.iter())
        .map(|u| (u.word, u.sentence, u.count, u.origin))
        .collect();
    assert_eq!(
        got,
        vec![
            (4, 0, 1, Mode::Observed),
            (end, 0, 1, Mode::Observed),
            (4, 1, 2, Mode::Statistical),
            (5, 1, 1, Mode::Statistical),
        ]
    );
}

#[test]
fn a_word_with_no_origin_and_an_origin_with_no_weights_are_refused() {
    let x = fixture();
    let p = params(&x);
    // no provenance on the Token node: the history itself is refused
    let g = graph(&[(4, Some(Mode::Observed)), (5, None)]);
    assert!(history(&g, p.end).unwrap_err().contains("no origin"));
    // every other origin has no row here: refused by name, at admission and at the read
    let st = vec![0.0; p.state_width()];
    for m in [
        Mode::Supplied,
        Mode::Acquired,
        Mode::Verified,
        Mode::UnverifiedNative,
    ] {
        assert!(p.accepts(Some(m)).unwrap_err().contains(m.name()));
        for words in [
            vec![(4, Some(m))],
            vec![(4, Some(Mode::Observed)), (5, Some(m))],
        ] {
            let h = history(&graph(&words), p.end).unwrap();
            assert!(evidence(&p, &h, &st).unwrap_err().contains(m.name()));
        }
    }
    assert!(p.accepts(None).is_err());
    assert!(p.accepts(Some(Mode::Observed)).is_ok());
    assert!(p.accepts(Some(Mode::Statistical)).is_ok());
}

#[test]
fn errors_and_limits() {
    let x = fixture();
    let p = params(&x);
    let bad = |f: &dyn Fn(&mut EvidenceParams)| {
        let mut q = p.clone();
        f(&mut q);
        q.check().is_err()
    };
    assert!(bad(&|q| q.bias.pop().map(|_| ()).unwrap()));
    assert!(bad(&|q| q.gate.push(0.0)));
    assert!(bad(&|q| q.window = 0));
    assert!(bad(&|q| q.edges = vec![0, 2, 2]));
    assert!(bad(&|q| q.trust.push((Mode::Observed, Trust::zero(6)))));
    assert!(bad(&|q| q.trust[1].1.count.pop().map(|_| ()).unwrap()));
    assert!(bad(&|q| q.state_scale[0] = 0.0));
    assert!(bad(&|q| q.cleared = vec![q.words as u32]));
    assert!(bad(&|q| q.end = q.words as u32));
    assert!(bad(&|q| q.state.scale.push(1.0)));
    assert!(bad(&|q| q.vectors[0] = f64::NAN));
    // a state of the wrong width, a word outside the vectors, a distribution narrower than the words
    let h = history(&graph(&[(4, Some(Mode::Observed))]), p.end).unwrap();
    assert!(evidence(&p, &h, &[0.0; 3]).is_err());
    let far = history(&graph(&[(99, Some(Mode::Observed))]), p.end).unwrap();
    assert!(evidence(&p, &far, &vec![0.0; p.state_width()]).is_err());
    assert!(mix(&p, &[0.0; 3], vec![0.0; p.words]).is_err());
    // a position node without the rows the state names
    let mut g = graph(&[]);
    let bare = (g.add_node(qlm_wgraph::NodeKind::Result, origin(Mode::Observed))).unwrap();
    assert!(state(&p, &g, bare).unwrap_err().contains("block.x"));
}

/// The operator's content id covers everything that changes what it computes: any array, any origin weight, the
/// window, the edges, the fades, the end and cleared words, the floor, the scale, and the state's rows, columns,
/// projections and precision. Equal model data has one id.
#[test]
fn the_content_id_covers_every_behaviour_affecting_item() {
    use qlm_block::cycle::Operator;
    use std::sync::Arc;
    let p = params(&fixture());
    let id = |q: &EvidenceParams| EvidenceRead::new(Arc::new(q.clone())).unwrap().content();
    let base = id(&p);
    assert_eq!(base, id(&p.clone()));
    let changes: Vec<(&str, Box<dyn Fn(&mut EvidenceParams)>)> = vec![
        ("vectors", Box::new(|q| q.vectors[1] += 1e-9)),
        ("bias", Box::new(|q| q.bias[0] += 1e-9)),
        ("rec", Box::new(|q| q.rec[0] += 1e-9)),
        ("rec_word", Box::new(|q| q.rec_word[0] += 1e-9)),
        ("word_free", Box::new(|q| q.word_free[0] += 1e-9)),
        ("count", Box::new(|q| q.count[0] += 1e-9)),
        ("gate", Box::new(|q| q.gate[0] += 1e-9)),
        ("state_word", Box::new(|q| q.state_word[0] += 1e-9)),
        ("match1", Box::new(|q| q.match1[0] += 1e-9)),
        ("match1_word", Box::new(|q| q.match1_word[0] += 1e-9)),
        ("match2", Box::new(|q| q.match2[0] += 1e-9)),
        ("context", Box::new(|q| q.context[0] += 1e-9)),
        ("topic", Box::new(|q| q.topic[0] += 1e-9)),
        ("topic_scale", Box::new(|q| q.topic_scale[0] += 1e-9)),
        ("fades", Box::new(|q| q.fades[0] += 1e-9)),
        ("scale", Box::new(|q| q.scale += 1e-9)),
        ("floor", Box::new(|q| q.floor = None)),
        ("floor value", Box::new(|q| q.floor = Some(-600.0))),
        ("state_scale", Box::new(|q| q.state_scale[0] += 1e-9)),
        ("edges", Box::new(|q| q.edges[4] = 9)),
        ("window", Box::new(|q| q.window += 1)),
        ("end", Box::new(|q| q.end -= 1)),
        ("cleared", Box::new(|q| q.cleared = vec![3])),
        ("trust value", Box::new(|q| q.trust[1].1.context[5] += 1e-9)),
        ("trust origin", Box::new(|q| q.trust[1].0 = Mode::Acquired)),
        ("trust rows", Box::new(|q| drop(q.trust.pop()))),
        (
            "state leading",
            Box::new(|q| q.state.leading = "block.other".into()),
        ),
        ("state single", Box::new(|q| q.state.single = false)),
        ("state scale", Box::new(|q| q.state.scale[0] += 1e-9)),
        (
            "projection row",
            Box::new(|q| q.state.groups[1].row = "block.read.primary".into()),
        ),
        (
            "projection columns",
            Box::new(|q| q.state.groups[0].columns = Some(vec![0, 1])),
        ),
        (
            "projection all columns",
            Box::new(|q| q.state.groups[1].columns = Some(vec![0, 1, 2, 3])),
        ),
        (
            "projection mean",
            Box::new(|q| q.state.groups[0].mean[0] += 1e-9),
        ),
        (
            "projection matrix",
            Box::new(|q| q.state.groups[0].matrix[0] += 1e-9),
        ),
    ];
    let mut seen = vec![base];
    for (name, change) in changes {
        let mut q = p.clone();
        change(&mut q);
        let got = id(&q);
        assert!(
            !seen.contains(&got),
            "{name}: the id did not change, or repeats another's"
        );
        seen.push(got);
    }
}

/// The read as the operator of a distribution step, run by the cycle driver: the output row equals the direct
/// computation, and the step reads nothing but the graph.
#[test]
fn the_read_runs_as_a_distribution_step_on_the_cycle() {
    use qlm_block::cycle::*;
    use std::sync::Arc;
    let x = fixture();
    let p = params(&x);
    let c = &x["cases"][6];
    let words: Vec<(u32, Option<Mode>)> = (c["history"].as_array().unwrap().iter())
        .map(|u| (n(&u[0]) as u32, Mode::from_name(u[1].as_str().unwrap())))
        .collect();
    let mut g = graph(&words);
    let t = CycleTypes::intern(&mut g, 2);
    let lp = f(&c["lp"]);
    let region = g
        .open_region(StateBudgets {
            max_nodes: 4,
            max_edges: 2,
            max_dense_values: 64,
        })
        .unwrap();
    let pos = position(&mut g, &f(&c["x"]), &f(&c["base"]), &f(&c["story"]));
    let (below, above) = (
        g.declare_dense("prediction/below", lp.len()).unwrap(),
        g.declare_dense("prediction/read", lp.len()).unwrap(),
    );
    g.set_dense(pos, below, &lp).unwrap();
    let read = EvidenceRead::new(Arc::new(p.clone())).unwrap();
    let steps = [DistributionStep {
        name: "read",
        from: "prediction/below",
        to: "prediction/read",
        op: &read,
    }];
    let seq = DistributionSteps::new(&steps);
    let test = |g: &Graph, _: &CycleTypes, r: &[qlm_wgraph::basics::NodeId], _: &Partial| match g
        .dense(r[0], g.types.get("prediction/read").unwrap())
    {
        Some(_) => Verdict::Accept,
        None => Verdict::Continue,
    };
    let region_budgets = StateBudgets {
        max_nodes: 2,
        max_edges: 2,
        max_dense_values: lp.len(),
    };
    let cfg = CycleConfig {
        search: qlm_block::cycle::Search::PROPOSAL,
        max_steps: 1,
        beam: 1,
        max_branches: 1,
        max_rejected_nodes: 0,
        max_expansions: [0, 0, 1],
        max_work: [0, 0, read.work()],
        kind_log_prior: [0.0; 3],
        step: StepBounds {
            region: region_budgets,
            invoke: InvokeBounds {
                top_caps: 0,
                max_operands: 0,
                max_bindings: 0,
                bindings: qlm_block::invoke::Bindings::Distinct,
            },
            effect: EffectBounds {
                top_effects: 0,
                max_bindings: 0,
                max_versions: 0,
                store_bits: 0,
                work: 0,
                region: region_budgets,
            },
            dense: DenseBounds {
                top_maps: 1,
                max_operands: 1,
            },
        },
    };
    let out = run_cycle(&mut g, &t, None, &[pos], &[], &[&seq], &test, &cfg, None).unwrap();
    assert_eq!(out.status, Status::Reached);
    let node = out.chains[0].results[0][0];
    let got = g.dense(node, above).unwrap().to_vec();
    close(&got, &f(&c["out"]), "the step's row");
    assert_eq!(out.work_by_kind[Kind::Dense.index()], read.work());
    g.discard_region(&region).unwrap();
    assert_eq!(g.open_regions(), 0);
    assert!(g.nodes_of(qlm_wgraph::NodeKind::Result).is_empty());
}

/// The state read is a general element: used by itself, on any node, its precision flag decides whether values
/// are rounded to single precision before the arithmetic, and a missing row or a column outside one is refused.
#[test]
fn a_state_read_stands_alone_and_its_precision_is_model_data() {
    let x = fixture();
    let p = params(&x);
    let c = &x["cases"][0];
    let mut g = graph(&[]);
    let pos = position(&mut g, &f(&c["x"]), &f(&c["base"]), &f(&c["story"]));
    let single = p.state.read(&g, pos).unwrap();
    let double = StateSpec {
        single: false,
        ..p.state.clone()
    }
    .read(&g, pos)
    .unwrap();
    assert_eq!(single.len(), double.len());
    assert_ne!(single, double, "the flag changes the values");
    let lead = f(&c["x"]);
    assert!(lead
        .iter()
        .zip(&single)
        .all(|(&a, &b)| a as f32 as f64 == b));
    assert!(lead.iter().zip(&double).all(|(a, b)| a == b));
    let mut bad = p.state.clone();
    bad.leading = "no.such.row".into();
    assert!(bad.read(&g, pos).unwrap_err().contains("no.such.row"));
    let mut bad = p.state.clone();
    bad.groups[0].columns.as_mut().unwrap()[0] = 100_000;
    assert!(bad.read(&g, pos).is_err());
    let mut bad = p.state.clone();
    bad.scale.pop();
    assert!(bad.check().is_err());
}

// Compare each application to its original arithmetic in outcome order.
// Use an unnormalised parent to distinguish a closed gate from an open
// proposal with no contributions.
#[test]
fn admitted_score_terms_preserve_floor_order_and_unaddressed_outcomes() {
    use qlm_block::{
        mix::{log_add_exp, log_linear},
        selected_read::Contribution,
        MaskTerm,
    };
    use qlm_wgraph::linalg::logsumexp;
    let bits = |row: &[f64]| row.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let normal = |row: &[f64]| {
        let z = logsumexp(row);
        row.iter().map(|&x| x - z).collect::<Vec<_>>()
    };
    let base = [-0., -4.2, -0.9, -19., -2.8];
    let mut mask = MaskTerm {
        mask: vec![false, true, false, true, false],
        g_unseen: 0.25,
        g_seen: 1.5,
        after_end: Some(4),
    };
    for pattern in 0..32 {
        let seen = (0..5).map(|i| pattern & (1 << i) != 0).collect::<Vec<_>>();
        let mut expected = base;
        let mut support = vec![];
        for i in [1usize, 3] {
            let term = if seen[i] { 1.5 } else { 0.25 };
            expected[i] += term;
            support.push((i as u32, term));
        }
        let actual = mask.apply(&base, &seen).unwrap();
        let gated = Contribution::additive(f64::from(u8::from(seen[4])))
            .settle(&base, &support)
            .unwrap();
        let row = if seen[4] {
            normal(&expected)
        } else {
            base.to_vec()
        };
        assert_eq!(bits(&actual), bits(&row));
        assert_eq!(bits(&gated), bits(&row));
    }
    mask.mask.fill(false);
    assert_eq!(
        bits(&mask.apply(&base, &[true; 5]).unwrap()),
        bits(&normal(&base))
    );
    assert_eq!(
        bits(&Contribution::additive(2.).settle(&base, &[]).unwrap()),
        bits(&base)
    );
    let p = [0., 0.2, 0.5, 0.1, 0.2];
    for strength in [-1.25, 0., 0.87] {
        let row = base
            .iter()
            .zip(p)
            .map(|(x, y)| x * 1.2 + strength * f64::max(y, 1e-18).ln())
            .collect::<Vec<_>>();
        assert_eq!(
            bits(&log_linear(&base, &p, 1.2, strength, 1e-18).unwrap()),
            bits(&normal(&row))
        );
    }
    let mut params = params(&fixture());
    params.cleared = vec![0, 1, 0];
    let evidence = (0..params.words)
        .map(|i| i as f64 * 0.087 - 0.45)
        .collect::<Vec<_>>();
    let lp = base
        .into_iter()
        .cycle()
        .take(params.words + 3)
        .collect::<Vec<_>>();
    let mut distinguishes_order = false;
    for scale in [-0.3, 0., 0.6, 1.25] {
        for floor in [None, Some(-3.), Some(-0.25)] {
            params.scale = scale;
            params.floor = floor;
            let mut expected = lp
                .iter()
                .map(|&x| floor.map_or(x, |f| x.max(f)) * (1. + scale))
                .collect::<Vec<_>>();
            for (i, &v) in evidence.iter().enumerate() {
                expected[i] += if i < 2 { 0. } else { v };
            }
            let z = expected.iter().copied().reduce(log_add_exp).unwrap();
            distinguishes_order |= z.to_bits() != logsumexp(&expected).to_bits();
            for x in &mut expected {
                *x -= z;
            }
            assert_eq!(
                bits(&mix(&params, &lp, evidence.clone()).unwrap()),
                bits(&expected)
            );
        }
    }
    assert!(distinguishes_order);
}

#[path = "dependencies/evidence_read.rs"]
mod dependencies;
