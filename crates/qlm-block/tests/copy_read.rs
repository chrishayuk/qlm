//! The gated copy read (engine requirement 28) against an independent numpy reference written from the contract
//! text (`tests/fixtures/copy_read.py`): texts with no candidate, repeats, spelled followers, a prompt followed by
//! generated words, gates that open and gates that stay closed. The reference takes every matrix product as an
//! ordered sum, as the engine does, so the comparison is **bit for bit**.

#[path = "cases/flat_copy.rs"]
mod flat_copy;
use qlm_block::copy_read::{address, mix, project, settle, CopyParams, CopyRead, Reading};
use qlm_block::evidence_read::{History, Use};
use qlm_block::state::Mode;
use serde_json::Value;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/copy_read.json")).unwrap()
}

fn nums(v: &Value) -> Vec<f64> {
    (v.as_array().unwrap().iter()).map(num).collect()
}

/// A float of the fixture: its IEEE-754 bit pattern, written as an integer.
/// The read as the reference makes it: it tells words apart by id, the unknown one included.
fn read(
    p: &CopyParams,
    h: &History,
    q: &[Vec<f64>],
    evidence: &[f64],
    running: &[f64],
) -> Result<Option<Reading>, String> {
    let words: Vec<_> = h.uses.iter().map(|u| Some(u.word)).collect();
    let expected = flat_copy::read(p, h, &words, q, evidence, running)?;
    // Exercise the public graph read, including every field of the numpy
    // fixture. Only this test uses a distinct form per vocabulary id.
    use qlm_block::state::{Graph, NodeKind, Provenance, StateBudgets};
    let n = h.uses.len();
    let mut g = Graph::new();
    g.set_state_budgets(StateBudgets {
        max_nodes: n + 1,
        max_edges: n + 2,
        max_dense_values: p.a * n + running.len() + evidence.len(),
    });
    let at = g.declare_dense(&p.row("address"), p.a).unwrap();
    let next = g.types.id(qlm_block::state::sequence::PRECEDES);
    let form = g.types.id(qlm_block::lexical::FORM);
    let mut forms = std::collections::BTreeMap::new();
    let mut previous = None;
    let origin = |mode| Provenance {
        mode,
        op: "fixture".into(),
        by: None,
    };
    for (u, row) in h.uses.iter().zip(q) {
        g.add(u.word.into());
        let token = g.current().unwrap();
        g.set_provenance(token, origin(u.origin)).unwrap();
        if let Some(node) = previous {
            g.add_edge(node, next, token, 1.).unwrap();
            g.set_dense(token, at, row).unwrap();
        }
        let f = *forms
            .entry(u.word)
            .or_insert_with(|| g.add_node(NodeKind::Form, origin(u.origin)).unwrap());
        g.add_edge(token, form, f, 1.).unwrap();
        previous = Some(token);
    }
    if let Some(last) = previous {
        let rt = g.declare_dense(&p.row("running"), running.len()).unwrap();
        g.set_dense(last, rt, running).unwrap();
    }
    let position = g.add_node(NodeKind::Goal, origin(Mode::Observed)).unwrap();
    let engine = CopyRead::new(std::sync::Arc::new(p.clone()))?;
    let revision = g.mutation_revision();
    assert!(engine
        .reading(&g, position)
        .unwrap_err()
        .to_string()
        .contains("position has no row"));
    assert_eq!(g.mutation_revision(), revision);
    let et = g.declare_dense_log(&p.evidence_row, p.words).unwrap();
    g.set_dense(position, et, evidence).unwrap();
    let revision = g.mutation_revision();
    if expected.is_some() {
        assert_eq!(
            engine.reading(&g, position).unwrap_err(),
            qlm_block::occurrence::ReadError::Graph(
                qlm_block::state::StateError::OccurrenceNotPrepared
            )
        );
        assert_eq!(g.mutation_revision(), revision);
    }
    use qlm_block::cycle::Operator;
    g.prepare_runs(qlm_block::lexical::FORM, engine.occurrences().unwrap())
        .map_err(|e| format!("{e:?}"))?;
    let revision = g.mutation_revision();
    let actual = engine.reading(&g, position)?;
    assert_eq!(g.mutation_revision(), revision);
    assert_eq!(actual, expected);
    Ok(actual)
}

fn num(v: &Value) -> f64 {
    f64::from_bits(v.as_u64().unwrap())
}

fn params(x: &Value) -> CopyParams {
    let n = |k: &str| x[k].as_u64().unwrap() as usize;
    let f = |k: &str| num(&x[k]);
    CopyParams {
        words: n("V"),
        unknown: n("unknown") as u32,
        sources: vec![Mode::Observed],
        state: n("S"),
        mean: nums(&x["mean"]),
        projection: nums(&x["projection"]),
        k: n("K"),
        address: nums(&x["address"]),
        a: n("A"),
        feature_mean: nums(&x["feature_mean"]),
        feature_scale: nums(&x["feature_scale"]),
        gate: nums(&x["gate"]),
        logit_clip: f("logit_clip"),
        threshold: f("threshold"),
        rates: nums(&x["rates"]),
        delta_clip: f("delta_clip"),
        copy_floor: f("copy_floor"),
        entropy_floor: f("entropy_floor"),
        tiny: f("tiny"),
        max_words: 64,
        state_row: "block.x".into(),
        evidence_row: "prediction/names".into(),
        label: "copy".into(),
        fitted_under: qlm_block::copy_read::COPY_READ_SEMANTICS.into(),
    }
}

fn same(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{what}[{i}]: {x} against {y}");
    }
}

fn history(words: &[(u32, Mode)], end: u32) -> History {
    let mut h = History::default();
    for &(word, origin) in words {
        let count = h.uses.iter().filter(|u| u.word == word).count() + 1;
        h.uses.push(Use {
            word,
            sentence: h.sentences,
            count,
            origin,
        });
        h.sentences += usize::from(word == end);
    }
    h
}

#[test]
fn bit_identical_to_the_independent_reference() {
    let x = fixture();
    let p = params(&x);
    p.check().unwrap();
    let end = x["end"].as_u64().unwrap() as u32;
    let (mut acted, mut quiet, mut none) = (0, 0, 0);
    for c in x["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let words: Vec<(u32, Mode)> = (c["words"].as_array().unwrap().iter())
            .map(|w| {
                let o = match w[1].as_str().unwrap() {
                    "observed" => Mode::Observed,
                    _ => Mode::Statistical,
                };
                (w[0].as_u64().unwrap() as u32, o)
            })
            .collect();
        let (mut z, mut q): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (Vec::new(), Vec::new());
        let mut running = vec![0.0; p.rates.len()];
        let mut before: Option<(Option<Reading>, Vec<f64>)> = None;
        for (i, s) in c["steps"].as_array().unwrap().iter().enumerate() {
            let what = format!("{name}, step {i}");
            // the word is known: the read made before it settles the running evidences
            if let Some((r, ev)) = &before {
                running = settle(&p, r.as_ref(), words[i].0, ev, &running).unwrap();
            }
            same(&running, &nums(&s["running"]), &format!("{what}: running"));
            let zj = project(&p, &nums(&s["state"])).unwrap();
            same(&zj, &nums(&s["projection"]), &format!("{what}: projection"));
            q.push(match z.last() {
                Some(b) => address(&p, &zj, b).unwrap(),
                None => Vec::new(),
            });
            z.push(zj);
            same(&q[i], &nums(&s["address"]), &format!("{what}: address"));
            let ev = nums(&s["evidence"]);
            let row = nums(&s["row"]);
            let r = read(&p, &history(&words[..=i], end), &q, &ev, &running).unwrap();
            match (&r, s["reading"].is_null()) {
                (None, true) => none += 1,
                (Some(r), false) => {
                    let w = &s["reading"];
                    let places: Vec<usize> = (w["places"].as_array().unwrap().iter())
                        .map(|j| j.as_u64().unwrap() as usize)
                        .collect();
                    assert_eq!(r.places, places, "{what}: places");
                    same(
                        &r.weights,
                        &nums(&w["weights"]),
                        &format!("{what}: weights"),
                    );
                    let copy = w["copy"].as_array().unwrap();
                    assert_eq!(r.copy.len(), copy.len(), "{what}: copied words");
                    for (a, b) in r.copy.iter().zip(copy) {
                        assert_eq!(
                            u64::from(a.0),
                            b[0].as_u64().unwrap(),
                            "{what}: copied word"
                        );
                        same(&[a.1], &[num(&b[1])], &format!("{what}: copy mass"));
                    }
                    same(
                        &r.features,
                        &nums(&w["features"]),
                        &format!("{what}: features"),
                    );
                    same(&[r.gate], &[num(&w["gate"])], &format!("{what}: gate"));
                    if r.gate > p.threshold {
                        acted += 1;
                    } else {
                        quiet += 1;
                    }
                }
                _ => panic!("{what}: a reading on one side only"),
            }
            let out = mix(&p, r.as_ref(), &row).unwrap();
            same(&out, &nums(&s["out"]), &format!("{what}: output"));
            if !r.as_ref().is_some_and(|r| r.gate > p.threshold) {
                same(
                    &out,
                    &row,
                    &format!("{what}: a closed gate passes the row through"),
                );
            }
            before = Some((r, ev));
        }
    }
    // the fixture exercises all three outcomes
    assert_eq!(acted, x["acts"].as_u64().unwrap() as usize);
    assert_eq!(quiet, x["quiet"].as_u64().unwrap() as usize);
    assert!(acted > 0 && quiet > 0 && none > 0);
}

#[test]
fn generated_and_spelled_words_are_never_copied() {
    let x = fixture();
    let p = params(&x);
    let q = |n: usize| -> Vec<Vec<f64>> { (0..n).map(|i| vec![i as f64 * 0.1; p.a]).collect() };
    let ev = vec![-(p.words as f64).ln(); p.words];
    let run = vec![0.0; p.rates.len()];
    let o = Mode::Observed;
    let s = Mode::Statistical;
    // followers: place 1 is followed by a generated word, place 2 by the unknown word, place 3 by an observed one
    let words = [(3, o), (4, o), (5, s), (p.unknown, o), (6, o), (7, o)];
    let r = read(&p, &history(&words, 11), &q(6), &ev, &run)
        .unwrap()
        .unwrap();
    assert_eq!(r.places, [3, 4]);
    assert!(r.copy.iter().all(|c| c.0 == 6 || c.0 == 7));
    // an origin the section does not list is not a source
    let words = [
        (3, o),
        (4, o),
        (5, Mode::Supplied),
        (6, Mode::Supplied),
        (7, Mode::Supplied),
    ];
    assert_eq!(
        read(&p, &history(&words, 11), &q(5), &ev, &run).unwrap(),
        None
    );
    // with no reading the running evidences do not move
    assert_eq!(
        settle(&p, None, 3, &ev, &[0.25, -1.0]).unwrap(),
        [0.25, -1.0]
    );
}

#[test]
fn malformed_inputs_and_model_data_are_refused() {
    let x = fixture();
    let p = params(&x);
    let h = history(&[(3, Mode::Observed); 4], 11);
    let q: Vec<Vec<f64>> = (0..4).map(|_| vec![0.0; p.a]).collect();
    let ev = vec![-1.0; p.words];
    let run = vec![0.0; p.rates.len()];
    assert!(read(&p, &h, &q[..3], &ev, &run)
        .unwrap_err()
        .contains("address rows"));
    let ids = [Some(3); 3];
    assert!(flat_copy::read(&p, &h, &ids, &q, &ev, &run)
        .unwrap_err()
        .contains("one identity per word"));
    assert!(read(&p, &h, &q, &ev[1..], &run).is_err());
    assert!(read(&p, &h, &q, &ev, &run[1..]).is_err());
    let mut short = q.clone();
    short[2] = Vec::new();
    assert!(read(&p, &h, &short, &ev, &run)
        .unwrap_err()
        .contains("no address row"));
    assert!(project(&p, &[0.0; 2]).is_err());
    assert!(address(&p, &[0.0; 1], &[0.0; 1]).is_err());
    let r = read(&p, &h, &q, &ev, &run).unwrap().unwrap();
    assert!(settle(&p, Some(&r), p.words as u32, &ev, &run).is_err());
    let open = Reading { gate: 0.9, ..r };
    assert!(mix(&p, Some(&open), &ev[1..]).is_err());
    for bad in [
        CopyParams {
            sources: vec![],
            ..p.clone()
        },
        CopyParams {
            gate: p.gate[1..].to_vec(),
            ..p.clone()
        },
        CopyParams {
            unknown: p.words as u32,
            ..p.clone()
        },
        CopyParams {
            copy_floor: 0.0,
            ..p.clone()
        },
        CopyParams {
            threshold: f64::NAN,
            ..p.clone()
        },
        CopyParams {
            fitted_under: "copy-read/2".into(),
            ..p.clone()
        },
        CopyParams {
            fitted_under: "qlm-block/copy-read/".into(),
            ..p.clone()
        },
    ] {
        assert!(bad.check().is_err());
    }
}

#[path = "dependencies/copy_read.rs"]
mod dependencies;
