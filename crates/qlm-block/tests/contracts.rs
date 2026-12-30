//! Contracts of the embedding-native block on a synthetic model (no data needed):
//! intervention equals a full re-run of the modified model; sparse and dense storage agree; matched
//! slots ranked by the model's own relevance reproduce the threshold route; intervention recomputes
//! only the invalidated stages.

use qlm_block::*;

#[path = "common/array_reader.rs"]
mod array_reader;
use array_reader::scores;

fn model(memory: bool, seed: u64) -> Model {
    bench_data::model(bench_data::Sizes::SMALL, memory, seed)
}

fn sentence(n: usize, v: usize, seed: u64) -> Vec<usize> {
    bench_data::sentence(n, v, seed)
}

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tol, "{x} vs {y}");
    }
}

#[test]
fn threshold_routes_have_the_fitted_rule() {
    let m = model(true, 1);
    let seq = sentence(25, m.v, 2);
    let tr = m.run(&seq, &Policy::Threshold);
    let mut some = 0;
    for (t, r) in tr.routes.iter().enumerate() {
        assert!(r.len() <= 4);
        if t < 2 {
            assert!(r.is_empty());
        }
        let sc = scores(&m, &seq, t, &m.relevance);
        let pos: f64 = r.iter().map(|s| sc[s.node]).sum();
        for (i, s) in r.iter().enumerate() {
            assert!(s.node + 1 < t && sc[s.node] > 0.0);
            assert!((s.weight - sc[s.node] / (pos + 1.0)).abs() < 1e-15);
            if i > 0 {
                assert!(sc[r[i - 1].node] >= sc[s.node]);
            }
        }
        some += !r.is_empty() as usize;
    }
    assert!(
        some > 10,
        "the synthetic model should read at most positions"
    );
}

#[test]
fn matched_slots_keep_count_and_weights() {
    let m = model(true, 3);
    let seq = sentence(30, m.v, 4);
    let t0 = m.run(&seq, &Policy::Threshold);
    // ranked by the model's own relevance: identical routes
    let same = m.run(&seq, &Policy::Matched(m.relevance.clone()));
    assert_eq!(same.routes, t0.routes);
    assert_eq!(same.logp, t0.logp);
    // ranked by another relevance: same counts and weights, different nodes
    let mut s = 99;
    let other = Relevance {
        m: (0..16).map(|_| bench_data::lcg(&mut s)).collect(),
        bb: [0.0, 0.1, -0.1, 0.2],
        qb: None,
    };
    let mt = m.run(&seq, &Policy::Matched(other));
    let mut changed = 0;
    for (a, b) in mt.routes.iter().zip(&t0.routes) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x.weight, y.weight);
            changed += (x.node != y.node) as usize;
        }
    }
    assert!(changed > 0);
    assert_eq!(Eval::of(&mt).mass, Eval::of(&t0).mass);
    assert_eq!(Eval::of(&mt).reads, Eval::of(&t0).reads);
    assert_eq!(Eval::of(&mt).covered, Eval::of(&t0).covered);
}

#[test]
fn sparse_and_dense_embeddings_agree_exactly() {
    for ffn in [false, true] {
        let m = model(ffn, 5);
        let sp = m.clone().with_sparse_embeddings();
        assert!(sp.embed.is_sparse() && sp.embed.nnz() < m.embed.nnz());
        let seq = sentence(20, m.v, 6);
        let a = m.run(&seq, &Policy::Threshold);
        let b = sp.run(&seq, &Policy::Threshold);
        assert_eq!(a.logp, b.logp);
        assert_eq!(a.x, b.x);
    }
}

#[test]
fn slot_intervention_equals_a_full_rerun() {
    for ffn in [false, true] {
        let m = model(ffn, 7);
        let seq = sentence(24, m.v, 8);
        let tr = m.run(&seq, &Policy::Threshold);
        let t = (2..seq.len())
            .rev()
            .find(|&t| !tr.routes[t].is_empty() && t > 6)
            .unwrap();
        let occ = tr.routes[t][0].node;
        let node = (0..t - 1)
            .find(|j| tr.routes[t].iter().all(|s| s.node != *j))
            .unwrap();
        let rp = m.intervene(
            &tr,
            &[Intervention::ReplaceSlot {
                pos: t,
                slot: 0,
                node,
            }],
        );
        let mut routes = tr.routes.clone();
        routes[t][0].node = node;
        let full = m.run(&seq, &Policy::Explicit(routes));
        close(&rp.logp, &full.logp, 1e-12);
        assert_eq!(rp.positions, vec![t]);
        assert_eq!(rp.recomputed[Stage::Read as usize], 1);
        assert_eq!(rp.recomputed[Stage::Transform as usize], ffn as usize);
        assert_eq!(rp.recomputed[Stage::Decode as usize], 1);
        // the batched alternatives agree with intervention, and include the occupant at its base value
        let (nodes, lps) = m.slot_alternatives(&tr, t, 0);
        let i = nodes.iter().position(|&j| j == node).unwrap();
        assert!((lps[i] - full.logp[t]).abs() < 1e-12);
        let o = nodes.iter().position(|&j| j == occ).unwrap();
        assert!((lps[o] - tr.logp[t]).abs() < 1e-12);
        for s in tr.routes[t].iter().skip(1) {
            assert!(
                !nodes.contains(&s.node),
                "a node in another slot is not an alternative"
            );
        }
    }
}

#[test]
fn memory_and_decoder_interventions_equal_a_full_rerun() {
    let m = model(true, 9);
    let seq = sentence(22, m.v, 10);
    let tr = m.run(&seq, &Policy::Threshold);
    // a memory value: only positions where that key was active are recomputed
    let key = tr.act[5].as_ref().unwrap().keys[0];
    let value: Vec<f64> = (0..m.d()).map(|i| 0.3 * i as f64 - 0.4).collect();
    let rp = m.intervene(
        &tr,
        &[Intervention::MemoryValue {
            key,
            value: value.clone(),
        }],
    );
    let mut m2 = m.clone();
    m2.memory.as_mut().unwrap().vals[key * m.d()..(key + 1) * m.d()].copy_from_slice(&value);
    close(&rp.logp, &m2.run(&seq, &Policy::Threshold).logp, 1e-12);
    let active = tr
        .act
        .iter()
        .filter(|a| a.as_ref().unwrap().keys.contains(&key))
        .count();
    assert_eq!(rp.recomputed[Stage::Transform as usize], active);
    assert_eq!(rp.recomputed[Stage::Read as usize], 0);
    // a memory key
    let kv: Vec<f64> = tr.x[3 * m.width()..3 * m.width() + 2 * m.d()].to_vec();
    let rp = m.intervene(
        &tr,
        &[Intervention::MemoryKey {
            key: 2,
            value: kv.clone(),
        }],
    );
    let mut m3 = m.clone();
    m3.memory.as_mut().unwrap().set_key(2, &kv);
    close(&rp.logp, &m3.run(&seq, &Policy::Threshold).logp, 1e-12);
    // a decoder column: decode only
    let col: Vec<f64> = (0..m.width() + 1).map(|i| 0.1 * i as f64).collect();
    let rp = m.intervene(
        &tr,
        &[Intervention::DecoderColumn {
            class: 3,
            column: col.clone(),
        }],
    );
    let mut m4 = m.clone();
    for (k, c) in col.iter().enumerate() {
        m4.readout.w[k * m.v1() + 3] = *c;
    }
    close(&rp.logp, &m4.run(&seq, &Policy::Threshold).logp, 1e-12);
    assert_eq!(
        rp.recomputed[Stage::Read as usize] + rp.recomputed[Stage::Transform as usize],
        0
    );
    assert_eq!(rp.recomputed[Stage::Decode as usize], seq.len());
}

#[test]
fn evaluation_is_deterministic_and_additive() {
    let m = model(true, 11);
    let seqs: Vec<Vec<usize>> = (0..40)
        .map(|i| sentence(5 + i % 17, m.v, 100 + i as u64))
        .collect();
    let a = m.evaluate(&seqs, &Policy::Threshold);
    assert_eq!(a, m.evaluate(&seqs, &Policy::Threshold));
    let mut b = Eval::default();
    for s in &seqs {
        b.add(&Eval::of(&m.run(s, &Policy::Threshold)));
    }
    assert_eq!(a, b);
}
