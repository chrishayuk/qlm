//! The span copy channel (qlm_block::span_copy):
//! - parity with the numpy reference (fixtures/span_copy.json, q-lm-arch v6/eptr_backend.py
//!   run unchanged on synthetic data): every output distribution to 1e-12, for the candidate
//!   configuration (two reads, sharpness gate, zero-sum, prefix excluded) and variants (three
//!   reads with recency and carry, log-linear; no gate with γ_hi; γ_hi with a single-span gate);
//! - contracts of the successive read: softmax addressing, the gate, ρ-discounted second read,
//!   seen tokens, spans marked read; storage of spans; zero-sum mass;
//! - errors and limits.

use qlm_block::span_copy::successive_read;
use qlm_block::{Apply, FirstGate, LaterReads, SpanCopyConfig, SpanCopySession, SpanReadConfig};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

fn base_lp(pos: usize, v: usize) -> Vec<f64> {
    let raw: Vec<f64> = (0..v)
        .map(|j| 3.0 * (0.37 * j as f64 + 0.1 * pos as f64).sin())
        .collect();
    let lz = qlm_block::readout::logsumexp(&raw);
    raw.iter().map(|x| x - lz).collect()
}

fn config_from(f: &Value, c: &Value) -> SpanCopyConfig {
    let v = f["vocab"].as_u64().unwrap() as usize;
    let (end, unk, dot) = (
        f["end"].as_u64().unwrap() as usize,
        f["unk"].as_u64().unwrap() as usize,
        f["dot"].as_u64().unwrap() as usize,
    );
    SpanCopyConfig {
        salience: f["salience"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect(),
        query: (0..v).map(|w| w != unk && w < end).collect(),
        skip: (0..v).map(|w| w == unk || w == dot).collect(),
        end: end as u32,
        read: SpanReadConfig {
            hops: c["hops"].as_u64().unwrap() as usize,
            rho: c["rho"].as_f64().unwrap(),
            recency: c["recency"].as_f64().unwrap(),
            gate: if c["sharp"].as_bool().unwrap() {
                FirstGate::Sharpness {
                    single: c["k1_gate"].as_f64().unwrap(),
                    later: LaterReads::Renormalised,
                }
            } else {
                FirstGate::Off
            },
        },
        gamma: c["gamma"].as_f64().unwrap(),
        gamma_hi: c["gamma_hi"].as_f64(),
        exclude_prefix: c["kv"].as_bool().unwrap(),
        carry: c["carry"].as_bool().unwrap(),
        apply: if c["zerosum"].as_bool().unwrap() {
            Apply::ZeroSum
        } else {
            Apply::LogLinear
        },
    }
}

#[test]
fn sessions_match_the_reference() {
    let f: Value = serde_json::from_str(include_str!("fixtures/span_copy.json")).unwrap();
    let v = f["vocab"].as_u64().unwrap() as usize;
    let docs = f["docs"].as_array().unwrap();
    for (name, c) in f["configs"].as_object().unwrap() {
        let cfg = config_from(&f, c);
        let mut worst = 0.0f64;
        for (doc, run) in docs.iter().zip(c["runs"].as_array().unwrap()) {
            let mut s = SpanCopySession::new(cfg.clone(), 1000).unwrap();
            for (pos, (t, want)) in doc
                .as_array()
                .unwrap()
                .iter()
                .zip(run.as_array().unwrap())
                .enumerate()
            {
                let out = s.next_log_probs(&base_lp(pos, v));
                for (a, b) in out.iter().zip(want.as_array().unwrap()) {
                    worst = worst.max((a - b.as_f64().unwrap()).abs());
                }
                s.push(t.as_u64().unwrap() as u32).unwrap();
            }
        }
        assert!(worst < 1e-12, "{name}: max |diff| {worst}");
    }
}

// ---- contracts ----

fn sets(v: &[&[u32]]) -> Vec<BTreeSet<u32>> {
    v.iter().map(|s| s.iter().copied().collect()).collect()
}

fn rc(hops: usize, gate: FirstGate) -> SpanReadConfig {
    SpanReadConfig {
        hops,
        rho: 0.5,
        recency: 0.0,
        gate,
    }
}

#[test]
fn single_read_is_a_softmax_of_matches() {
    let spans = sets(&[&[1, 2], &[3], &[1, 3]]);
    let q = BTreeMap::from([(1, 1.0), (3, 0.5)]);
    let seen = q.keys().copied().collect();
    let r = successive_read(
        &spans,
        q,
        seen,
        vec![false; 3],
        &[1.0; 5],
        &rc(1, FirstGate::Off),
    );
    let m = [1.0f64, 0.5, 1.5];
    let z: f64 = m.iter().map(|x| (x - 1.5).exp()).sum();
    for (t, x) in r.total.iter().zip(m) {
        assert!((t - (x - 1.5).exp() / z).abs() < 1e-15);
    }
    assert_eq!(r.gate, 0.0);
}

#[test]
fn the_gate_scales_a_diffuse_first_read() {
    let spans = sets(&[&[1], &[1]]);
    let q = BTreeMap::from([(1, 1.0)]);
    let g = FirstGate::Sharpness {
        single: 1.0,
        later: LaterReads::Renormalised,
    };
    let r = successive_read(
        &spans,
        q.clone(),
        BTreeSet::new(),
        vec![false; 2],
        &[1.0; 3],
        &rc(1, g),
    );
    assert_eq!(r.gate, 0.0, "two equal spans: maximal entropy");
    assert_eq!(r.total, vec![0.0, 0.0]);
    let one = sets(&[&[1], &[2]]);
    let r = successive_read(
        &one,
        q,
        BTreeSet::new(),
        vec![false; 2],
        &[1.0; 3],
        &rc(1, g),
    );
    assert_eq!(r.gate, 1.0, "one matched span");
    assert_eq!(r.total, vec![1.0, 0.0]);
}

#[test]
fn second_read_follows_what_the_first_found() {
    // the query finds span 0 (tokens 1, 2); token 2, new, finds span 1 at weight rho
    let spans = sets(&[&[1, 2], &[2, 5], &[6]]);
    let q = BTreeMap::from([(1, 1.0)]);
    let seen = BTreeSet::from([1]);
    let r = successive_read(
        &spans,
        q,
        seen.clone(),
        vec![false; 3],
        &[1.0; 7],
        &rc(2, FirstGate::Off),
    );
    assert!(
        (r.total[0] - 1.0).abs() < 1e-15,
        "span 0 read once (marked read)"
    );
    assert!((r.total[1] - 0.5).abs() < 1e-15);
    assert_eq!(r.total[2], 0.0);
    // a span marked read is not addressed
    let q = BTreeMap::from([(1, 1.0)]);
    let r = successive_read(
        &spans,
        q,
        seen,
        vec![true, false, false],
        &[1.0; 7],
        &rc(2, FirstGate::Off),
    );
    assert_eq!(r.total, vec![0.0, 0.0, 0.0]);
}

fn cfg(apply: Apply) -> SpanCopyConfig {
    SpanCopyConfig {
        salience: vec![1.0; 8],
        query: (0..8).map(|w| w < 7).collect(),
        skip: (0..8).map(|w| w == 6).collect(),
        end: 7,
        read: rc(
            2,
            FirstGate::Sharpness {
                single: 1.0,
                later: LaterReads::Renormalised,
            },
        ),
        gamma: 2.0,
        gamma_hi: None,
        exclude_prefix: true,
        carry: false,
        apply,
    }
}

#[test]
fn spans_are_stored_without_skipped_tokens() {
    let mut s = SpanCopySession::new(cfg(Apply::ZeroSum), 100).unwrap();
    for t in [1, 2, 6, 7, 6, 7, 3, 7] {
        s.push(t).unwrap();
    }
    assert_eq!(
        s.spans(),
        &[vec![1, 2], vec![3]],
        "an all-skipped span is not stored"
    );
}

#[test]
fn zero_sum_keeps_the_remembered_mass() {
    let mut s = SpanCopySession::new(cfg(Apply::ZeroSum), 100).unwrap();
    for t in [1, 2, 7, 4, 5, 7, 1] {
        s.push(t).unwrap();
    }
    let lp = vec![(1.0f64 / 8.0).ln(); 8];
    let out = s.next_log_probs(&lp);
    let r = [1usize, 2, 4, 5];
    let mass = |x: &[f64]| r.iter().map(|&w| x[w].exp()).sum::<f64>();
    assert!((mass(&out) - mass(&lp)).abs() < 1e-12);
    assert_eq!(out[0], lp[0], "outside the remembered tokens: unchanged");
    assert!(out[2] > out[4], "the addressed span's token gains");
    assert!(out[1] < out[2], "the query's own token is not boosted");
    let s2 = SpanCopySession::new(cfg(Apply::LogLinear), 100).unwrap();
    assert_eq!(s2.next_log_probs(&lp), lp, "no spans: unchanged");
}

// ---- errors and limits ----

#[test]
fn errors_and_limits() {
    let mut c = cfg(Apply::ZeroSum);
    c.query.pop();
    assert!(SpanCopySession::new(c, 10).is_err());
    let mut c = cfg(Apply::ZeroSum);
    c.end = 8;
    assert!(SpanCopySession::new(c, 10).is_err());
    let mut c = cfg(Apply::ZeroSum);
    c.read.hops = 0;
    assert!(SpanCopySession::new(c, 10).is_err());
    let mut c = cfg(Apply::ZeroSum);
    c.read.gate = FirstGate::Sharpness {
        single: 2.0,
        later: LaterReads::Scaled,
    };
    assert!(SpanCopySession::new(c, 10).is_err());
    let mut c = cfg(Apply::ZeroSum);
    c.salience[0] = f64::NAN;
    assert!(SpanCopySession::new(c, 10).is_err());
    let mut s = SpanCopySession::new(cfg(Apply::ZeroSum), 1).unwrap();
    assert!(s.push(9).is_err());
    s.push(1).unwrap();
    assert!(s.push(2).is_err(), "budget");
}

#[test]
fn the_gate_at_uniform_weights_rounds_as_numpy_does() {
    // 1 - H / log k at k equal weights is a rounding residue; numpy's pairwise sums give
    // 1.11e-16 at k = 28 (so the reference reads a second time) and 0 at k = 31
    let g = FirstGate::Sharpness {
        single: 1.0,
        later: LaterReads::Renormalised,
    };
    for (k, want) in [(28usize, 1.1102230246251565e-16), (31, 0.0)] {
        let spans: Vec<BTreeSet<u32>> = (0..k).map(|_| BTreeSet::from([1])).collect();
        let q = BTreeMap::from([(1, 1.0)]);
        let r = successive_read(
            &spans,
            q,
            BTreeSet::new(),
            vec![false; k],
            &[1.0; 3],
            &rc(1, g),
        );
        assert_eq!(r.gate, want, "k = {k}");
    }
    let a: Vec<f64> = (0..300)
        .map(|i| 0.1 * (i % 7) as f64 + 1e-3 * i as f64)
        .collect();
    assert_eq!(qlm_block::span_copy::read::pairwise_sum(&a), 134.55);
}

fn chain(k: usize, later: LaterReads) -> Vec<f64> {
    // k spans {1, 10 + i}: the query {1} addresses them uniformly; what it finds (10 + i) is new
    let spans: Vec<BTreeSet<u32>> = (0..k).map(|i| BTreeSet::from([1, 10 + i as u32])).collect();
    let q = BTreeMap::from([(1, 1.0)]);
    let g = FirstGate::Sharpness { single: 1.0, later };
    successive_read(
        &spans,
        q,
        BTreeSet::from([1]),
        vec![false; k],
        &[1.0; 64],
        &rc(2, g),
    )
    .total
}

#[test]
fn later_reads_renormalised_jump_at_a_rounding_residue() {
    // the reference: at k = 28 the residue +1.1e-16 seeds a full second read (rho / k per
    // span); at k = 31 the gate rounds to 0 and nothing is read
    let t28 = chain(28, LaterReads::Renormalised);
    assert!(t28.iter().all(|&t| (t - 0.5 / 28.0).abs() < 1e-12));
    assert!(chain(31, LaterReads::Renormalised)
        .iter()
        .all(|&t| t == 0.0));
}

#[test]
fn later_reads_scaled_are_continuous_at_gate_zero() {
    // scaled by the gate, the same residue adds about 1e-16 of weight, not a read
    assert!(chain(28, LaterReads::Scaled)
        .iter()
        .all(|&t| t.abs() < 1e-17));
    assert!(chain(31, LaterReads::Scaled).iter().all(|&t| t == 0.0));
    // two spans whose matches differ by d: the gate is O(d^2), and so is everything read
    let spans = sets(&[&[1, 5], &[2, 6], &[5, 6, 7]]);
    let run = |d: f64, later| {
        let g = FirstGate::Sharpness { single: 1.0, later };
        let q = BTreeMap::from([(1, 1.0), (2, 1.0 + d)]);
        successive_read(
            &spans,
            q,
            BTreeSet::from([1, 2]),
            vec![false; 3],
            &[1.0; 8],
            &rc(2, g),
        )
    };
    let mut prev = f64::INFINITY;
    for d in [1e-1, 1e-2, 1e-3, 1e-4] {
        let s = run(d, LaterReads::Scaled);
        let mass: f64 = s.total.iter().sum();
        assert!(
            mass < prev && mass <= 2.0 * s.gate,
            "d {d}: mass {mass}, gate {}",
            s.gate
        );
        prev = mass;
        let r = run(d, LaterReads::Renormalised);
        assert!(
            r.total[2] > 0.5 / 3.0 - 1e-3,
            "the reference's second read stays near rho / 3 (three spans, near uniform)"
        );
    }
    assert!(prev < 1e-7);
}

#[test]
fn later_reads_agree_without_scaling() {
    // one matched span (first read not scaled; the single-span gate only sets strength), and
    // a gate of 1: both modes are the same read
    let spans = sets(&[&[1, 2], &[2, 5], &[6]]);
    for single in [1.0, 0.6] {
        let r: Vec<Vec<f64>> = [LaterReads::Renormalised, LaterReads::Scaled]
            .into_iter()
            .map(|later| {
                let g = FirstGate::Sharpness { single, later };
                successive_read(
                    &spans,
                    BTreeMap::from([(1, 1.0)]),
                    BTreeSet::from([1]),
                    vec![false; 3],
                    &[1.0; 7],
                    &rc(2, g),
                )
                .total
            })
            .collect();
        assert_eq!(r[0], r[1]);
        assert!((r[0][1] - 0.5).abs() < 1e-15);
    }
}
