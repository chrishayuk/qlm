//! Story execution: a StorySession (incremental) against each sentence run whole by the block,
//! seeded sampling, limits, refusals and reset.

use qlm_block::bench_data;
use qlm_block::maths::logsumexp;
use qlm_block::story::StoryError;
use qlm_block::*;
use std::sync::Arc;

fn model() -> Model {
    bench_data::model(bench_data::Sizes::SMALL, false, 21)
}

/// Every token's log-probability (nats), each sentence run whole ([`Model::run`]) and normalised.
fn full(m: &Model, story: &[Vec<usize>]) -> Vec<f64> {
    let v1 = m.v1();
    let mut out = Vec::new();
    for s in story {
        let pv = m.run(s, &Policy::Threshold);
        for (t, &y) in s.iter().enumerate() {
            let z = &pv.z[t * v1..(t + 1) * v1];
            out.push(z[y] - logsumexp(z));
        }
    }
    out
}

fn story(v: usize, seed: u64) -> Vec<Vec<usize>> {
    (0..5)
        .map(|k| {
            let mut s = bench_data::sentence(4 + (k * 3) % 7, v, seed + k as u64);
            if s.len() > 4 {
                s[3] = s[1]; // a repeat within the sentence
            }
            s
        })
        .collect()
}

const LIMITS: StoryLimits = StoryLimits { max_tokens: 1000 };

#[test]
fn a_session_reproduces_the_full_path_bit_for_bit() {
    let m = model();
    let st = story(m.v, 3);
    let full = full(&m, &st);
    let mut s = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
    let inc: Vec<f64> = st.iter().flatten().map(|&t| s.push(t).unwrap()).collect();
    assert_eq!(inc, full);
    assert_eq!(s.tokens(), full.len());
    assert_eq!(s.total_logp(), Some(full.iter().sum()));
    // an owning session gives the same
    let shared = Arc::new(m.clone());
    let mut o = StorySession::new(shared, Policy::Threshold, LIMITS).unwrap();
    let own: Vec<f64> = st.iter().flatten().map(|&t| o.push(t).unwrap()).collect();
    assert_eq!(own, full);
}

#[test]
fn each_sentence_is_the_block() {
    let m = model();
    let st = story(m.v, 5);
    let full = full(&m, &st);
    let per_sentence: Vec<f64> = st
        .iter()
        .flat_map(|s| m.run(s, &Policy::Threshold).logp)
        .collect();
    for (a, b) in full.iter().zip(&per_sentence) {
        assert!((a - b).abs() < 1e-13, "{a} vs {b}");
    }
}

#[test]
fn seeded_sampling_is_inverse_cdf_and_reproducible() {
    let m = model();
    let draws: Vec<f64> = (0..60)
        .map(|i| ((i * 37 % 101) as f64 + 0.5) / 101.0)
        .collect();
    let run = || {
        let mut s = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
        for &t in &story(m.v, 9)[0] {
            s.push_unscored(t).unwrap();
        }
        let mut out = Vec::new();
        for &u in &draws {
            let lp = s.next_log_probs();
            let mut acc = 0.0;
            let want = lp
                .iter()
                .position(|l| {
                    acc += l.exp();
                    u < acc
                })
                .unwrap_or(lp.len() - 1);
            let t = s.sample(u);
            assert_eq!(t, want);
            s.push(t).unwrap();
            out.push(t);
        }
        let ends = out.iter().filter(|t| **t == m.end()).count();
        (out, ends)
    };
    let (a, b) = (run(), run());
    assert_eq!(a, b);
    assert!(a.1 > 0, "generation crossed sentence boundaries");
    // the distribution is normalised
    let s = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
    let total: f64 = s.next_log_probs().iter().map(|l| l.exp()).sum();
    assert!((total - 1.0).abs() < 1e-12);
}

#[test]
fn refusals_change_nothing_and_reset_restarts() {
    let m = model();
    let st = story(m.v, 11);
    let flat: Vec<usize> = st.iter().flatten().copied().collect();
    let mut s = StorySession::new(&m, Policy::Threshold, StoryLimits { max_tokens: 8 }).unwrap();
    for &t in &flat[..8] {
        s.push(t).unwrap();
    }
    let before = s.next_log_probs();
    assert_eq!(s.push(flat[8]), Err(StoryError::Full { max_tokens: 8 }));
    assert_eq!(
        s.push(m.v + 1),
        Err(StoryError::Token {
            tok: m.v + 1,
            end: m.v
        })
    );
    assert_eq!(
        s.push_unscored(m.v + 1).unwrap_err(),
        StoryError::Token {
            tok: m.v + 1,
            end: m.v
        }
    );
    assert_eq!(s.next_log_probs(), before);
    assert_eq!(s.history().len(), 8);
    s.reset().unwrap();
    let fresh = StorySession::new(&m, Policy::Threshold, StoryLimits { max_tokens: 8 }).unwrap();
    assert_eq!(s.next_log_probs(), fresh.next_log_probs());
    assert_eq!((s.tokens(), s.history().len()), (0, 0));
    assert!(StorySession::new(&m, Policy::Explicit(vec![]), LIMITS).is_err());
}

#[test]
fn a_prompt_appended_unscored_conditions_like_a_scored_one() {
    let m = model();
    let st = story(m.v, 13);
    let mut a = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
    let mut b = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
    for &t in st[..2].iter().flatten() {
        a.push(t).unwrap();
        b.push_unscored(t).unwrap();
    }
    assert_eq!(a.next_log_probs(), b.next_log_probs());
    assert_eq!(b.total_logp(), None);
    assert!(a.total_logp().is_some());
}

#[test]
fn the_readout_input_gives_the_block_logits_and_changes_nothing() {
    // engine requirement 13: readout_input() is the vector the readout multiplies to give base_logits()
    {
        let m = model();
        let st = story(m.v, 11);
        let full = full(&m, &st);
        let mut s = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
        let mut inc = Vec::new();
        for &t in st.iter().flatten() {
            let x = s.readout_input();
            assert_eq!(x.len(), m.readout.din);
            assert_eq!(m.readout.logits(&x, 1), s.base_logits());
            assert_eq!(s.readout_input(), x, "repeatable before a push");
            inc.push(s.push(t).unwrap());
        }
        // reading states does not change the scores
        assert_eq!(inc, full);
    }
}

#[test]
fn the_readout_input_is_the_same_whether_logits_were_asked_first() {
    let m = model();
    let st = story(m.v, 13);
    let (mut a, mut b) = (
        StorySession::new(&m, Policy::Threshold, LIMITS).unwrap(),
        StorySession::new(&m, Policy::Threshold, LIMITS).unwrap(),
    );
    for &t in st.iter().flatten() {
        let _ = a.base_logits();
        assert_eq!(a.readout_input(), b.readout_input());
        a.push(t).unwrap();
        b.push(t).unwrap();
    }
}
