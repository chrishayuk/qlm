//! `StorySession::log_probs_from`: the story corrections applied to caller-supplied sentence
//! logits. Parity with every correction enabled (cache, trigger, in-sentence repeats, signed
//! redistribution and the sentence-opening operator): supplying the block's logits plus a bias
//! vector b equals running a model whose readout bias is shifted by b. Refusals: length and
//! non-finite values, leaving the session unchanged.

mod common;

use common::{memory, PARAMS};
use qlm_block::bench_data::{self, lcg};
use qlm_block::story::{Opening, StoryError};
use qlm_block::*;

const LIMITS: StoryLimits = StoryLimits { max_tokens: 1000 };

fn model(opening: bool) -> Model {
    let mut m = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let mut mem = memory(m.v1(), PARAMS, 17);
    if opening {
        let mut s = 3;
        let delta: Vec<f64> = (0..m.v1()).map(|_| 2.0 * lcg(&mut s)).collect();
        mem = mem
            .with_opening(Some(Opening {
                delta,
                weight: 0.8,
                source: "test".into(),
            }))
            .unwrap();
    }
    m.story = Some(mem);
    m
}

fn story(v: usize) -> Vec<Vec<usize>> {
    (0..5)
        .map(|k| {
            let mut s = bench_data::sentence(4 + (k * 3) % 7, v, 9 + k as u64);
            if s.len() > 4 {
                s[3] = s[1]; // an in-sentence repeat
            }
            s
        })
        .collect()
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn given_logits_match_a_model_with_a_shifted_readout_bias_under_every_correction() {
    let m = model(true);
    let mut s = 11;
    let b: Vec<f64> = (0..m.v1()).map(|_| 3.0 * lcg(&mut s)).collect();
    let mut shifted = m.clone();
    let din = shifted.readout.din;
    let v1 = shifted.readout.v1;
    for (w, d) in shifted.readout.w[din * v1..].iter_mut().zip(&b) {
        *w += d;
    }
    let mut a = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
    let mut o = StorySession::new(&shifted, Policy::Threshold, LIMITS).unwrap();
    let (mut worst, mut steps, mut openings) = (0.0f64, 0, 0);
    for sent in story(m.v) {
        for t in sent.iter().copied().chain([m.end()]) {
            let z: Vec<f64> = a.base_logits().iter().zip(&b).map(|(x, d)| x + d).collect();
            let got = a.log_probs_from(z).unwrap();
            worst = worst.max(max_diff(&got, &o.next_log_probs()));
            if a.state().current().is_empty() && steps > 0 {
                openings += 1;
            }
            // the session's own distribution is the corrections of its own logits, bit for bit
            assert_eq!(
                a.next_log_probs(),
                a.log_probs_from(a.base_logits()).unwrap()
            );
            a.push(t).unwrap();
            o.push(t).unwrap();
            steps += 1;
        }
    }
    assert!(worst < 1e-12, "max |difference| {worst}");
    assert!(openings >= 4, "the opening operator was exercised");
}

#[test]
fn every_correction_changes_the_distribution() {
    // the parity above is not vacuous: with story memory the result differs from a plain
    // normalisation of the same logits, and the opening operator acts at a sentence start
    let (m, plain) = (model(true), model(false));
    let mut a = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
    let mut p = StorySession::new(&plain, Policy::Threshold, LIMITS).unwrap();
    let st = story(m.v);
    for &t in st[0].iter().chain([m.end()].iter()) {
        a.push(t).unwrap();
        p.push(t).unwrap();
    }
    let z = a.base_logits();
    let lse = z.iter().map(|x| x.exp()).sum::<f64>().ln();
    let softmax: Vec<f64> = z.iter().map(|x| x - lse).collect();
    let (with, without) = (
        a.log_probs_from(z.clone()).unwrap(),
        p.log_probs_from(z).unwrap(),
    );
    assert!(max_diff(&with, &softmax) > 1e-3, "story corrections act");
    assert!(
        max_diff(&with, &without) > 1e-3,
        "the opening operator acts"
    );
}

#[test]
fn the_result_is_a_distribution_and_ignores_a_constant_shift() {
    let m = model(true);
    let mut a = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
    for &t in &story(m.v)[0][..3] {
        a.push(t).unwrap();
    }
    let z = a.base_logits();
    let lp = a.log_probs_from(z.clone()).unwrap();
    let total: f64 = lp.iter().map(|x| x.exp()).sum();
    assert!((total - 1.0).abs() < 1e-12);
    let up = a
        .log_probs_from(z.iter().map(|x| x + 250.0).collect())
        .unwrap();
    assert!(max_diff(&lp, &up) < 1e-9);
}

#[test]
fn without_story_memory_it_is_the_normalised_logits() {
    let m = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let a = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
    let z: Vec<f64> = (0..m.v1()).map(|i| (i % 5) as f64 * 0.3).collect();
    let lse = z.iter().map(|x| x.exp()).sum::<f64>().ln();
    let lp = a.log_probs_from(z.clone()).unwrap();
    assert!(lp
        .iter()
        .zip(&z)
        .all(|(l, x)| (l - (x - lse)).abs() < 1e-12));
}

#[test]
fn wrong_lengths_and_non_finite_values_are_refused_and_change_nothing() {
    let m = model(true);
    let mut a = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
    a.push(story(m.v)[0][0]).unwrap();
    let before = a.next_log_probs();
    let v1 = m.v1();
    for len in [0, v1 - 1, v1 + 1] {
        assert_eq!(
            a.log_probs_from(vec![0.0; len]),
            Err(StoryError::Logits { len, v1 })
        );
    }
    for (i, bad) in [
        (0, f64::NAN),
        (5, f64::INFINITY),
        (v1 - 1, f64::NEG_INFINITY),
    ] {
        let mut z = vec![0.0; v1];
        z[i] = bad;
        assert_eq!(a.log_probs_from(z), Err(StoryError::NonFinite { index: i }));
    }
    assert_eq!(a.next_log_probs(), before);
    assert!(StoryError::Logits { len: 3, v1 }
        .to_string()
        .contains("3 logits"));
}
