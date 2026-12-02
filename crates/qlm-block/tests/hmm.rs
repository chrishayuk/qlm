//! Contracts of the HMM of contextual roles: the forward pass, the next-token distribution, the
//! role block's filter and Baum-Welch's scaled forward pass are one filter; Baum-Welch does not
//! decrease the likelihood and is deterministic for a given chunk size.

use qlm_block::*;

const K: usize = 4;
const V1: usize = 9;

fn hmm(seed: u64) -> Hmm {
    let mut s = seed;
    let mut pos =
        |n: usize| -> Vec<f64> { (0..n).map(|_| bench_data::lcg(&mut s) + 0.6).collect() };
    let norm = |mut x: Vec<f64>, cols: usize| {
        for row in x.chunks_mut(cols) {
            let z: f64 = row.iter().sum();
            row.iter_mut().for_each(|a| *a /= z);
        }
        x
    };
    let pi = norm(pos(K), K);
    let a = norm(pos(K * K), K);
    let e = norm(pos(K * V1), V1);
    Hmm::new(K, V1, pi, a, e)
}

/// Sentences of words 0..V1-1, each ending with END (V1 - 1).
fn sentences(n: usize, seed: u64) -> Vec<Vec<usize>> {
    (0..n)
        .map(|i| bench_data::sentence(3 + i % 7, V1 - 1, seed + i as u64))
        .collect()
}

#[test]
fn the_forward_pass_and_the_next_token_distribution_agree() {
    let h = hmm(1);
    let ids = &sentences(1, 5)[0];
    let f = h.forward(ids);
    assert_eq!(f.posteriors.len(), ids.len());
    for (t, &y) in ids.iter().enumerate() {
        let d = h.full_dist(&ids[..t]);
        assert!((d.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((d[y] - f.probs[t]).abs() < 1e-15, "position {t}");
        assert!((f.posteriors[t].iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
    let ll: f64 = f.probs.iter().map(|p| p.ln()).sum();
    assert_eq!(h.log_likelihood(std::slice::from_ref(ids)), ll);
}

#[test]
fn the_filter_step_is_the_forward_pass() {
    let h = hmm(2);
    let ids = &sentences(1, 8)[0];
    let f = h.forward(ids);
    let (mut pred, mut post) = (h.pi.clone(), vec![0.0; K]);
    for (t, &y) in ids.iter().enumerate() {
        assert_eq!(h.filter_step(&mut pred, &mut post, y), f.probs[t]);
        assert_eq!(post, f.posteriors[t]);
    }
}

#[test]
fn baum_welch_does_not_decrease_the_likelihood_and_is_deterministic() {
    let sents = sentences(40, 3);
    let mut h = hmm(4);
    let mut prev = f64::NEG_INFINITY;
    for _ in 0..5 {
        let ll = h.baum_welch_step(&sents, 7);
        assert!(ll >= prev - 1e-9, "{ll} < {prev}");
        prev = ll;
    }
    let mut h2 = hmm(4);
    for _ in 0..5 {
        h2.baum_welch_step(&sents, 7);
    }
    assert_eq!((h.pi, h.a, h.e), (h2.pi, h2.a, h2.e));
}
