//! The general combination ([`qlm_wgraph::Combination`]) reproduces, bit for bit, two mechanisms
//! that have their own code: the HMM's forward filter (a recurrence over a sparse input,
//! normalised) and the interaction block (a factorised product of a state with itself).

use qlm_block::bench_data::lcg;
use qlm_block::hmm::Hmm;
use qlm_block::interact::{Interaction, InteractionParts};
use qlm_wgraph::*;

fn rand(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| lcg(&mut s)).collect()
}

fn rows(n: usize, width: usize, seed: u64) -> Vec<f64> {
    let mut x: Vec<f64> = rand(n * width, seed).iter().map(|x| x + 0.5).collect();
    for r in x.chunks_mut(width) {
        let s: f64 = r.iter().sum();
        r.iter_mut().for_each(|x| *x /= s);
    }
    x
}

fn on(input: usize, map: Option<Matrix>) -> Projection {
    Projection { input, map }
}

#[test]
fn the_forward_filter_is_two_combinations() {
    let (k, v1) = (7, 23);
    let (pi, a, e) = (rows(1, k, 1), rows(k, k, 2), rows(k, v1, 3));
    let emit: Vec<f64> = (0..v1 * k).map(|i| e[(i % k) * v1 + i / k]).collect();
    // posterior = predictive ⊙ the token's emissions, normalised; the next predictive = posterior A
    let update = Combination::new(CombinationParts {
        inputs: vec![k, v1],
        width: k,
        constant: None,
        terms: vec![Term::Product {
            left: on(0, None),
            right: on(1, Some(Matrix::new(v1, k, emit).unwrap())),
            out: None,
        }],
        to_distribution: true,
    })
    .unwrap();
    let advance = Combination::new(CombinationParts {
        inputs: vec![k],
        width: k,
        constant: None,
        terms: vec![Term::Linear(on(
            0,
            Some(Matrix::new(k, k, a.clone()).unwrap()),
        ))],
        to_distribution: false,
    })
    .unwrap();
    let ids: Vec<usize> = (0..200).map(|i| (i * i + 3) % v1).collect();
    let want = Hmm::new(k, v1, pi.clone(), a, e).forward(&ids).posteriors;
    let mut pred = pi;
    for (t, &y) in ids.iter().enumerate() {
        let token = [(y, 1.0)];
        let post = update
            .apply(&[Input::Dense(&pred), Input::Sparse(&token)])
            .unwrap();
        assert_eq!(post, want[t], "step {t}");
        pred = advance.apply(&[Input::Dense(&post)]).unwrap();
    }
}

#[test]
fn the_interaction_block_is_one_product_term() {
    let (din, rank, dout) = (12, 5, 8);
    let (p, r, o) = (
        rand(din * rank, 1),
        rand(din * rank, 2),
        rand(rank * dout, 3),
    );
    let (mu, sd) = (rand(din, 4), rows(1, din, 5));
    let m = |r, c, d: &[f64]| Some(Matrix::new(r, c, d.to_vec()).unwrap());
    let c = Combination::new(CombinationParts {
        inputs: vec![din],
        width: dout,
        constant: None,
        terms: vec![Term::Product {
            left: on(0, m(din, rank, &p)),
            right: on(0, m(din, rank, &r)),
            out: m(rank, dout, &o),
        }],
        to_distribution: false,
    })
    .unwrap();
    let block = Interaction::new(InteractionParts {
        din,
        rank,
        dout,
        at: 0,
        mu: mu.clone(),
        sd: sd.clone(),
        p,
        r,
        o,
    })
    .unwrap();
    for i in 0..50 {
        let x = rand(din, 100 + i);
        let s: Vec<f64> = (0..din).map(|j| (x[j] - mu[j]) / sd[j]).collect();
        assert_eq!(c.apply(&[Input::Dense(&s)]).unwrap(), block.output(&x));
    }
}
