//! Test-only metrics for sealed pairs of log probabilities from stock QLM.
//! No engine dependencies. No values from this process are fed back to QLM.
use std::io::{self, Read};

fn measure(n: u32, pairs: &[(f64, f64)]) -> (usize, f64, f64) {
    assert!((1..=3).contains(&n) && !pairs.is_empty());
    let target = f64::from(n) / 4.0;
    let (mut matched, mut error, mut mass) = (0, 0.0, 0.0);
    for &(a, b) in pairs {
        let (p, q) = (a.exp(), b.exp());
        let total = p + q;
        assert!(total > 0.0 && total <= 1.0 + 1e-12);
        let delta = (p / total - target).abs();
        matched += usize::from(delta < 1e-12);
        error += delta;
        mass += total;
    }
    (
        matched,
        error / pairs.len() as f64,
        mass / pairs.len() as f64,
    )
}

fn main() {
    let n = std::env::args().nth(1).unwrap().parse().unwrap();
    let mut input = String::new();
    io::stdin().take(4097).read_to_string(&mut input).unwrap();
    assert!(input.len() <= 4096);
    let pairs: Vec<_> = input
        .lines()
        .map(|line| {
            let (a, b) = line.split_once(' ').unwrap();
            (a.parse().unwrap(), b.parse().unwrap())
        })
        .collect();
    let (matched, error, mass) = measure(n, &pairs);
    println!("{matched} {error} {mass}");
}

#[test]
fn candidate_mass_and_conditional_share_are_distinct() {
    let (hits, error, mass) = measure(2, &[(0.125_f64.ln(), 0.125_f64.ln())]);
    assert_eq!((hits, error), (1, 0.0));
    assert!((mass - 0.25).abs() < 1e-12);
    let (hits, error, _) = measure(3, &[(0.25_f64.ln(), 0.75_f64.ln())]);
    assert_eq!(hits, 0);
    assert!((error - 0.5).abs() < 1e-12);
}

#[test]
#[should_panic]
fn absent_pair_is_not_a_distribution() {
    measure(1, &[(f64::NEG_INFINITY, f64::NEG_INFINITY)]);
}
