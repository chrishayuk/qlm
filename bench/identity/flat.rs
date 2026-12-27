//! Comparator only. Never supplies scores to QLM. Same column substitution as v0.4.
use std::{hint::black_box, time::Instant};
fn loss(v: &[u64]) -> u64 {
    v.iter()
        .map(|&x| -f64::from_bits(x).log2())
        .sum::<f64>()
        .to_bits()
}
fn win(scores: &[u64]) -> [u64; 2] {
    let (i, &l) = scores.iter().enumerate().min_by_key(|p| p.1).unwrap();
    [i as u64, l]
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let r: Vec<Vec<f64>> = serde_json::from_slice(&std::fs::read(&args[1]).unwrap()).unwrap();
    let expected: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&args[2]).unwrap()).unwrap();
    let repeat: usize = args[3].parse().unwrap();
    let n = r[0].len();
    assert!(n <= 67 && r.len() <= 6000 && (1..=100).contains(&repeat));
    let inputs = (0..n)
        .map(|i| r.iter().map(|row| row[i].to_bits()).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let t = Instant::now();
    let mut sums: Vec<_> = inputs.iter().map(|c| loss(c)).collect();
    let original = win(&sums);
    assert_eq!(serde_json::json!(original), expected["base"]);
    let prep = t.elapsed().as_nanos();
    let mut ns = 0;
    let mut cached = 0;
    for i in 0..n {
        let next = (i + 1) % n;
        let col = inputs[next].clone();
        for _ in 0..repeat {
            let start = Instant::now();
            let old = sums[i];
            sums[i] = loss(black_box(&col.clone()));
            let w = black_box(win(&sums));
            sums[i] = old;
            ns += start.elapsed().as_nanos();
            assert_eq!(serde_json::json!(w), expected["all"][i]["winner"]);
            assert_eq!(win(&sums), original);
            let start = Instant::now();
            sums[i] = black_box(sums[next]);
            let reused = black_box(win(&sums));
            sums[i] = old;
            cached += start.elapsed().as_nanos();
            assert_eq!(w, reused);
            assert_eq!(win(&sums), original);
        }
    }
    println!(
        "{}",
        serde_json::json!({"probes":n*repeat,"prep_ns":prep,"rerun_ns":ns,"reuse_ns":cached})
    );
}
