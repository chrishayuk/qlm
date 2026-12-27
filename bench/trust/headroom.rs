//! Independent post-evaluation diagnostic. No model files or decision outputs.
use serde_json::{json, Value};
use std::{env, fs};
fn main() {
    for path in env::args().skip(1) {
        let text = fs::read_to_string(&path).unwrap();
        let mut it = text.lines();
        let header: Value = serde_json::from_str(it.next().unwrap()).unwrap();
        let gate: [[f64; 15]; 8] = serde_json::from_value(header["fit"]["graph"].clone()).unwrap();
        let mut sums = [0.; 5];
        let mut change = [0; 3];
        let mut biggest = [(-1e30, 0usize); 2];
        let mut n = 0;
        for (i, row) in it.enumerate() {
            let (g, new, z, p, _, _, loss): (
                usize,
                bool,
                f64,
                [f64; 15],
                Value,
                Value,
                Vec<[f64; 2]>,
            ) = serde_json::from_str(row).unwrap();
            let on = loss[1][0];
            let off = loss[2][0];
            let mut best = off;
            let mut single = off;
            if !new {
                let w = &gate[g];
                let scale = 1. - loss[1][1];
                let base = w[0] * p[0] / (1. - z)
                    + w.iter()
                        .enumerate()
                        .skip(1)
                        .map(|(j, x)| x * p[if j >= 7 { 3 } else { j }])
                        .sum::<f64>();
                let check = (0..8).map(|j| w[j + 7] * (p[j + 7] - p[3])).sum::<f64>();
                assert!((((base + check) * scale).log2() + on).abs() < 1e-9);
                assert!(((base * scale).log2() + off).abs() < 1e-9);
                let mut sum = 0.;
                let mut max = 0f64;
                for j in 0..8 {
                    let delta = w[j + 7] * (p[j + 7] - p[3]);
                    max = max.max(delta);
                    sum += delta.max(0.);
                }
                best = -((base + sum) * scale).log2();
                single = -((base + max) * scale).log2();
            }
            for (v, x) in sums.iter_mut().zip([off, on, on.min(off), single, best]) {
                *v += x
            }
            let gap = off - on;
            change[if gap > 1e-10 {
                0
            } else if gap < -1e-10 {
                1
            } else {
                2
            }] += 1;
            for (v, x) in biggest.iter_mut().zip([gap, -gap]) {
                if x > v.0 {
                    *v = (x, i)
                }
            }
            n += 1;
        }
        assert_eq!(n, 12288);
        println!(
            "{}",
            json!({"size":header["size"],"seed":header["seed"],"bits":sums.map(|x|x/n as f64),"change":change,"extremes":biggest})
        );
    }
}
