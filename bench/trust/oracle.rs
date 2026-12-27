//! Evaluation only, takes frozen observations and weights. Returns no predictions or masks.
use serde_json::{json, Value};
use std::{env, fs, path::Path};
fn main() {
    let a: Vec<_> = env::args().collect();
    assert_eq!(a.len(), 2);
    let b = Path::new(&a[1]);
    let text = fs::read_to_string(b.join("results.jsonl")).unwrap();
    let f: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    let gates: [[f64; 18]; 8] = serde_json::from_value(f["source"]["context"].clone()).unwrap();
    for line in text.lines().skip(1) {
        let book: Value = serde_json::from_str(line).unwrap();
        let name = book["book"].as_str().unwrap();
        let data = fs::read_to_string(b.join(format!("{name}.full"))).unwrap();
        let mut bits = [0.; 12];
        let mut uses = [0; 8];
        let mut n = 0;
        let mut positive = [0.; 8];
        for row in data.lines().skip(1024) {
            let r: Value = serde_json::from_str(row).unwrap();
            let p: [f64; 18] = serde_json::from_value(r[6].clone()).unwrap();
            let w = &gates[r[4].as_u64().unwrap() as usize];
            let base: f64 = (0..18).map(|i| w[i] * p[if i < 10 { i } else { 3 }]).sum();
            let on: f64 = (0..18).map(|i| w[i] * p[i]).sum();
            let mut best = [base; 9];
            for mask in 0u32..256 {
                let q: f64 = (0..18)
                    .map(|i| {
                        w[i] * p[if i < 10 || mask & (1 << (i - 10)) != 0 {
                            i
                        } else {
                            3
                        }]
                    })
                    .sum();
                let c = mask.count_ones() as usize;
                best[c] = best[c].max(q);
            }
            for i in 1..9 {
                best[i] = best[i].max(best[i - 1]);
            }
            let mut closed = base;
            for i in 0..8 {
                let d = w[i + 10] * (p[i + 10] - p[3]);
                if d > 1e-12 * base {
                    uses[i] += 1;
                    positive[i] += ((base + d) / base).log2();
                }
                closed += d.max(0.);
            }
            assert!((closed / best[8] - 1.).abs() < 1e-10);
            for (i, q) in [base, on, on.max(base)].into_iter().chain(best).enumerate() {
                bits[i] -= q.log2();
            }
            n += 1;
        }
        assert_eq!(n, 2048);
        for x in &mut bits {
            *x /= n as f64
        }
        assert!((bits[1] - book["results"]["context"]["bits"].as_f64().unwrap()).abs() < 1e-10);
        assert!((bits[0] - book["results"]["cut"]["bits"].as_f64().unwrap()).abs() < 1e-10);
        println!(
            "{}",
            json!({"book":name,"n":n,"cut":bits[0],"full":bits[1],"switch":bits[2],"cap":bits[3..].to_vec(),"positive":uses,"single_gain_vs_cut":positive})
        );
    }
}
