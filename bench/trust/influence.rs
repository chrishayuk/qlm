//! Retrospective evaluation only. No fitted weight or decision emitted.
//! Evaluate the same fixed interpolation grid on each frozen observed outcome.
use serde_json::{json, Value};
use std::{env, fs, path::Path};
fn evaluate(name: &str, pairs: impl Iterator<Item = (f64, f64)>) {
    let steps = [0., 0.25, 0.5, 0.75, 0.875, 1.];
    let mut total = [0.; 6];
    let mut slope = 0.;
    let mut n = 0;
    for (off, on) in pairs {
        assert!(off > 0. && on > 0.);
        n += 1;
        slope += (off / on - 1.) / std::f64::consts::LN_2;
        for (sum, scale) in total.iter_mut().zip(steps) {
            *sum -= ((1. - scale) * off + scale * on).log2();
        }
    }
    println!(
        "{}",
        json!({"name":name,"n":n,"a":steps,"bits":total.map(|v|v/n as f64),"slope_at_one":slope/n as f64})
    );
}
fn main() {
    let args: Vec<_> = env::args().collect();
    let root = Path::new(&args[1]);
    let b = root.join("v05");
    let file = fs::read_to_string(b.join("results.jsonl")).unwrap();
    let first: Value = serde_json::from_str(file.lines().next().unwrap()).unwrap();
    let g: [[f64; 18]; 8] = serde_json::from_value(first["source"]["context"].clone()).unwrap();
    let mut all = vec![];
    for record in file.lines().skip(1) {
        let info: Value = serde_json::from_str(record).unwrap();
        let name = info["book"].as_str().unwrap();
        let data = fs::read_to_string(b.join(format!("{name}.full"))).unwrap();
        let mut pairs = vec![];
        for line in data.lines().skip(1024) {
            let e: Value = serde_json::from_str(line).unwrap();
            let p: [f64; 18] = serde_json::from_value(e[6].clone()).unwrap();
            let w = &g[e[4].as_u64().unwrap() as usize];
            let full: f64 = (0..18).map(|i| p[i] * w[i]).sum();
            let cut: f64 = (0..18).map(|i| p[if i < 10 { i } else { 3 }] * w[i]).sum();
            pairs.push((cut, full));
        }
        evaluate(name, pairs.iter().copied());
        all.extend(pairs);
    }
    evaluate("warm", all.into_iter());
    for p in args.iter().skip(2) {
        let input = fs::read_to_string(p).unwrap();
        let pairs = input.lines().skip(1).map(|s| {
            let v: Value = serde_json::from_str(s).unwrap();
            let prob = |j: usize| (-v[6][j][0].as_f64().unwrap()).exp2();
            (prob(2), prob(1))
        });
        evaluate(Path::new(p).file_stem().unwrap().to_str().unwrap(), pairs);
    }
}
