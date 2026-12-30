//! A model with a table of learned read values of its own: reads return its rows instead of the embedding's.

mod common;

use common::reopened::reopened;
use qlm_block::bench_data::{self, lcg};
use qlm_block::*;

#[test]
fn a_value_table_comes_back_and_decides_what_a_read_returns() {
    let plain = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let (rows, d) = (plain.embed.rows(), plain.d());
    let words: Vec<String> = (0..plain.v).map(|i| format!("w{i}")).collect();
    let mut s = 5;
    let vals: Vec<f64> = (0..rows * d).map(|_| lcg(&mut s)).collect();
    let with = |vals: &[f64]| {
        let mut m = plain.clone();
        m.values = Some(Embeddings::dense(d, vals.to_vec()));
        reopened(&m, &Sections::default(), &words)
    };
    let got = with(&vals).unwrap().model;
    for k in 0..rows {
        assert_eq!(
            got.value_table().row(k),
            vals[k * d..(k + 1) * d].to_vec(),
            "reads take the model's value table"
        );
    }
    // the read differs from the embedding read, everything else (addressing, routes) unchanged
    let seq = bench_data::sentence(10, plain.v, 4);
    let (a, b) = (
        got.run(&seq, &Policy::Threshold),
        plain.run(&seq, &Policy::Threshold),
    );
    assert_eq!(a.routes, b.routes);
    assert_ne!(a.logp, b.logp);
    // refusals: a row too few, non-finite
    assert!(with(&vals[..(rows - 1) * d]).is_err());
    let mut bad = vals.clone();
    bad[7] = f64::NAN;
    assert!(with(&bad).is_err());
}
