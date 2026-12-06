//! A learned value table in a checkpoint (`values/1`): reads return its rows instead of the
//! embedding's; it and the requirement come together; the shape and finiteness are checked.

mod common;

use common::story_ck::{checkpoint, load, tmp};
use common::{memory, PARAMS};
use qlm_block::bench_data::{self, lcg};
use qlm_block::*;
use qlm_format::Array;
use serde_json::json;

#[test]
fn a_value_table_round_trips_and_needs_its_requirement() {
    let dir = tmp("values");
    let base = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let mem = memory(base.v1(), PARAMS, 13);
    let (rows, d) = (base.embed.rows(), base.d());
    let mut s = 5;
    let vals: Vec<f64> = (0..rows * d).map(|_| lcg(&mut s)).collect();
    let with = |req: bool, arr: Option<Vec<f64>>, shape: Vec<usize>| {
        checkpoint(&dir, &base, &mem, move |cfg, ar| {
            if req {
                cfg["requires"] = json!(["story/1", "values/1"]);
            }
            if let Some(a) = arr {
                ar.insert("values".into(), Array::new(shape, a));
            }
        })
    };
    let got = load(with(true, Some(vals.clone()), vec![rows, d])).unwrap();
    for k in 0..rows {
        assert_eq!(
            got.value_table().row(k),
            vals[k * d..(k + 1) * d].to_vec(),
            "reads take the checkpoint's value table"
        );
    }
    // the read differs from the embedding read, everything else (addressing, routes) unchanged
    let seq = bench_data::sentence(10, base.v, 4);
    let plain = load(with(false, None, vec![])).unwrap();
    let (a, b) = (
        got.run(&seq, &Policy::Threshold),
        plain.run(&seq, &Policy::Threshold),
    );
    assert_eq!(a.routes, b.routes);
    assert_ne!(a.logp, b.logp);
    // refusals: without the requirement, the requirement without the array, wrong shape, non-finite
    assert!(load(with(false, Some(vals.clone()), vec![rows, d])).is_err());
    assert!(load(with(true, None, vec![])).is_err());
    assert!(load(with(
        true,
        Some(vals[..(rows - 1) * d].to_vec()),
        vec![rows - 1, d]
    ))
    .is_err());
    let mut bad = vals.clone();
    bad[7] = f64::NAN;
    assert!(load(with(true, Some(bad), vec![rows, d])).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
