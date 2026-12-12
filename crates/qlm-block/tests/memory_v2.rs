//! Memory semantics v2: edge-case contracts (specification: q-lm/docs/qlm-block-parity-001-plan.md,
//! "Memory semantics v2").

use qlm_block::*;
use qlm_format::{write, Array, Checkpoint};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

fn mem(keys: Vec<Vec<f64>>, vals: Vec<Vec<f64>>, tau: f64, soft: usize) -> Memory {
    let din = keys[0].len();
    let d = vals[0].len();
    Memory::new(din, d, keys.concat(), vals.concat(), tau, soft).v2()
}

fn two() -> Memory {
    mem(
        vec![vec![0.0, 1.0], vec![1.0, 0.0]],
        vec![vec![1.0], vec![2.0]],
        0.5,
        4,
    )
}

#[test]
fn contract_rejects_identical_keys_bad_support_bad_counts_and_bad_tau() {
    assert!(two().validate_v2(&[3.0, 1.0], 4.0).is_ok());
    let dup = mem(
        vec![vec![0.0, 1.0], vec![1.0, 0.0], vec![0.0, 1.0]],
        vec![vec![1.0], vec![2.0], vec![5.0]],
        0.5,
        4,
    );
    assert!(dup
        .validate_v2(&[1.0, 1.0, 1.0], 3.0)
        .unwrap_err()
        .contains("keys 0 and 2 are identical"));
    for (counts, total, what) in [
        (vec![3.0, 0.0], 3.0, "support"),
        (vec![3.0, 1.5], 4.5, "whole number"),
        (vec![3.0, f64::INFINITY], f64::INFINITY, "whole number"),
        (vec![3.0, f64::NAN], 4.0, "whole number"),
        (vec![3.0, 1.0], 5.0, "sum to 4"),
        (vec![3.0], 3.0, "key counts for"),
    ] {
        let e = two().validate_v2(&counts, total).unwrap_err();
        assert!(e.contains(what), "{counts:?}: {e}");
    }
    for tau in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let m = mem(
            vec![vec![0.0, 1.0], vec![1.0, 0.0]],
            vec![vec![1.0], vec![2.0]],
            tau,
            4,
        );
        assert!(
            m.validate_v2(&[1.0, 1.0], 2.0).unwrap_err().contains("tau"),
            "tau {tau}"
        );
    }
}

#[test]
fn contract_rejects_non_finite_entries_and_a_zero_budget() {
    let nan_key = mem(
        vec![vec![0.0, f64::NAN], vec![1.0, 0.0]],
        vec![vec![1.0], vec![2.0]],
        0.5,
        4,
    );
    assert!(nan_key
        .validate_v2(&[1.0, 1.0], 2.0)
        .unwrap_err()
        .contains("key 0 has a non-finite"));
    let inf_val = mem(
        vec![vec![0.0, 1.0], vec![1.0, 0.0]],
        vec![vec![1.0], vec![f64::INFINITY]],
        0.5,
        4,
    );
    assert!(inf_val
        .validate_v2(&[1.0, 1.0], 2.0)
        .unwrap_err()
        .contains("value 1 has a non-finite"));
    let zero = mem(
        vec![vec![0.0, 1.0], vec![1.0, 0.0]],
        vec![vec![1.0], vec![2.0]],
        0.5,
        0,
    );
    assert!(zero
        .validate_v2(&[1.0, 1.0], 2.0)
        .unwrap_err()
        .contains("budget"));
}

#[test]
fn equal_distances_break_by_key_index_with_equal_weights() {
    // u is equidistant from keys 1 and 2 (and nearer than key 0)
    let m = mem(
        vec![vec![5.0, 5.0], vec![1.0, 0.0], vec![-1.0, 0.0]],
        vec![vec![9.0], vec![1.0], vec![3.0]],
        0.7,
        2,
    );
    let a = m.activate(&[0.0, 0.0]);
    assert_eq!(a.keys, vec![1, 2]);
    assert_eq!(a.weights[0], a.weights[1]);
    assert_eq!(m.output(&a), vec![2.0]);
}

#[test]
fn budget_is_capped_by_the_key_count_and_a_single_key_has_weight_one() {
    let one = mem(vec![vec![0.3, -0.2]], vec![vec![4.0, 2.0]], 1.0, 4);
    let a = one.activate(&[10.0, 10.0]);
    assert_eq!(a.keys, vec![0]);
    assert_eq!(a.weights, vec![1.0]);
    let three = mem(
        vec![vec![0.0], vec![1.0], vec![3.0]],
        vec![vec![1.0], vec![2.0], vec![3.0]],
        1.0,
        4,
    );
    assert_eq!(three.activate(&[0.9]).keys, vec![1, 0, 2]);
}

#[test]
fn tiny_temperature_is_finite_and_normalised() {
    let m = mem(
        vec![vec![0.0], vec![1e-3], vec![2.0]],
        vec![vec![1.0], vec![2.0], vec![3.0]],
        1e-300,
        3,
    );
    let a = m.activate(&[1e-4]);
    assert!(a.weights.iter().all(|w| w.is_finite()));
    assert!((a.weights.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    assert_eq!(a.weights[0], 1.0); // the nearest key takes all the weight; the others underflow to 0
    assert_eq!(m.output(&a), vec![1.0]);
}

#[test]
fn direct_distance_orders_correctly_where_the_expansion_cancels() {
    // |u| ~ 1e8: the expansion's terms are ~1e16 and its rounding (~2) swamps distances of 1 and 2.25
    let m = mem(
        vec![vec![1e8, 1.5], vec![1e8 + 1.0, 0.0]],
        vec![vec![1.0], vec![2.0]],
        1.0,
        2,
    );
    let a = m.activate(&[1e8, 0.0]);
    assert_eq!(a.keys, vec![1, 0], "direct distances 1 < 2.25");
    let w1 = (-(2.25f64 - 1.0)).exp();
    assert!((a.weights[1] - w1 / (1.0 + w1)).abs() < 1e-15);
}

#[test]
fn v2_memory_intervention_equals_a_full_rerun() {
    let mut m = bench_data::model(bench_data::Sizes::SMALL, true, 9);
    m.memory = Some(m.memory.take().unwrap().v2());
    let seq = bench_data::sentence(22, m.v, 10);
    let tr = m.run(&seq, &Policy::Threshold);
    let key = tr.act[5].as_ref().unwrap().keys[0];
    let value: Vec<f64> = (0..m.d()).map(|i| 0.3 * i as f64 - 0.4).collect();
    let rp = m.intervene(
        &tr,
        &[Intervention::MemoryValue {
            key,
            value: value.clone(),
        }],
    );
    let mut m2 = m.clone();
    m2.memory.as_mut().unwrap().set_value(key, &value);
    for (a, b) in rp.logp.iter().zip(&m2.run(&seq, &Policy::Threshold).logp) {
        assert!((a - b).abs() < 1e-12);
    }
    let kv: Vec<f64> = tr.x[3 * m.width()..3 * m.width() + 2 * m.d()].to_vec();
    let rp = m.intervene(
        &tr,
        &[Intervention::MemoryKey {
            key: 2,
            value: kv.clone(),
        }],
    );
    let mut m3 = m.clone();
    m3.memory.as_mut().unwrap().set_key(2, &kv);
    for (a, b) in rp.logp.iter().zip(&m3.run(&seq, &Policy::Threshold).logp) {
        assert!((a - b).abs() < 1e-12);
    }
    assert_eq!(rp.recomputed[Stage::Transform as usize], seq.len());
}

/// A complete F3 checkpoint from the synthetic model, with the given memory fields.
struct Ck {
    semantics: Option<serde_json::Value>,
    dup_key: bool,
    counts: Option<Vec<f64>>,
    positions: Option<u64>,
    tau: Vec<f64>,
}

fn checkpoint(dir: &std::path::Path, c: Ck) -> std::path::PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let m = bench_data::model(bench_data::Sizes::SMALL, true, 3);
    let mm = m.memory.as_ref().unwrap();
    let mut keys = mm.keys.clone();
    if c.dup_key {
        let (a, b) = keys.split_at_mut(mm.din);
        b[..mm.din].copy_from_slice(a);
    }
    let Embeddings::Dense { data, .. } = &m.embed else {
        unreachable!()
    };
    let d = m.d();
    let mut ar = BTreeMap::new();
    ar.insert("ein".into(), Array::new(vec![m.v + 2, d], data.clone()));
    ar.insert(
        "eq1".into(),
        Array::new(vec![m.v + 2, m.address.q1], m.address.eq1.clone()),
    );
    ar.insert(
        "m".into(),
        Array::new(vec![m.address.q1, m.address.q1], m.relevance.m.clone()),
    );
    ar.insert("bb".into(), Array::new(vec![4], m.relevance.bb.to_vec()));
    ar.insert("keys".into(), Array::new(vec![mm.len(), mm.din], keys));
    ar.insert(
        "vals".into(),
        Array::new(vec![mm.len(), d], mm.vals.clone()),
    );
    ar.insert("tau".into(), Array::new(vec![c.tau.len()], c.tau));
    ar.insert(
        "w".into(),
        Array::new(vec![m.width() + 1, m.v1()], m.readout.w.clone()),
    );
    if let Some(k) = c.counts {
        ar.insert("key_counts".into(), Array::new(vec![k.len()], k));
    }
    let vocab: Vec<String> = (0..m.v).map(|i| format!("w{i}")).collect();
    let mut cfg = serde_json::json!({"arm": "F3", "d": d, "dq": m.address.q1 - 1, "top": 4, "bands": [1, 3, 7], "soft": mm.soft, "use_att": true, "use_ffn": true});
    if let Some(s) = c.semantics {
        cfg["memory_semantics"] = s;
    }
    if let Some(p) = c.positions {
        cfg["memory_positions"] = p.into();
    }
    let out = dir.join(format!("ck-{}", N.fetch_add(1, Ordering::SeqCst)));
    write(
        &out,
        &ar,
        &vocab,
        cfg,
        serde_json::json!({}),
        serde_json::json!({}),
        "test",
    )
    .unwrap();
    out
}

#[test]
fn the_loader_enforces_the_version_and_the_v2_contract() {
    let dir = std::env::temp_dir().join(format!("qlm-memv2-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let base = bench_data::model(bench_data::Sizes::SMALL, true, 3)
        .memory
        .unwrap();
    let (k, tau) = (base.len(), base.tau);
    let v2 = |counts: Option<Vec<f64>>, positions: Option<u64>| Ck {
        semantics: Some(2.into()),
        dup_key: false,
        counts,
        positions,
        tau: vec![tau],
    };
    let load = |p: std::path::PathBuf| Model::from_checkpoint(&Checkpoint::open(p).unwrap());
    let err = |c: Ck| load(checkpoint(&dir, c)).unwrap_err().to_string();
    // v1 (no field) loads as v1; a complete v2 loads with its contract checked
    let v1 = Ck {
        semantics: None,
        dup_key: false,
        counts: None,
        positions: None,
        tau: vec![tau],
    };
    assert_eq!(
        load(checkpoint(&dir, v1))
            .unwrap()
            .memory
            .unwrap()
            .semantics,
        1
    );
    let total = 2 * k as u64;
    assert_eq!(
        load(checkpoint(&dir, v2(Some(vec![2.0; k]), Some(total))))
            .unwrap()
            .memory
            .unwrap()
            .semantics,
        2
    );
    // refused
    assert!(err(Ck {
        semantics: Some(3.into()),
        ..v2(Some(vec![2.0; k]), Some(total))
    })
    .contains("not implemented"));
    assert!(err(Ck {
        semantics: Some("2".into()),
        ..v2(Some(vec![2.0; k]), Some(total))
    })
    .contains("malformed"));
    assert!(err(v2(None, Some(total))).contains("key_counts"));
    assert!(err(v2(Some(vec![2.0; k]), None)).contains("memory_positions"));
    assert!(err(v2(Some(vec![2.0; k]), Some(total + 1))).contains("sum to"));
    assert!(err(Ck {
        dup_key: true,
        ..v2(Some(vec![2.0; k]), Some(total))
    })
    .contains("identical"));
    let mut c = vec![2.0; k];
    c[1] = 0.0;
    assert!(err(v2(Some(c), Some(total - 2))).contains("support"));
    assert!(err(Ck {
        tau: vec![tau, tau],
        ..v2(Some(vec![2.0; k]), Some(total))
    })
    .contains("tau must hold one value"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A v1 memory that no activation could use is refused: it would panic or give no distribution.
#[test]
fn a_broken_v1_memory_is_refused() {
    let dir = std::env::temp_dir().join(format!("qlm-memv1-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let v1 = Ck {
        semantics: None,
        dup_key: false,
        counts: None,
        positions: None,
        tau: vec![0.5],
    };
    let good = Checkpoint::open(checkpoint(&dir, v1)).unwrap();
    assert!(Model::from_checkpoint(&good).is_ok());
    let err = |edit: &dyn Fn(&mut Checkpoint)| {
        let mut ck = good.clone();
        edit(&mut ck);
        Model::from_checkpoint(&ck).unwrap_err().to_string()
    };
    for tau in [0.0, -1.0] {
        let e = err(&|c| c.arrays.get_mut("tau").unwrap().data[0] = tau);
        assert!(e.contains("not positive"), "{e}");
    }
    for name in ["tau", "keys", "vals"] {
        let e = err(&|c| c.arrays.get_mut(name).unwrap().data[0] = f64::NAN);
        assert!(e.contains("non-finite") && e.contains(name), "{e}");
    }
    assert!(err(&|c| c.manifest["config"]["soft"] = 0.into()).contains("budget"));
    let none = err(&|c| {
        for name in ["keys", "vals"] {
            let cols = c.arrays[name].cols();
            c.arrays
                .insert(name.into(), Array::new(vec![0, cols], vec![]));
        }
    });
    assert!(none.contains("no keys"), "{none}");
    // a band that is not a whole number is refused, not dropped
    for bands in [
        serde_json::json!([1, null, 2, 3]),
        serde_json::json!([1, -5, 2, 3]),
        serde_json::json!([1, 2, 3.5]),
    ] {
        let e = err(&|c| c.manifest["config"]["bands"] = bands.clone());
        assert!(e.contains("bands"), "{e}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
