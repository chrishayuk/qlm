//! Memory semantics v2: edge-case contracts (specification: q-lm/docs/qlm-block-parity-001-plan.md,
//! "Memory semantics v2").

mod common;

use common::reopened::reopened;
use qlm_block::memory::Support;
use qlm_block::*;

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

/// The synthetic model after saving and opening it, with this change of its memory.
fn saved(edit: impl Fn(&mut Memory)) -> saved::Result<Model> {
    let mut m = bench_data::model(bench_data::Sizes::SMALL, true, 3);
    edit(m.memory.as_mut().unwrap());
    let words: Vec<String> = (0..m.v).map(|i| format!("w{i}")).collect();
    Ok(reopened(&m, &Sections::default(), &words)?.model)
}
/// The memory at version 2, where each key has the support `counts` of `positions` positions.
fn supported(m: &mut Memory, counts: Vec<f64>, positions: f64) {
    m.semantics = 2;
    m.support = Some(Support { counts, positions });
}

#[test]
fn a_saved_memory_keeps_its_version_and_the_contract_of_the_second() {
    let semantics = |m: Model| m.memory.unwrap().semantics;
    assert_eq!(semantics(saved(|_| ()).unwrap()), 1);
    let each = |m: &mut Memory, n: f64, more: f64| {
        let k = m.len();
        supported(m, vec![n; k], n * k as f64 + more);
    };
    assert_eq!(semantics(saved(|m| each(m, 2., 0.)).unwrap()), 2);
    let refused = |edit: &dyn Fn(&mut Memory), want: &str| {
        let said = saved(edit).unwrap_err().to_string();
        assert!(said.contains(want), "{want}: {said}");
    };
    refused(
        &|m| {
            each(m, 2., 0.);
            m.semantics = 3;
        },
        "version",
    );
    // the second version asks for the support of every key, and the first has none
    refused(&|m| m.semantics = 2, "support");
    refused(
        &|m| {
            each(m, 2., 0.);
            m.semantics = 1;
        },
        "support",
    );
    refused(&|m| each(m, 2., 1.), "sum to");
    refused(
        &|m| {
            each(m, 2., 0.);
            let (first, rest) = m.keys.split_at_mut(m.din);
            rest[..first.len()].copy_from_slice(first);
        },
        "identical",
    );
    refused(
        &|m| {
            let mut counts = vec![2.; m.len()];
            counts[1] = 0.;
            let sum = counts.iter().sum();
            supported(m, counts, sum);
        },
        "support",
    );
}

/// A memory that no activation could use is refused: it would panic or give no distribution.
#[test]
fn a_broken_first_version_memory_is_refused() {
    assert!(saved(|_| ()).is_ok());
    let refused = |edit: &dyn Fn(&mut Memory), want: &str| {
        let said = saved(edit).unwrap_err().to_string();
        assert!(said.contains(want), "{want}: {said}");
    };
    for tau in [0., -1.] {
        refused(&|m| m.tau = tau, "not positive");
    }
    assert!(saved(|m| m.tau = f64::NAN).is_err());
    refused(&|m| m.keys[0] = f64::NAN, "not finite");
    refused(&|m| m.vals[0] = f64::NAN, "not finite");
    refused(&|m| m.soft = 0, "budget");
    refused(
        &|m| {
            m.keys.clear();
            m.vals.clear();
        },
        "no keys",
    );
}
