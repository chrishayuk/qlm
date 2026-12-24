use super::*;
use crate::slots::ReadTables;

fn observations() -> ReadTables {
    let mut t = ReadTables {
        context: 1,
        a: 1.,
        b: 3.,
        n_classes: 2,
        ..Default::default()
    };
    for i in 1..=7 {
        if i & 1 != 0 {
            t.n.insert(vec![i], 3.);
        }
        if i & 2 != 0 {
            t.hit.insert(vec![i], 1.);
        }
        if i & 4 != 0 {
            t.lam.insert(vec![i], if i == 4 { -0. } else { 0.75 });
        }
    }
    t
}

fn fixture() -> (Checkpoint, Value) {
    let section = SlotSection {
        config: SlotConfig {
            slot_of: vec![0, 1],
            value: vec![true, false],
            addressable: vec![false, true],
            recency: 0.,
            rho: 0.,
            carry: false,
            consume: false,
        },
        end: 1,
        read: SlotRead::Learned(observations().resolve().unwrap().into()),
    };
    let mut out = Out::default();
    let json = to_section(&section, &mut out);
    (
        Checkpoint {
            path: Default::default(),
            id: String::new(),
            manifest: Value::Null,
            vocab: vec![],
            arrays: out.floats,
            ints: out.ints,
        },
        json,
    )
}

fn check(ck: &Checkpoint, v: &Value) {
    let SlotRead::Learned(t) = from_section(ck, v, 2).unwrap().read else {
        panic!()
    };
    assert_eq!(t.observations(), observations());
    let expected: [f64; 7] = [1. / 7., 0.5, 2. / 7., -0., 0.75, 0.75, 0.75];
    for (i, w) in expected.into_iter().enumerate() {
        assert_eq!(t.weight(&[i as i64 + 1]).to_bits(), w.to_bits());
    }
    assert_eq!(t.weight(&[-1]), 0.25);
    assert_eq!(t.weight(&[]), 0.25);
}

#[test]
fn one_weight_preserves_seven_distinct_supports_and_the_unseen_prior() {
    let (ck, v) = fixture();
    assert_eq!(v["read"]["kind"], "resolved");
    assert!(!ck.arrays.contains_key("slots_lam"));
    assert_eq!(ck.ints["slots_source"].data, IntData::U1((1..=7).collect()));
    check(&ck, &v);
}

#[test]
fn legacy_sparse_input_migrates_without_losing_a_masked_observation() {
    let (mut ck, mut v) = fixture();
    v["read"]["kind"] = "learned".into();
    ck.ints.remove("slots_rate_keys");
    ck.ints.remove("slots_source");
    ck.arrays.remove("slots_rate");
    ck.arrays.remove("slots_counts");
    for (name, k, x) in [
        ("n", vec![1, 3, 5, 7], vec![3.; 4]),
        ("hit", vec![2, 3, 6, 7], vec![1.; 4]),
        ("lam", vec![4, 5, 6, 7], vec![-0., 0.75, 0.75, 0.75]),
    ] {
        ck.ints.insert(
            format!("slots_{name}_keys"),
            qlm_format::IntArray::new(vec![4, 1], IntData::I8(k)),
        );
        ck.arrays
            .insert(format!("slots_{name}"), qlm_format::Array::new(vec![4], x));
    }
    check(&ck, &v);
    let mut out = Out::default();
    let migrated = to_section(&from_section(&ck, &v, 2).unwrap(), &mut out);
    assert_eq!(migrated["read"]["kind"], "resolved");
    assert_eq!(out.floats["slots_counts"].data[12..], [3., 1.]);
    ck.arrays
        .insert("slots_rate".into(), out.floats["slots_rate"].clone());
    assert!(from_section(&ck, &v, 2).is_err());
}

#[test]
fn conflicting_malformed_and_noncanonical_rows_refuse() {
    for edit in 0..10 {
        let (mut ck, v) = fixture();
        match edit {
            0 => ck.arrays.get_mut("slots_rate").unwrap().data[1] = 0.25,
            1 => ck.arrays.get_mut("slots_rate").unwrap().data[5] = f64::NAN,
            2 => ck.arrays.get_mut("slots_rate").unwrap().data[6] = 1.5,
            3 => ck.arrays.get_mut("slots_counts").unwrap().data[1] = -0.,
            4 => ck.arrays.get_mut("slots_counts").unwrap().data[0] = -1.,
            5 => ck.ints.get_mut("slots_source").unwrap().data = IntData::U1(vec![8; 7]),
            6 => ck.ints.get_mut("slots_rate_keys").unwrap().data = IntData::I8(vec![1; 7]),
            7 => {
                ck.ints.get_mut("slots_rate_keys").unwrap().data =
                    IntData::I8((1..=7).rev().collect())
            }
            8 => ck.ints.get_mut("slots_rate_keys").unwrap().shape = vec![1, 7],
            _ => {
                ck.arrays.insert(
                    "slots_lam".into(),
                    qlm_format::Array::new(vec![1], vec![0.]),
                );
            }
        }
        assert!(from_section(&ck, &v, 2).is_err(), "edit {edit}");
    }
}

// These IDs come from the release library of 5cd4f92d. A masked hit,
// a zero's sign and the absence of a total all survive migration.
#[test]
fn unresolved_and_resolved_sections_keep_the_original_operator_id() {
    use crate::compose::{IdentityPolicy, SlotRulesConfig, SlotStageConfig, SlotStep};
    use crate::cycle::Operator;
    let rules = SlotRulesConfig {
        max_versions: 4,
        identity: IdentityPolicy {
            lexical: 1.,
            introduced: 1.,
            introduced_beside: 0.,
            max_candidates: 1,
            max_assignments: 1,
        },
        topic: true,
        pronouns: vec![1],
        label: Some(0),
        question: Some(1),
    };
    let stage = SlotStageConfig {
        recency: 0.5,
        rho: 0.5,
        carry: true,
        consume: false,
        rules,
    };
    let (ck, v) = fixture();
    let mut section = from_section(&ck, &v, 2).unwrap();
    let ids = [
        "67548758070eb997022d0f1259ff096fa0b1cc63a4ac3ef976cb6cbd6951d113",
        "8b8bab30dc6ff3e4c3d025f7a7f9bea9d3787a69729324c58aa05b55af1834ea",
        "70cb16ef6775018bb144de51ee975fc77f6eadf8ca25ccbf70eac3aad8d6b50a",
        "f7b85db72cbe49aea7c4bc6a5654a1d7f9867b9865c44fabc6bcc5347605166e",
        "229d27c420975cb407948257f2243a778a0a295ab59ab7feb3c466e4f0fdf7bd",
    ];
    for (change, id) in ids.into_iter().enumerate() {
        let mut t = observations();
        match change {
            1 => {
                t.hit.insert(vec![7], 2.);
            }
            2 => {
                t.lam.insert(vec![4], 0.);
            }
            3 => {
                t.n.remove(&vec![7]);
            }
            4 => {
                t.lam.remove(&vec![7]);
            }
            _ => {}
        }
        section.read = SlotRead::Learned(t.resolve().unwrap().into());
        let mut out = Out::default();
        let value = to_section(&section, &mut out);
        let (mut ck, _) = fixture();
        ck.arrays = out.floats;
        ck.ints = out.ints;
        let restored = from_section(&ck, &value, 2).unwrap();
        let SlotRead::Learned(table) = restored.read else {
            panic!()
        };
        let step = SlotStep::new(restored.config, table, &stage, 1).unwrap();
        assert_eq!(format!("{:?}", step.content()), id);
    }
}
