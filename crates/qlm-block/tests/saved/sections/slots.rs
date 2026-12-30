//! The slot memory's learned read: what was observed at a context comes back, whether or not anything was fitted there,
//! and the operator that reads it keeps its name.
use crate::{
    common::reopened::reopened,
    composed::stage,
    small::model_over,
    tools::{edited, open, plus, revision, stored, way, with_property},
};
use knotrail::{
    ordered2::{Edit, Value},
    Id,
};
use qlm_block::{
    compose::{IdentityPolicy, SlotRulesConfig, SlotStageConfig, SlotStep},
    cycle::Operator,
    saved::{
        revision::Revision,
        schema::{name, role},
    },
    sections::{CompositionStage, SlotRead, SlotSection},
    slots::ReadTables,
    Sections, SlotConfig,
};

/// Each of the contexts 1 to 7 has another combination of what was seen, what was hit and what was fitted.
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
            t.gate.n.insert(vec![i], 3.);
        }
        if i & 2 != 0 {
            t.gate.hit.insert(vec![i], 1.);
        }
        if i & 4 != 0 {
            t.gate.lam.insert(vec![i], if i == 4 { -0. } else { 0.75 });
        }
    }
    t
}
fn rules() -> SlotRulesConfig {
    SlotRulesConfig {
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
    }
}
/// A model of one word whose slot memory has this read.
fn with(read: ReadTables) -> Sections {
    Sections {
        slots: Some(SlotSection {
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
            read: SlotRead::Learned(read.resolve().unwrap().into()),
        }),
        slot_rules: Some(rules()),
        composition: vec![CompositionStage::Slots],
        ..Sections::default()
    }
}
fn word() -> [String; 1] {
    ["word".to_string()]
}
/// The slot memory with this read after saving and opening it.
fn back(read: ReadTables) -> SlotSection {
    let sections = with(read);
    let opened = reopened(&model_over(1), &sections, &word()).unwrap();
    assert!(opened.sections == sections);
    opened.sections.slots.unwrap()
}

#[test]
fn one_weight_preserves_seven_distinct_supports_and_the_unseen_prior() {
    let SlotRead::Learned(t) = back(observations()).read else {
        panic!("a learned read")
    };
    assert_eq!(t.observations(), observations());
    let expected: [f64; 7] = [1. / 7., 0.5, 2. / 7., -0., 0.75, 0.75, 0.75];
    for (i, w) in expected.into_iter().enumerate() {
        assert_eq!(t.weight(&[i as i64 + 1]).to_bits(), w.to_bits());
    }
    assert_eq!(t.weight(&[-1]), 0.25);
    assert_eq!(t.weight(&[]), 0.25);
}

/// These names come from the release library of 5cd4f92d. A masked hit, a zero's sign and the absence of a total each
/// give the operator another name, also after saving.
#[test]
fn the_operator_keeps_its_name_and_every_observation_is_part_of_it() {
    type Change = fn(&mut ReadTables);
    let named: [(&str, Change); 5] = [
        (
            "67548758070eb997022d0f1259ff096fa0b1cc63a4ac3ef976cb6cbd6951d113",
            |_| (),
        ),
        (
            "8b8bab30dc6ff3e4c3d025f7a7f9bea9d3787a69729324c58aa05b55af1834ea",
            |t| {
                t.gate.hit.insert(vec![7], 2.);
            },
        ),
        (
            "70cb16ef6775018bb144de51ee975fc77f6eadf8ca25ccbf70eac3aad8d6b50a",
            |t| {
                t.gate.lam.insert(vec![4], 0.);
            },
        ),
        (
            "f7b85db72cbe49aea7c4bc6a5654a1d7f9867b9865c44fabc6bcc5347605166e",
            |t| {
                t.gate.n.remove(&vec![7]);
            },
        ),
        (
            "229d27c420975cb407948257f2243a778a0a295ab59ab7feb3c466e4f0fdf7bd",
            |t| {
                t.gate.lam.remove(&vec![7]);
            },
        ),
    ];
    let stage = SlotStageConfig {
        recency: 0.5,
        rho: 0.5,
        carry: true,
        consume: false,
        rules: rules(),
    };
    for (id, change) in named {
        let mut t = observations();
        change(&mut t);
        let section = back(t);
        let SlotRead::Learned(table) = section.read else {
            panic!("a learned read")
        };
        let step = SlotStep::new(section.config, table, &stage, 1).unwrap();
        assert_eq!(format!("{:?}", step.content()), id);
    }
}

/// The block that holds one of the read's tables. `seen` has the contexts 1, 3, 5 and 7, and `fitted` 4 to 7.
fn block(s: &Revision<'_>, table: &'static str) -> Id {
    way(
        s,
        stage(s, "slots"),
        &["content", "read", table, role::BLOCK],
    )
}
fn bytes<const N: usize>(numbers: [[u8; 8]; N]) -> Vec<u8> {
    numbers.concat()
}

/// A saved table that no fit makes. A weight is worked out from what was observed when the model is opened, so no row
/// can hold one that disagrees with its counts, and no row says where its weight comes from.
#[test]
fn a_table_with_impossible_numbers_or_disordered_keys_is_refused() {
    let sections = with(observations());
    let numbers = |table, of: [f64; 4]| {
        move |s: &Revision<'_>| {
            let values = bytes(of.map(f64::to_le_bytes));
            with_property(s, block(s, table), name::VALUES, Value::Bytes(&values))
        }
    };
    let keys = |of: [i64; 4]| {
        move |s: &Revision<'_>| {
            let keys = bytes(of.map(i64::to_le_bytes));
            with_property(s, block(s, "seen"), "keys", Value::Bytes(&keys))
        }
    };
    type Change = Box<dyn Fn(&Revision<'_>) -> Edit>;
    let cases: Vec<(&str, &str, Change)> = vec![
        (
            "a weight that is no number",
            "finite",
            Box::new(numbers("fitted", [0., f64::NAN, 0.75, 0.75])),
        ),
        (
            "a weight above one",
            "1.5",
            Box::new(numbers("fitted", [0., 1.5, 0.75, 0.75])),
        ),
        (
            "a negative count",
            "-1",
            Box::new(numbers("seen", [-1., 3., 3., 3.])),
        ),
        ("a key twice", "in key order", Box::new(keys([1, 1, 5, 7]))),
        (
            "keys in another order",
            "in key order",
            Box::new(keys([7, 5, 3, 1])),
        ),
        (
            "keys of two words",
            "in key order",
            Box::new(|s| {
                let table = way(s, stage(s, "slots"), &["content", "read", "seen"]);
                with_property(s, table, "key_width", Value::Uint(2))
            }),
        ),
        (
            "a column nobody reads",
            "source",
            Box::new(|s| plus(s, block(s, "seen"), "source", Value::Uint(1))),
        ),
    ];
    let (mut store, at) = stored(&model_over(1), &sections, &word());
    for (what, says, change) in cases {
        let edit = change(&revision(&store, at));
        let next = edited(&mut store, at, &[edit]);
        let said = open(&store, next).map_or_else(|e| e.to_string(), |_| "it opened".into());
        assert!(said.contains(says), "{what}: {said}");
    }
    assert!(open(&store, at).unwrap().sections == sections);
}
