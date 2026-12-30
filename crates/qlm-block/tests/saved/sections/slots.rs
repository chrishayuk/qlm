//! The slot memory's learned read: what was observed at a context comes back, whether or not anything was fitted there,
//! and the operator that reads it keeps its name.
use crate::common::reopened::reopened;
use qlm_block::{
    compose::{IdentityPolicy, SlotRulesConfig, SlotStageConfig, SlotStep},
    cycle::Operator,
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
/// The slot memory with this read, over a vocabulary of one word, after saving and opening it.
fn back(read: ReadTables) -> SlotSection {
    let sections = Sections {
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
    };
    let word = ["word".to_string()];
    let opened = reopened(&crate::small::model_over(1), &sections, &word).unwrap();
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
