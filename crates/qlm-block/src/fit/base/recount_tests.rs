use super::*;
use crate::mix::Gate;
use crate::occurrence::{Policy, Read, WEIGHTS};
use crate::sections::{CompositionStage, Mixture};
use crate::spell::SENTENCES_1;
use crate::ExactConfig;

const END: u32 = 3;

fn sections() -> Sections {
    let config = ExactConfig {
        order: 2,
        discount: 0.75,
        floor: 0.01,
    };
    let memory = ExactMemory::build(&[END, 0, 1, END], 4, config).unwrap();
    let mix = ExactMix::LogLinear {
        k_base: 0.5,
        w: 0.5,
        floor: 1e-30,
    };
    exact::composed(Arc::new(memory), mix, vec![END])
}

#[test]
fn the_memory_settings_are_the_parents() {
    let kept = kept(&sections(), END).unwrap();
    let m = &kept.memory;
    assert_eq!((m.order, m.discount, m.floor), (2, 0.75, 0.01));
    assert_eq!((kept.floor, kept.end), (1e-30, END));
}

#[test]
fn a_memory_that_cannot_be_replaced_says_why() {
    let refusal = |s: &Sections| kept(s, END).err();
    assert_eq!(refusal(&sections()), None);
    assert_eq!(
        refusal(&Sections::default()),
        Some(Fixed::Composition(vec![]))
    );
    let mut above = sections();
    above.composition.push(CompositionStage::Occurrences);
    above.occurrences = Some(
        Read {
            version: 1,
            text: SENTENCES_1.into(),
            weights: WEIGHTS,
            policy: Policy::default(),
            max_tokens: 8,
            max_paths: 8,
            width: 4,
        }
        .into(),
    );
    let stages = vec!["exact_memory", crate::occurrence::NAME];
    assert_eq!(refusal(&above), Some(Fixed::Composition(stages)));
    let mut gated = sections();
    gated.mixture = Some(Mixture {
        exact: Some(ExactMix::Linear {
            floor: 1e-30,
            gate: Gate {
                bias: 0.0,
                coef: vec![],
            },
            features: vec![],
        }),
        mask_terms: vec![],
    });
    assert_eq!(refusal(&gated), Some(Fixed::Mixture));
    let mut prefix = sections();
    prefix.exact_prefix = vec![];
    assert_eq!(refusal(&prefix), Some(Fixed::Prefix(vec![])));
}

#[test]
fn the_population_covers_the_parent_the_text_and_its_order() {
    let population = |parent: &str, text: [&str; 2], heldout: &str| {
        let split = |sha: &str| json!({"manifest": "p.json", "sha256": sha, "role": "r"});
        let request = json!({"parent": {"path": "p", "id": parent}, "text": text.map(split),
            "heldout": split(heldout),
            "mixture": {"start": [1.0, 0.0], "limits": {"positions": 1, "values": 1, "iterations": 1, "trials": 1,
                "memory": 1, "ftol": 0.0, "gtol": 0.0, "at_limit": "fail"}}});
        serde_json::from_value::<Request>(request)
            .unwrap()
            .population()
    };
    let base = population("p", ["a", "b"], "h");
    assert_eq!(base, population("p", ["a", "b"], "h"));
    for other in [
        population("q", ["a", "b"], "h"),
        population("p", ["b", "a"], "h"),
        population("p", ["a", "b"], "i"),
    ] {
        assert_ne!(base, other);
    }
}
