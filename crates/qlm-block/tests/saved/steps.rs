//! The steps that write one distribution from another: an evidence read and a copy read.
use super::{
    common::evidence,
    small::{model, some, words, WORDS},
    tools::{edited, open, revision, run, stored, with_property, Whole, MOST_WORDS},
};
use knotrail::ordered2::{Body, Edit, Value};
use qlm_block::{
    copy_read::{CopyParams, COPY_READ_SEMANTICS, FIXED_FEATURES},
    saved::schema::{label, name, role, MODEL_ID, ORIGIN},
    sections::{CompositionStage, StepPlace, StepRead, StepSection},
    state::Mode,
    MaskTerm, Mixture, Model, Sections,
};
use std::sync::Arc;

const BELOW: &str = "prediction/below";

fn copy(m: &Model) -> CopyParams {
    let (state, k, a) = (m.width(), 3, 2);
    let rates = vec![0.5, 0.9];
    let f = FIXED_FEATURES + rates.len();
    CopyParams {
        words: m.v1(),
        unknown: 3,
        sources: vec![Mode::Observed],
        state,
        mean: some(state),
        projection: some(state * k),
        k,
        address: some(2 * k * a),
        a,
        feature_mean: some(f),
        feature_scale: vec![1.5; f],
        gate: [vec![3.0], some(f).iter().map(|w| w / 8.).collect()].concat(),
        logit_clip: 30.0,
        threshold: 0.5,
        rates,
        delta_clip: 10.0,
        copy_floor: 1e-4,
        entropy_floor: -700.0,
        tiny: 1e-300,
        max_words: MOST_WORDS,
        state_row: "block.x".into(),
        evidence_row: BELOW.into(),
        label: "copy".into(),
        fitted_under: COPY_READ_SEMANTICS.into(),
    }
}
/// The one stage that the steps follow: it favours a word.
pub fn stage() -> Sections {
    let term = MaskTerm {
        mask: (0..=WORDS.len()).map(|w| w == 1).collect(),
        g_unseen: -1.5,
        g_seen: 0.25,
        after_end: None,
    };
    Sections {
        composition: vec![CompositionStage::MaskTerms],
        mixture: Some(Mixture {
            exact: None,
            mask_terms: vec![term],
        }),
        ..Sections::default()
    }
}
const FOLLOWS: StepPlace = StepPlace::Stage(CompositionStage::MaskTerms);
pub fn evidence_step(p: qlm_block::evidence_read::EvidenceParams) -> StepSection {
    let read = StepRead::Evidence(Arc::new(p));
    StepSection {
        name: "memory".into(),
        after: FOLLOWS,
        reads: vec![],
        from: BELOW.into(),
        to: "prediction/memory".into(),
        read,
    }
}
/// It also reads the distribution that the stage left.
pub fn copy_step() -> StepSection {
    let read = StepRead::Copy(Arc::new(copy(&model())));
    let reads = vec![(FOLLOWS, BELOW.into())];
    StepSection {
        name: "copy".into(),
        after: StepPlace::End,
        reads,
        from: "prediction/last".into(),
        to: "prediction/copied".into(),
        read,
    }
}
pub const TEXT: [u32; 9] = [0, 1, 2, 4, 0, 1, 2, 5, 1];

/// A step with this read answers alike after reopening, unlike the model without it, and unlike one in which this
/// setting has another value.
fn comes_back(step: StepSection, setting: &str, other: f64) {
    let steps = vec![step];
    let was = || Whole {
        model: model(),
        sections: Sections {
            steps: steps.clone(),
            ..stage()
        },
        words: words(),
    };
    let (mut store, at) = stored(&model(), &was().sections, &words());
    let now: Whole = open(&store, at).unwrap().into();
    assert!(now.sections == was().sections);
    let answers = run(was(), &TEXT);
    assert_eq!(run(now, &TEXT), answers);
    let without = Whole {
        sections: stage(),
        ..was()
    };
    assert_ne!(run(without, &TEXT), answers, "the step acts");
    let edit = {
        let s = revision(&store, at);
        let settings = s.one(s.one(MODEL_ID, role::STEP).unwrap(), role::SETTINGS);
        with_property(&s, settings.unwrap(), setting, Value::Float(other))
    };
    let next = edited(&mut store, at, &[edit]);
    let after = run(open(&store, next).unwrap().into(), &TEXT);
    assert_ne!(after, answers, "{setting} acts");
}
#[test]
fn an_evidence_step_with_and_without_a_projected_group_comes_back() {
    for group in [false, true] {
        let mut p = evidence::read_params(&model(), false);
        if group {
            p = evidence::read_params(&model(), true);
            p.floor = None;
        }
        comes_back(evidence_step(p), "scale", 0.4);
    }
}
#[test]
fn a_copy_step_comes_back() {
    comes_back(copy_step(), "copy_floor", 0.2);
}
#[test]
fn a_step_that_says_it_does_something_else_is_refused() {
    let s = Sections {
        steps: vec![copy_step()],
        ..stage()
    };
    let (mut store, at) = stored(&model(), &s, &words());
    let edit = {
        let s = revision(&store, at);
        let id = s.one(MODEL_ID, role::STEP).unwrap();
        let node = s.graph.get(id).unwrap();
        let changed = |(k, v)| {
            (
                k,
                if k == name::KIND {
                    Value::Text("oracle")
                } else {
                    v
                },
            )
        };
        let fields: Vec<(&str, Value<'_>)> = node.record.properties().map(changed).collect();
        Edit::PutNode(id, Body::new(label::STEP, ORIGIN, &fields).unwrap())
    };
    let next = edited(&mut store, at, &[edit]);
    let said = open(&store, next).err().unwrap().to_string();
    assert!(said.contains("no step does oracle"), "{said}");
}
