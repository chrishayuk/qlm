//! Acquired programs, their address and contracts, and the graph calls that run them.
use super::{
    common::joined,
    library::{address, contracts, library},
    small::{model, words},
    tools::{edited, open, revision, stored, with_property, Whole, MOST_WORDS},
};
use knotrail::ordered2::{Body, Edit, Value};
use qlm_block::{
    compose::Composition,
    saved::schema::{label, name, role, MODEL_ID, ORIGIN},
    state::Mode,
    ModelLibrary, Policy, Sections, TextLayer,
};
use serde_json::json;
use std::sync::Arc;

/// The small model whose answers come from graph calls.
pub fn joined() -> Whole {
    let data = joined::data();
    let made = joined::calling(&data["library"], &data["graph_calls"]).unwrap();
    made.unsaved(super::common::plain::MAKER).unwrap().into()
}
/// The last distribution after a text whose words arrive unscored, as the fixture's own tests run it.
pub fn last(w: Whole, text: &str) -> Result<Vec<u64>, String> {
    let layer = TextLayer::for_sections(w.words.clone(), &w.sections).unwrap();
    let c = Composition::from_sections(w.sections, &w.words)?.of_model(&w.model.id);
    let mut s = c
        .session(Arc::new(w.model), Policy::Threshold, MOST_WORDS)
        .map_err(|e| format!("{e:?}"))?;
    for word in layer.encode(text).unwrap() {
        s.push_unscored_from(word, Mode::Observed)
            .map_err(|e| format!("{e:?}"))?;
    }
    let p = s.next_log_probs().map_err(|e| format!("{e:?}"))?;
    Ok(p.into_iter().map(f64::to_bits).collect())
}
pub const TEXTS: [(&str, usize); 2] = [
    ("B holds D . A holds B . final A holds D F F G", 11),
    ("B holds D . A holds B . final A holds D F F H", 12),
];
pub fn winner(p: &[u64]) -> usize {
    let all = p.iter().map(|b| f64::from_bits(*b)).enumerate();
    all.max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0
}

#[test]
fn graph_calls_and_their_programs_answer_alike_after_reopening() {
    let was = joined();
    let (store, at) = stored(&was.model, &was.sections, &was.words);
    let now = open(&store, at).unwrap();
    assert_eq!(now.sections.capabilities, was.sections.capabilities);
    assert!(now.sections.graph_calls.is_some());
    for (text, expected) in TEXTS {
        let was = last(joined(), text).unwrap();
        assert_eq!(winner(&was), expected);
        assert_eq!(last(open(&store, at).unwrap().into(), text).unwrap(), was);
    }
}
#[test]
fn a_changed_gain_of_the_graph_calls_changes_the_answer() {
    let was = joined();
    let (mut store, at) = stored(&was.model, &was.sections, &was.words);
    let edit = {
        let s = revision(&store, at);
        let calls = s.one(MODEL_ID, role::GRAPH_CALLS).unwrap();
        let wiring = s
            .one(s.one(calls, role::SETTINGS).unwrap(), "wiring")
            .unwrap();
        with_property(&s, wiring, "gain_per_mille", Value::Uint(900))
    };
    let next = edited(&mut store, at, &[edit]);
    let text = TEXTS[0].0;
    let after = last(open(&store, next).unwrap().into(), text).unwrap();
    assert_ne!(after, last(was, text).unwrap());
}
#[test]
fn a_program_that_changed_under_its_name_is_refused() {
    let was = joined();
    let (mut store, at) = stored(&was.model, &was.sections, &was.words);
    let edits = {
        let s = revision(&store, at);
        let programs = s
            .uses(s.one(MODEL_ID, role::CAPABILITIES).unwrap(), "program")
            .unwrap();
        assert!(programs.len() > 1);
        let name_of = |i: usize| match s.graph.get(programs[i]).unwrap().record.get(name::TEXT) {
            Some(Value::Text(t)) => t.to_string(),
            _ => panic!("a program without a name"),
        };
        let named =
            |t: &str| Body::new(label::PROGRAM, ORIGIN, &[(name::TEXT, Value::Text(t))]).unwrap();
        vec![
            Edit::PutNode(programs[0], named(&name_of(1))),
            Edit::PutNode(programs[1], named(&name_of(0))),
        ]
    };
    let next = edited(&mut store, at, &edits);
    assert!(open(&store, next).is_err());
    assert!(open(&store, at).is_ok());
}

#[test]
fn promoted_programs_their_address_and_their_contracts_come_back() {
    let (library, add, promoted) = library();
    let record = library.provenance(promoted).unwrap().clone();
    assert_eq!(record["mode"], "acquired");
    assert_eq!(record["composed_from"], json!([add.to_string()]));
    assert!(record["template"].is_string() && record["constants"].is_string());
    assert_eq!(record["verification"]["cases"], 6);
    let was = Sections {
        capabilities: Some(library),
        capability_address: Some(address()),
        execution_contracts: Some(contracts()),
        ..Sections::default()
    };
    let (store, at) = stored(&model(), &was, &words());
    let back = open(&store, at).unwrap().sections;
    assert!(back == was);
    let library = back.capabilities.unwrap();
    assert_eq!(library.provenance(promoted), Some(&record));
    let found = back.capability_address.unwrap();
    assert_eq!(found.content_id(), address().content_id());
    // what a caller does with the two: the address chooses a program, which the library gives them
    let scores = found.log_scores(&["n:1".into()], &[add, promoted]);
    assert!(scores[1] > scores[0]);
    assert!(library.get(promoted).is_some());
}
#[test]
fn programs_without_a_record_of_their_promotion_come_back_without_one() {
    let was = Sections {
        capabilities: Some(ModelLibrary::new(library().0.library().clone()).unwrap()),
        ..Sections::default()
    };
    let (store, at) = stored(&model(), &was, &words());
    let back = open(&store, at).unwrap().sections;
    assert!(back.capabilities.unwrap().provenances().is_empty());
    assert!(back.capability_address.is_none());
}
#[test]
fn program_provenance_is_bound_to_program_and_claim() {
    use qlm_synth::compose::{from_program, Acquisition, CallBounds, Case, VerifyPlan};
    let (all, id, _) = library();
    let mut lib = all.library().clone();
    let op = lib.get(id).unwrap();
    let src = Acquisition {
        request: id,
        search: "term".into(),
        steps: 1,
        max_steps: 10,
        claim: "small integers".into(),
    };
    let plan = VerifyPlan {
        domain: "positive".into(),
        cases: vec![Case {
            inputs: vec![qlm_alu::Value::int(1), qlm_alu::Value::int(2)],
            output: qlm_alu::Value::int(3),
        }],
    };
    let result = from_program(
        &op,
        &src,
        &mut lib,
        &plan,
        &qlm_alu::Alu::new(qlm_alu::Limits::bounded(64, 128)),
        CallBounds {
            work: 20,
            store_bits: 10000,
        },
        &mut qlm_synth::budget::Meter::new(0, 100),
    )
    .unwrap();
    let mut record = result.provenance;
    let model = ModelLibrary::new(lib)
        .unwrap()
        .with_provenance([(id, record.clone())].into())
        .unwrap();
    assert_eq!(model.provenance(id), Some(&record));
    record["acquisition"]["claim"] = json!("other");
    assert!(model.with_provenance([(id, record)].into()).is_err());
}
