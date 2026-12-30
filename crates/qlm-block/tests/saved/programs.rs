//! Acquired programs, their address and contracts, and the graph calls that run them.
use super::{
    small::{model, words},
    tools::{edited, open, revision, stored, with_property, Whole, MOST_WORDS},
};
use knotrail::ordered2::{Body, Edit, Value};
use qlm_block::{
    compose::Composition,
    saved::schema::{label, name, role, MODEL_ID, ORIGIN},
    state::Mode,
    Model, ModelLibrary, Policy, Sections, TextLayer,
};
use qlm_format::Checkpoint;
use serde_json::json;
use std::{collections::BTreeMap, path::Path, sync::Arc};

const JOIN: &str = "tests/fixtures/graph_calls/join";

/// The engine's own frozen fixture.
pub fn joined() -> Whole {
    let ck = Checkpoint::open(Path::new(env!("CARGO_MANIFEST_DIR")).join(JOIN)).unwrap();
    let model = Model::from_checkpoint_base_only(&ck).unwrap();
    Whole {
        model,
        sections: Sections::from_checkpoint(&ck).unwrap(),
        words: ck.vocab.clone(),
    }
}
/// The last distribution after a text whose words arrive unscored, as the fixture's own tests run it.
pub fn last(w: Whole, text: &str) -> Result<Vec<u64>, String> {
    let layer = TextLayer::for_sections(w.words.clone(), &w.sections).unwrap();
    let c = Composition::from_sections(w.sections, &w.words)?.of_checkpoint(&w.model.id);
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
fn winner(p: &[u64]) -> usize {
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

fn library() -> (
    ModelLibrary,
    qlm_program::capability::Id,
    qlm_program::capability::Id,
) {
    use qlm_program::template::{Kind, Ref, Template, TemplateStep};
    use qlm_synth::compose::{from_template, json::provenance_json, CallBounds, Case, VerifyPlan};
    let add = qlm_program::capability::json::operation_from_json(&json!({
        "frame": {"data": 4, "constants": [0, 1]},
        "nodes": [["ADD", 0, 1, 2, 4, 4, [1, 1, 1]]], "operations": [],
        "interface": {"inputs": [1, 2], "output": 0, "memory": "none",
                      "steps": {"base": 6, "per_unit": 4, "max": 16384}}}))
    .unwrap();
    let mut all = qlm_program::capability::Library::new();
    let add = all.insert(&add).unwrap();
    let step = TemplateStep {
        kind: Kind::Invoke,
        op: add,
        operands: vec![Ref::Input(0), Ref::Constant(0)],
    };
    let int = qlm_alu::Value::int;
    let case = |n: i64| Case {
        inputs: vec![int(n)],
        output: int(n + 1),
    };
    let plan = VerifyPlan {
        cases: (0..6).map(case).collect(),
        domain: "integers 0..=5".into(),
    };
    let alu = qlm_alu::Alu::new(qlm_alu::Limits::bounded(64, 128));
    let bounds = CallBounds {
        work: 1000,
        store_bits: 1 << 12,
    };
    let mut meter = qlm_synth::budget::Meter::new(u64::MAX, 1 << 20);
    let p = from_template(
        &Template { steps: vec![step] },
        &[int(1)],
        &mut all,
        &plan,
        &alu,
        bounds,
        &mut meter,
    )
    .unwrap();
    let records = BTreeMap::from([(p.id, provenance_json(&p.provenance))]);
    (
        ModelLibrary::new(all)
            .unwrap()
            .with_provenance(records)
            .unwrap(),
        add,
        p.id,
    )
}
#[test]
fn promoted_programs_their_address_and_their_contracts_come_back() {
    use qlm_block::capability_address::{fit_capability_address, CapabilityRecord};
    let (library, add, promoted) = library();
    let contract = json!({"format": "execution-contract/1", "program": add.to_string(),
        "inputs": [{"type": "integer", "min": "0", "max": "9"}, {"type": "integer", "min": "0", "max": "9"}],
        "outputs": ["integer"], "calls": {},
        "limits": {"total_steps": "4096", "result_bits": "64", "work_bits": "256", "store_bits": "4096"}});
    let id = qlm_program::contract::json::contract(&contract, 64)
        .unwrap()
        .id()
        .to_string();
    let contracts = json!({"version": 1, "policy": "execution-qualification/1",
        "top": {add.to_string(): id.clone()}, "contracts": {id: contract}, "evidence": {}});
    let contracts =
        qlm_block::execution_contracts::ExecutionContracts::from_json(&contracts, &library)
            .unwrap();
    let records = [CapabilityRecord {
        features: vec!["n:1".into()],
        capability: promoted,
    }];
    let address = fit_capability_address(&records, 0.5, &["inputs.count".to_string()]).unwrap();
    let was = Sections {
        capabilities: Some(library),
        capability_address: Some(address),
        execution_contracts: Some(contracts),
        ..Sections::default()
    };
    let (store, at) = stored(&model(), &was, &words());
    assert!(open(&store, at).unwrap().sections == was);
}
