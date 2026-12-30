//! The reads that no other file here saves: each comes back, answers alike, and follows an edit of what it learned.
use super::{
    composed::{said_with, stage, unsaved},
    small::{model_over, some},
    tools::{edited, open, plus, provenance, revision, run, stored, way, Whole},
};
use knotrail::{ordered2::Value, Id};
use qlm_block::{
    clause_read::{ClauseRead, Data},
    compose::BooleanData,
    mix::{Gate, GateFeature},
    occurrence::{Form, Reuse},
    quantity::scorer::Templates,
    saved::{
        self,
        revision::Revision,
        schema::{role, MODEL_ID},
        Opened, Parts,
    },
    sections::{CompositionStage as Stage, Mixture, Parameter, ReadPolicySection, ReadTemplates},
    AnswerTable, Comparison, ExactConfig, ExactMemory, ExactMix, QuestionStatus, Sections,
};
use serde_json::json;
use std::{collections::HashMap, sync::Arc};

const CONTENT: &str = "content";
const WORDS: [&str; 8] = ["ann", "ben", "cup", "hat", "has", "and", ".", "<unk>"];
const END: u32 = WORDS.len() as u32;
/// "ann has cup and ben has hat . END ben has cup": two clauses, and a word that one of them shares.
pub const FACTS: [u32; 12] = [0, 4, 2, 5, 1, 4, 3, 6, END, 1, 4, 2];
const MOST_TOKENS: usize = 256;

fn whole(sections: Sections) -> Whole {
    Whole {
        model: model_over(WORDS.len()),
        sections,
        words: WORDS.map(String::from).to_vec(),
    }
}
pub fn reuse() -> Whole {
    let mut read: Reuse = serde_json::from_value(json!({
        "version": 3, "text": "sentences/1", "width": WORDS.len() + 1, "unknown": 7, "max_tokens": MOST_TOKENS,
        "rarity_floor": "0.01", "fitted_words": 4,
        "gate": [{"evidence": "native_odds", "scale": "1.0", "weight": "1.0"}],
        "paths": [{"evidence": "rarity", "scale": "2.0", "weight": "0.5"}]}))
    .unwrap();
    read.rarity = some(WORDS.len() + 1).iter().map(|x| x.abs()).collect();
    whole(Sections {
        composition: vec![Stage::Occurrences],
        occurrences: Some(Form::Reuse(read)),
        ..Sections::default()
    })
}
/// The clause read chooses a clause, and the selected read gives its words what they get.
pub fn clauses() -> Whole {
    let mut read: ClauseRead = serde_json::from_value(json!({
        "version": 1, "semantics": "clause-read/2", "text": "sentences/1", "width": WORDS.len() + 1,
        "unknown": 7, "max_tokens": MOST_TOKENS,
        "cuts": {"words": ["and"], "rows": [5], "origin": "supplied"},
        "clause": [{"evidence": "last_clause", "scale": "1.0", "weight": "0.5"},
                   {"evidence": "shared_rarity", "scale": "1.0", "weight": "1.5"}],
        "word": {"evidence": "clause_logp", "scale": "1.0", "weight": "1.0"}}))
    .unwrap();
    read.data = Arc::new(Data {
        links: (0..WORDS.len()).map(|w| w < 6).collect(),
        common: (0..WORDS.len()).map(|w| w == 4).collect(),
    });
    let selected = serde_json::from_value(json!({
        "version": 1, "width": WORDS.len() + 1, "unknown": 7, "max_tokens": MOST_TOKENS,
        "selects": [qlm_block::clause_read::SELECTS], "members": [qlm_block::clause_read::MEMBER],
        "word": {"evidence": "selection_log_weight", "scale": "1.0", "weight": "1.0"}}))
    .unwrap();
    whole(Sections {
        composition: vec![Stage::Clauses, Stage::Selected],
        clauses: Some(read),
        selected: Some(selected),
        ..Sections::default()
    })
}
/// An exact memory.
pub fn memory() -> Whole {
    let text: Vec<u32> = FACTS.iter().copied().cycle().take(100).collect();
    let config = ExactConfig {
        order: 3,
        discount: 0.75,
        floor: 0.01,
    };
    let memory = ExactMemory::build(&text, WORDS.len() + 1, config).unwrap();
    let mix = ExactMix::LogLinear {
        k_base: 0.7,
        w: 0.3,
        floor: 1e-30,
    };
    whole(Sections {
        composition: vec![Stage::ExactMemory],
        exact: Some(Arc::new(memory)),
        mixture: Some(Mixture {
            exact: Some(mix),
            mask_terms: vec![],
        }),
        ..Sections::default()
    })
}

/// What a revision with one other value says, by the way from the model's stage to the node that has it.
type Change<'a> = (usize, &'a [&'static str], &'static str, Value<'a>);
fn acts(was: Whole, changes: &[Change<'_>]) {
    let (mut store, at) = stored(&was.model, &was.sections, &was.words);
    let now: Whole = open(&store, at).unwrap().into();
    let (_, again) = stored(&now.model, &now.sections, &now.words);
    assert_eq!(again, at, "what was opened is saved as what was saved");
    let before = run(now, &FACTS);
    for (place, path, property, value) in changes {
        let edit = {
            let s = revision(&store, at);
            let stage = s.uses(MODEL_ID, role::STAGE).unwrap()[*place];
            super::tools::with_property(&s, way(&s, stage, path), property, *value)
        };
        let next = edited(&mut store, at, &[edit]);
        let after = run(open(&store, next).unwrap().into(), &FACTS);
        assert_ne!(after, before, "{path:?} {property} acts");
    }
    assert_eq!(run(open(&store, at).unwrap().into(), &FACTS), before);
}
#[test]
fn a_reuse_read_comes_back_and_follows_its_weights() {
    let weight = |of| [CONTENT, role::SETTINGS, of, "at_000000"];
    let two = Value::Text("2.0");
    acts(
        reuse(),
        &[
            (0, &weight("gate"), "weight", two),
            (0, &weight("paths"), "weight", two),
        ],
    );
}
#[test]
fn a_clause_read_and_the_read_of_its_choice_come_back_and_follow_their_weights() {
    let two = Value::Text("2.0");
    acts(
        clauses(),
        &[
            (0, &[role::SETTINGS, "clause", "at_000000"], "weight", two),
            (1, &[role::SETTINGS, "word"], "weight", two),
        ],
    );
}
#[test]
fn an_exact_memory_comes_back_and_follows_its_weight() {
    let weight = Value::Float(0.5);
    acts(memory(), &[(0, &[role::SETTINGS, "mix"], "memory", weight)]);
}
#[test]
fn a_mixture_that_no_session_runs_is_not_saved() {
    let mut was = memory();
    was.sections.mixture.as_mut().unwrap().exact = Some(ExactMix::Linear {
        floor: 1e-30,
        gate: Gate {
            bias: -1.0,
            coef: vec![0.5],
        },
        features: vec![GateFeature::LogTotal(2)],
    });
    let parts = Parts {
        model: &was.model,
        sections: &was.sections,
        words: &was.words,
        provenance: &provenance(&was.sections),
    };
    let said = saved::commit(parts).err().unwrap().to_string();
    assert!(said.contains("no session"), "{said}");
}
#[test]
fn a_clause_read_with_other_semantics_is_refused() {
    let was = clauses();
    let (mut store, at) = stored(&was.model, &was.sections, &was.words);
    let edit = {
        let s = revision(&store, at);
        let settings = s.one(s.uses(MODEL_ID, role::STAGE).unwrap()[0], role::SETTINGS);
        super::tools::with_property(
            &s,
            settings.unwrap(),
            "semantics",
            Value::Text("clause-read/1"),
        )
    };
    let next = edited(&mut store, at, &[edit]);
    let said = open(&store, next).err().unwrap().to_string();
    assert!(said.contains("clause"), "{said}");
}

/// How many numbers a word's vector has, and how many weights the templates share.
const WIDTH: usize = 2;
const BUCKETS: u32 = 1024;
/// The composed model with its own scorer, and with answers to yes-or-no questions.
pub fn scored() -> Opened {
    let mut o = unsaved();
    let v = o.words.len();
    let mut templates: Templates =
        serde_json::from_str(include_str!("../fixtures/read_scorer/templates.json")).unwrap();
    templates.buckets = BUCKETS;
    let parameter = |shape, data| Parameter { shape, data };
    let table = |rows: usize| parameter(vec![rows, WIDTH], some(rows * WIDTH));
    let params = [
        (
            "theta",
            parameter(vec![BUCKETS as usize], some(BUCKETS as usize)),
        ),
        ("dense", table(templates.dense.len())),
        ("classes", parameter(vec![v], vec![3.; v])),
        ("vectors", table(v)),
    ];
    o.sections.read_policy = Some(ReadPolicySection {
        name: "test/1".into(),
        description: json!({"features": ["op"], "dims": WIDTH}),
        params: params.map(|(n, a)| (n.to_string(), a)).into(),
    });
    let names = json!({"theta": "theta", "dense": "dense", "word_classes": "classes", "word_vectors": "vectors"});
    o.sections.read_templates = Some(ReadTemplates {
        params: serde_json::from_value(names).unwrap(),
        templates,
    });
    let numeric = &mut o.sections.numeric.as_mut().unwrap().data;
    let answers = |yes, no| HashMap::from([("x5".to_string(), yes), ("x7".to_string(), no)]);
    let all = [
        (QuestionStatus::Match, answers(9., 1.)),
        (QuestionStatus::Mismatch, answers(1., 9.)),
        (QuestionStatus::Unknown, answers(2., 2.)),
    ];
    numeric.boolean = Some(BooleanData {
        gate: numeric.value_gate.clone(),
        comparison: Arc::new(
            Comparison::new(vec![1.; v + 1], 1, false, vec![true; v + 1], 0.4).unwrap(),
        ),
        table: Arc::new(AnswerTable::new(HashMap::from(all), 0.5).unwrap()),
    });
    o.provenance = provenance(&o.sections);
    o
}
/// A text that gives an entity its values, and then asks about it beside two numbers.
pub fn asks() -> Vec<u32> {
    let end = super::common::composed::model().end() as u32;
    vec![22, 5, 7, end, 10, 11, 22, 5, 12, 13, 14, end, 11, 9]
}
#[test]
fn a_scorer_and_yes_or_no_answers_come_back_and_follow_their_numbers() {
    let was = scored();
    let (mut store, at) = stored(&was.model, &was.sections, &was.words);
    let now = open(&store, at).unwrap();
    assert!(now.sections == was.sections);
    let before = said_with(was, None, asks());
    assert_eq!(said_with(now, None, asks()), before);

    let read = |s: &Revision<'_>| s.one(stage(s, "numeric_read"), CONTENT).unwrap();
    let theta = |s: &Revision<'_>| -> Id {
        let all = s.uses(way(s, read(s), &["policy"]), "parameter").unwrap();
        way(s, all[0], &["values", role::BLOCK])
    };
    let other: Vec<u8> = (some(BUCKETS as usize).iter())
        .flat_map(|x| (1. - x * x).to_le_bytes())
        .collect();
    type At<'a> = &'a dyn Fn(&Revision<'_>) -> Id;
    let changes: [(At<'_>, &str, Value<'_>); 3] = [
        (&theta, "values", Value::Bytes(&other)),
        (
            &|s| way(s, read(s), &["answers"]),
            "smoothing",
            Value::Float(5.),
        ),
        (
            &|s| way(s, read(s), &["yes_no_gate"]),
            "b",
            Value::Float(30.),
        ),
    ];
    for (at_node, property, value) in changes {
        let edit = {
            let s = revision(&store, at);
            plus(&s, at_node(&s), property, value)
        };
        let next = edited(&mut store, at, &[edit]);
        let after = said_with(open(&store, next).unwrap(), None, asks());
        assert_ne!(after, before, "{property} acts");
    }
}
