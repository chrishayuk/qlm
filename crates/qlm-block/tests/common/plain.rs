//! Small models from plain data. The base of each is a bias alone, so whatever tells one text from another here is the
//! work of what stands above it: rules, a program, or graph calls.
//!
//! The data holds the `words`, the `bias` of every outcome, and the `read` of a model that has one, with the `library`
//! of the program it runs.
use qlm_block::{
    occurrence::{Form, Program, Read},
    saved::{self, provenance::Record, provenance::BASE, EntryPoint, Made, Maker, Opened},
    sections::CompositionStage,
    Addressing, Arm, AttentionConfig, Embeddings, Model, ModelLibrary, Readout, Relevance,
    Sections,
};
use serde_json::{json, Value};

pub const MAKER: Maker<'static> = Maker {
    by: EntryPoint::GraphCalls,
    engine: [0; 32],
    created: "2026-12-30T00:00:00Z",
};

/// A base model that says `bias` after every text.
fn base(bias: &[f64]) -> Model {
    let v1 = bias.len();
    let none = |n: usize| vec![0.0; n];
    Model {
        id: "plain".into(),
        derivation: None,
        arm: Arm {
            attention: false,
            memory: false,
        },
        v: v1 - 1,
        embed: Embeddings::dense(1, none(v1 + 1)),
        values: None,
        address: Addressing {
            q1: 1,
            eq1: none(v1 + 1),
            bands: [1, 3, 7],
        },
        relevance: Relevance {
            m: none(1),
            bb: [0.0; 4],
            qb: None,
        },
        top: 1,
        attention: AttentionConfig::damped_top(1),
        memory: None,
        readout: Readout {
            din: 1,
            v1,
            w: [none(v1), bias.to_vec()].concat(),
        },
    }
}
/// The programs of a library, by the names they are given in the data.
pub fn library(programs: &Value) -> ModelLibrary {
    ModelLibrary::new(qlm_program::capability::json::capabilities(programs).unwrap()).unwrap()
}
/// The base of this data with these sections above it.
pub fn with(data: &Value, sections: Sections) -> Made {
    let bias: Vec<f64> = serde_json::from_value(data["bias"].clone()).unwrap();
    let nobody = Record::of(&json!({"writer": "a test", "sources": []})).unwrap();
    let parts = saved::parts(&sections).into_iter().chain([BASE]);
    Made {
        model: base(&bias),
        words: serde_json::from_value(data["words"].clone()).unwrap(),
        records: parts.map(|p| (p.to_string(), nobody.clone())).collect(),
        sections,
        population: [0; 32],
        label: None,
        earlier: vec![],
    }
}
/// The model whose one stage is the data's read: a program where there is a library, and rules elsewhere.
pub fn reading(data: &Value) -> Made {
    let library = data.get("library").map(library);
    let read = data["read"].clone();
    let form = match library {
        Some(_) => Form::Program(serde_json::from_value::<Program>(read).unwrap()),
        None => Form::Rules(serde_json::from_value::<Read>(read).unwrap()),
    };
    let sections = Sections {
        occurrences: Some(form),
        capabilities: library,
        composition: vec![CompositionStage::Occurrences],
        ..Sections::default()
    };
    with(data, sections)
}
/// What opening the saved model would give.
pub fn opened(made: &Made) -> Opened {
    made.unsaved(MAKER).unwrap()
}
