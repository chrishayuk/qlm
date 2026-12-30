//! A model of twelve words whose answers come from graph calls. Its base is a bias alone, so whatever tells one text
//! from another here is the programs' work. It is made from plain data, and nobody fitted it.
use qlm_block::{
    invoke::scoped::language::compose,
    saved::{
        provenance::{Record, BASE},
        EntryPoint, Made, Maker, Opened, Result,
    },
    Addressing, Arm, AttentionConfig, Embeddings, Model, ModelLibrary, Readout, Relevance,
    Sections,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub const MAKER: Maker<'static> = Maker {
    by: EntryPoint::GraphCalls,
    engine: [0; 32],
    created: "2026-12-30T00:00:00Z",
};

/// `words`, the `bias` of every outcome, the `library` of programs, and the `graph_calls` over them.
pub fn data() -> Value {
    serde_json::from_str(include_str!("../fixtures/graph_calls/join.json")).unwrap()
}
fn base(bias: &[f64]) -> Model {
    let v1 = bias.len();
    let none = |n: usize| vec![0.0; n];
    Model {
        id: "joined".into(),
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
        attention: AttentionConfig::legacy(1),
        memory: None,
        readout: Readout {
            din: 1,
            v1,
            w: [none(v1), bias.to_vec()].concat(),
        },
    }
}
/// The base with this library and no graph calls.
pub fn programs(library: &Value) -> Opened {
    let data = data();
    let bias: Vec<f64> = serde_json::from_value(data["bias"].clone()).unwrap();
    let programs = qlm_program::capability::json::capabilities(library).unwrap();
    let nobody = Record::of(&json!({"writer": "a test", "sources": []})).unwrap();
    let made = Made {
        model: base(&bias),
        sections: Sections {
            capabilities: Some(ModelLibrary::new(programs).unwrap()),
            ..Sections::default()
        },
        words: serde_json::from_value(data["words"].clone()).unwrap(),
        records: BTreeMap::from([
            (BASE.into(), nobody.clone()),
            ("capabilities".into(), nobody),
        ]),
        population: [0; 32],
        label: None,
        earlier: vec![],
    };
    made.unsaved(MAKER).unwrap()
}
/// The same with these graph calls over it.
pub fn calling(library: &Value, graph: &Value) -> Result<Made> {
    compose(&programs(library), graph)
}
