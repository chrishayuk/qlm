//! A model of twelve words whose answers come from graph calls. It is made from plain data, and nobody fitted it.
use super::plain;
use qlm_block::{
    invoke::scoped::language::compose,
    saved::{Made, Opened, Result},
    Sections,
};
use serde_json::Value;

/// `words`, the `bias` of every outcome, the `library` of programs, and the `graph_calls` over them.
pub fn data() -> Value {
    serde_json::from_str(include_str!("../fixtures/graph_calls/join.json")).unwrap()
}
/// The base with this library and no graph calls.
pub fn programs(library: &Value) -> Opened {
    let sections = Sections {
        capabilities: Some(plain::library(library)),
        ..Sections::default()
    };
    plain::opened(&plain::with(&data(), sections))
}
/// The same with these graph calls over it.
pub fn calling(library: &Value, graph: &Value) -> Result<Made> {
    compose(&programs(library), graph)
}
