//! What every test here needs: a record of where a model comes from, a store with one revision, and edits of it.
pub use super::common::reopened::{provenance, Dir};
use knotrail::{
    ordered2::{commit, Body, EdgeDecl, Edit, Graph, Outgoing, Store, Value},
    Id, Pin,
};
use qlm_block::{
    compose::Composition,
    saved::{self, revision::Revision, schema::ORIGIN, Opened, Parts, Result},
    state::Mode,
    Model, Policy, Sections,
};
use std::sync::Arc;

/// The model's first revision, in a store.
pub fn stored(model: &Model, sections: &Sections, words: &[String]) -> (Store<'static>, Pin) {
    let provenance = &provenance(sections);
    let parts = Parts {
        model,
        sections,
        words,
        provenance,
    };
    let mut store = Store::new();
    let at = saved::commit(parts).unwrap().admit(&mut store).unwrap();
    (store, at)
}
pub fn open(store: &Store<'_>, at: Pin) -> Result<Opened> {
    saved::of_store(store, at)
}
pub fn revision<'a>(store: &'a Store<'_>, at: Pin) -> Revision<'a> {
    Revision::new(Graph::open(store, at).unwrap())
}
/// A revision with these edits.
pub fn edited(store: &mut Store<'static>, at: Pin, edits: &[Edit]) -> Pin {
    commit(store, &[at], edits).unwrap().admit(store).unwrap()
}
/// The edit that gives one property of a node another value.
pub fn with_property(s: &Revision<'_>, id: Id, name: &str, value: Value<'_>) -> Edit {
    let node = s.graph.get(id).unwrap();
    assert!(
        node.record.get(name).is_some(),
        "{} has no {name}",
        node.record.label
    );
    let other = |(n, v)| (n, if n == name { value } else { v });
    let all: Vec<_> = node.record.properties().map(other).collect();
    Edit::PutNode(id, Body::new(node.record.label, ORIGIN, &all).unwrap())
}
/// The edit that gives a node this property too, or this value of it.
pub fn plus(s: &Revision<'_>, id: Id, name: &str, value: Value<'_>) -> Edit {
    let node = s.graph.get(id).unwrap();
    let mut all: Vec<_> = node.record.properties().collect();
    all.retain(|(n, _)| *n != name);
    all.push((name, value));
    Edit::PutNode(id, Body::new(node.record.label, ORIGIN, &all).unwrap())
}
/// The node at the end of these roles, each the one use of its owner.
pub fn way(s: &Revision<'_>, from: Id, roles: &[&'static str]) -> Id {
    (roles.iter()).fold(from, |id, role| s.one(id, role).unwrap())
}
/// The edit that points one use of `owner` at another node, and changes nothing else about it.
pub fn repoint(s: &Revision<'_>, owner: Id, role: &str, place: usize, to: Id) -> Edit {
    let row = s.graph.row(owner).unwrap();
    let mut uses = row.uses().iter().filter(|u| u.record.label == role);
    let found = uses.nth(place).unwrap();
    let properties: Vec<_> = found.record.properties().collect();
    Edit::ReplaceEdge(EdgeDecl {
        id: found.id,
        target: to,
        port: found.port,
        weight: found.weight,
        body: Body::new(role, ORIGIN, &properties).unwrap(),
    })
}
/// The edit that makes this use one of another role, to the same node.
pub fn renamed(edge: &Outgoing<'_>, role: &str) -> Edit {
    let properties: Vec<_> = edge.record.properties().collect();
    Edit::ReplaceEdge(EdgeDecl {
        id: edge.id,
        target: edge.target,
        port: edge.port,
        weight: edge.weight,
        body: Body::new(role, ORIGIN, &properties).unwrap(),
    })
}
/// A model with its sections and words, as a session takes them.
#[derive(Clone)]
pub struct Whole {
    pub model: Model,
    pub sections: Sections,
    pub words: Vec<String>,
}
impl From<Opened> for Whole {
    fn from(o: Opened) -> Self {
        Whole {
            model: o.model,
            sections: o.sections,
            words: o.words,
        }
    }
}
pub const MOST_WORDS: usize = 256;
/// The bits of every probability after each word of a text, and at its start.
pub fn run(w: Whole, text: &[u32]) -> Vec<Vec<u64>> {
    let c = Composition::from_sections(w.sections, &w.words).unwrap();
    let mut s = c
        .session(Arc::new(w.model), Policy::Threshold, MOST_WORDS)
        .unwrap();
    let mut all = vec![];
    for word in text {
        all.push(s.next_log_probs().unwrap());
        s.push_from(*word, Mode::Observed).unwrap();
    }
    all.push(s.next_log_probs().unwrap());
    all.into_iter()
        .map(|p| p.into_iter().map(f64::to_bits).collect())
        .collect()
}
