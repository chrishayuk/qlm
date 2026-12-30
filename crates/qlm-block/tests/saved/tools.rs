//! What every test here needs: a record of where a model comes from, a store with one revision, and edits of it.
use knotrail::{
    ordered2::{commit, Body, EdgeDecl, Edit, Graph, Store, Value},
    Id, Pin,
};
use qlm_block::{
    compose::Composition,
    saved::{
        self,
        provenance::{Provenance, Record, Source, BASE},
        revision::Revision,
        schema::ORIGIN,
        Opened, Parts, Result,
    },
    state::Mode,
    Model, Policy, Sections,
};
use serde_json::json;
use std::{path::PathBuf, sync::Arc};

pub const NOBODY: &str = "tests/saved";

/// A record for every part. They all read one text, and the base model another one too.
pub fn provenance(sections: &Sections) -> Provenance {
    let source = |path: &str, byte| Source {
        path: path.into(),
        sha256: [byte; 32],
    };
    let record = |sources| Record {
        writer: NOBODY.into(),
        sources,
        detail: json!({"lines": 3, "share": 0.5})
            .as_object()
            .unwrap()
            .clone(),
    };
    let all = source("all.txt", 1);
    let above = saved::parts(sections).into_iter();
    let mut records: std::collections::BTreeMap<_, _> = above
        .map(|part| (part.to_string(), record(vec![all.clone()])))
        .collect();
    records.insert(BASE.into(), record(vec![source("base.txt", 2), all]));
    Provenance {
        engine_revision: "a test".into(),
        engine: [3; 32],
        entry_point: "test".into(),
        created: "2026-12-30T00:00:00Z".into(),
        population: [4; 32],
        label: None,
        records,
        earlier: vec![],
    }
}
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
/// An empty directory that is removed with its content at the end.
pub struct Dir(pub PathBuf);
impl Dir {
    pub fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("qlm-saved-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        Dir(dir)
    }
    pub fn file(&self) -> PathBuf {
        self.0.join("model.kt")
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
