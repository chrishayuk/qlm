//! A model as a graph in a Knotrail repository: one revision holds the words, what each part learned, how the parts
//! depend on each other, what each part means, and where it all comes from.
//!
//! [`commit`] makes a revision, [`save`] publishes one in a new repository, and [`open`] makes the model of a revision
//! again. [`of_commit`] does the same with one that is not published, so a model answers alike before and after it is
//! saved. A revision is named by its pin, which the caller keeps: a repository can hold several.
//!
//! Knotrail owns the files, revisions, integrity and recovery. What is here is QLM's own: the names of the nodes and
//! uses ([`schema`]), how numbers lie in them (`content`), the parts above the base (`reads`), and the checks that a
//! revision is a model this engine can run ([`meaning`], [`provenance`]).
//!
//! A reader refuses every property and use it does not know, because one that nobody reads would be part of the model
//! and change nothing.
pub mod content;
mod draft;
pub mod meaning;
pub mod provenance;
mod reads;
mod refusal;
pub mod revision;
pub mod schema;

pub use provenance::Provenance;
pub use reads::parts;
pub use refusal::{Refusal, Result};

use crate::{Model, Sections};
use content::{base, table::Words, vocabulary};
use draft::Draft;
use knotrail::{
    ordered2::{Commit, Durability, Graph, Repository, Store},
    Pin,
};
use revision::Revision;
use schema::{label, role, MAIN, MODEL_ID};
use std::path::Path;

/// How many bytes of numbers go into one node: a changed number writes one block again, and a small block costs more
/// nodes. Readers take any size. Measured on the composed model (docs/architecture/persistence.md).
pub const BLOCK_BYTES: usize = 16_000;

/// The parts of a model to be saved.
#[derive(Clone, Copy)]
pub struct Parts<'a> {
    pub model: &'a Model,
    pub sections: &'a Sections,
    pub words: &'a [String],
    pub provenance: &'a Provenance,
}

/// The parts of a model made from a revision. Its id is the revision's name.
#[derive(Clone, Debug)]
pub struct Opened {
    pub model: Model,
    pub sections: Sections,
    pub words: Vec<String>,
    pub provenance: Provenance,
}

/// A revision's name, as text.
pub fn name_of(pin: &Pin) -> String {
    pin.iter().map(|b| format!("{b:02x}")).collect()
}
/// The pin that [`name_of`] wrote.
pub fn pin_of(name: &str) -> Result<Pin> {
    let digit = |b: &u8| b.is_ascii_digit() || (b'a'..=b'f').contains(b);
    let byte = |i: usize| u8::from_str_radix(name.get(i..i + 2)?, 16).ok();
    let whole = name.as_bytes().iter().all(digit);
    let bytes: Option<Vec<u8>> = (0..name.len()).step_by(2).map(byte).collect();
    let pin = bytes.filter(|_| whole).and_then(|b| b.try_into().ok());
    pin.ok_or_else(|| format!("{name:?} names no revision").into())
}

/// The first revision of a model, not yet published.
pub fn commit(parts: Parts<'_>) -> Result<Commit> {
    commit_in(parts, BLOCK_BYTES)
}
/// The same with this many bytes of numbers in a node.
pub fn commit_in(parts: Parts<'_>, block_bytes: usize) -> Result<Commit> {
    let mut draft = Draft::new(block_bytes);
    let id = draft.node(label::MODEL, &base::properties(parts.model)?)?;
    debug_assert_eq!(id, MODEL_ID);
    let (vocabulary, mut nodes) = vocabulary::write(&mut draft, parts.words)?;
    let end = draft.node(label::END, &[])?;
    draft.link(id, role::END, end)?;
    nodes.push(end);
    draft.link(id, role::VOCABULARY, vocabulary)?;
    let words = Words::new(vocabulary, parts.words, &nodes);
    base::write(&mut draft, id, words, parts.model)?;
    let places = reads::write(&mut draft, id, words, parts.sections)?;
    let from = provenance::write(&mut draft, parts.provenance, &places)?;
    draft.link(id, role::PROVENANCE, from)?;
    // a commit names what its graph was made from: for a model, everything it learned from
    draft.commit(parts.provenance.population)
}

/// Publishes a model in a new repository at `to` and names its revision. Refuses a path that is taken.
pub fn save(parts: Parts<'_>, to: &Path) -> Result<Pin> {
    let commit = commit(parts)?;
    let mut repository = Repository::create(to, Durability::Device)?;
    Ok(repository.publish_packed(MAIN, &commit, &[])?)
}

/// The model of a published revision. The files are only read, and verified whole before anything is made of them.
pub fn open(repository: &Path, pin: Pin) -> Result<Opened> {
    of_store(&revision::look(repository)?, pin)
}
/// The model of a revision that is not published.
pub fn of_commit(commit: Commit) -> Result<Opened> {
    let mut store = Store::new();
    let pin = commit.admit(&mut store)?;
    of_store(&store, pin)
}
/// The model of one revision in a store.
pub fn of_store(store: &Store<'_>, pin: Pin) -> Result<Opened> {
    let saved = Revision(Graph::open(store, pin)?);
    let id = name_of(&pin);
    let first = saved.0.get(MODEL_ID)?.record.label;
    if first != label::MODEL {
        return Err(Refusal::NotAModel(first.into()));
    }
    let above = [
        role::VOCABULARY,
        role::END,
        role::STAGE,
        role::CAPABILITIES,
        role::GRAPH_CALLS,
        role::STEP,
        role::PROVENANCE,
    ];
    let roles = [&base::ROLES[..], &above].concat();
    let node = saved.node(MODEL_ID, label::MODEL, &base::NAMES, &roles)?;
    meaning::check(&node, meaning::BASE)?;
    let vocabulary = saved.one(MODEL_ID, role::VOCABULARY)?;
    let (words, mut nodes) = vocabulary::read(&saved, vocabulary)?;
    let end = saved.one(MODEL_ID, role::END)?;
    saved.node(end, label::END, &[], &[])?;
    nodes.push(end);
    let follow = Words::new(vocabulary, &words, &nodes);
    let model = base::read(&saved, &node, follow, id.clone())?;
    let (sections, places) = reads::read(&saved, MODEL_ID, follow, &model)?;
    let provenance = provenance::read(&saved, MODEL_ID, &places)?;
    Ok(Opened {
        model,
        sections,
        words,
        provenance,
    })
}
