//! One number of a published model changed, as another revision of the same repository.
use crate::Outcome;
use knotrail::{
    ordered2::{commit, Body, Edit, Graph, Value},
    Id, Pin,
};
use qlm_block::saved::{
    self, revision,
    schema::{MAIN, MODEL_ID, ORIGIN},
};
use std::{
    collections::{BTreeSet, VecDeque},
    path::Path,
};

pub fn real(repository: &Path, at: Pin, label: &str, property: &str, to: f64) -> Outcome<()> {
    let (mut repository, store) = revision::open_to_edit(repository)?;
    let graph = Graph::open(&store, at)?;
    let id = first(&graph, label)?;
    let node = graph.get(id)?;
    let Some(Value::Float(was)) = node.record.get(property) else {
        return Err(format!("{label} has no real number {property}").into());
    };
    let changed = |(n, v)| (n, if n == property { Value::Float(to) } else { v });
    let all: Vec<_> = node.record.properties().map(changed).collect();
    let edit = Edit::PutNode(id, Body::new(label, ORIGIN, &all)?);
    let next = commit(&store, &[at], &[edit])?;
    let pin = repository.publish(MAIN, &next, &[])?;
    println!(
        "node {id} {property} was {was:?} now {to:?}\nrevision {}",
        saved::name_of(&pin)
    );
    Ok(())
}

/// The nearest node with this label, following uses from the model.
fn first(graph: &Graph<'_>, label: &str) -> Outcome<Id> {
    let (mut seen, mut next) = (BTreeSet::from([MODEL_ID]), VecDeque::from([MODEL_ID]));
    while let Some(id) = next.pop_front() {
        let row = graph.row(id)?;
        if graph.get(id)?.record.label == label {
            return Ok(id);
        }
        next.extend(
            row.uses()
                .iter()
                .map(|u| u.target)
                .filter(|t| seen.insert(*t)),
        );
    }
    Err(format!("no {label}").into())
}
