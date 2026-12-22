//! Compare and replace existing occurrence links in one logged transaction.
use super::*;
use crate::cycle::{apply_writes, WriteRefusal};
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Change<T> {
    pub source: T,
    pub old: Option<T>,
    pub new: Option<T>,
}
impl<T> Change<T> {
    pub(crate) fn nodes(&self) -> impl Iterator<Item = &T> {
        std::iter::once(&self.source)
            .chain(&self.old)
            .chain(&self.new)
    }
    pub(crate) fn by<U, E>(&self, f: impl Fn(&T) -> Result<U, E>) -> Result<Change<U>, E> {
        Ok(Change {
            source: f(&self.source)?,
            old: self.old.as_ref().map(&f).transpose()?,
            new: self.new.as_ref().map(f).transpose()?,
        })
    }
}
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    Undeclared,
    InvalidSequence,
    InvalidBatch,
    Stale(NodeId),
    Write(WriteRefusal),
}
impl Read {
    pub(crate) fn edit(
        &self,
        g: &mut Graph,
        d: usize,
        changes: &[Change<NodeId>],
    ) -> Result<(), Refusal> {
        if !self.distances().contains(&d) {
            return Err(Refusal::Undeclared);
        }
        let name = relation(d);
        let rel = g.types.get(&name).ok_or(Refusal::Undeclared)?;
        let nodes = g.token_sequence().map_err(|_| Refusal::InvalidSequence)?;
        let mut seen = BTreeSet::new();
        if changes.is_empty() || changes.len() > nodes.len() || g.open_regions() > 0 {
            return Err(Refusal::InvalidBatch);
        }
        let mut writes = vec![];
        for change in changes {
            let Change { source, old, new } = *change;
            if !seen.insert(source)
                || old == new
                || new == Some(source)
                || !old.iter().chain(&new).all(|n| nodes.contains(n))
            {
                return Err(Refusal::InvalidBatch);
            }
            let pos = nodes
                .iter()
                .position(|&n| n == source)
                .ok_or(Refusal::InvalidBatch)?;
            let original = nodes.get(pos + d).copied().ok_or(Refusal::InvalidBatch)?;
            let mut edges = g.relation_edges(source, rel);
            let valid = match (edges.next(), edges.next()) {
                (None, None) => old.is_none() && new == Some(original),
                (Some(e), None) => old == Some(e.dst) && e.weight == 1. && e.qualifier.is_none(),
                _ => false,
            };
            if !valid {
                return Err(Refusal::Stale(source));
            }
            let from = Place::Node(source);
            if old.is_some() {
                writes.push(GraphWrite::RemoveEdges {
                    from: from.clone(),
                    relation: name.clone(),
                });
            }
            if let Some(to) = new {
                writes.push(GraphWrite::Edge {
                    from,
                    relation: name.clone(),
                    to: Place::Node(to),
                    weight: 1.,
                });
            }
        }
        apply_writes(g, None, &writes).map_err(Refusal::Write)?;
        Ok(())
    }
}
