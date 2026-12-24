//! The reverse adjacency of one destination. A source occurs once per edge,
//! even for equal endpoints. Its ordinal keeps visits across relation types
//! in insertion order. Single-relation reads need only the requested slice.
use crate::basics::{NodeId, TypeId};

#[derive(Clone, Debug, Default)]
pub(crate) struct Incoming {
    len: usize,
    groups: Vec<Group>,
}

#[derive(Clone, Debug)]
struct Group {
    relation: TypeId,
    entries: Vec<(usize, NodeId)>,
}

impl Incoming {
    pub const EMPTY: Self = Self {
        len: 0,
        groups: Vec::new(),
    };
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn find(&self, rel: TypeId) -> Result<usize, usize> {
        self.groups.binary_search_by_key(&rel, |g| g.relation)
    }

    fn entries(&self, rel: TypeId) -> &[(usize, NodeId)] {
        self.find(rel)
            .map_or(&[], |i| self.groups[i].entries.as_slice())
    }

    fn group(&mut self, rel: TypeId) -> &mut Vec<(usize, NodeId)> {
        let i = self.find(rel).unwrap_or_else(|i| {
            self.groups.insert(
                i,
                Group {
                    relation: rel,
                    entries: vec![],
                },
            );
            i
        });
        &mut self.groups[i].entries
    }

    pub fn push(&mut self, (rel, source): (TypeId, NodeId)) {
        let rank = self.len;
        self.group(rel).push((rank, source));
        self.len += 1;
    }

    // A changed relation keeps its incoming position. Moving destinations
    // removes the old incident edge and appends at the new destination.
    pub fn change(&mut self, old: TypeId, source: NodeId, new: Option<TypeId>) -> bool {
        self.revise(old, source, new).is_some()
    }

    // Return the prior position in the merged incoming order, including
    // duplicate sources and edges of other types.
    pub(crate) fn revise(
        &mut self,
        old: TypeId,
        source: NodeId,
        new: Option<TypeId>,
    ) -> Option<usize> {
        let i = self.find(old).ok()?;
        let entries = &mut self.groups[i].entries;
        let at = entries.iter().position(|&(_, n)| n == source)?;
        let entry = entries.remove(at);
        if entries.is_empty() {
            self.groups.remove(i);
        }
        if let Some(rel) = new {
            let entries = self.group(rel);
            let pos = entries.partition_point(|&(rank, _)| rank < entry.0);
            entries.insert(pos, entry);
        } else {
            self.len -= 1;
            for group in &mut self.groups {
                let start = group.entries.partition_point(|&(rank, _)| rank < entry.0);
                for (rank, _) in &mut group.entries[start..] {
                    *rank -= 1;
                }
            }
        }
        Some(entry.0)
    }

    pub(crate) fn restore(&mut self, rel: TypeId, src: NodeId, rank: usize) {
        for group in &mut self.groups {
            let at = group.entries.partition_point(|&(i, _)| i < rank);
            for (i, _) in &mut group.entries[at..] {
                *i += 1;
            }
        }
        let group = self.group(rel);
        let at = group.partition_point(|&(i, _)| i < rank);
        group.insert(at, (rank, src));
        self.len += 1;
    }

    // Inverse of an append, not a removal of the first equal use.
    pub(crate) fn undo_append(&mut self, rel: TypeId, src: NodeId) {
        let i = self.find(rel).expect("recorded relation");
        let group = &mut self.groups[i].entries;
        self.len -= 1;
        assert_eq!(group.pop(), Some((self.len, src)));
        if group.is_empty() {
            self.groups.remove(i);
        }
    }

    pub fn sources(&self, rel: TypeId) -> impl ExactSizeIterator<Item = NodeId> + '_ {
        self.entries(rel).iter().map(|&(_, src)| src)
    }

    pub fn visits<const N: usize>(
        &self,
        types: [Option<TypeId>; N],
    ) -> impl ExactSizeIterator<Item = Option<NodeId>> + '_ {
        self.typed_visits(types).map(|hit| hit.map(|(_, src)| src))
    }

    pub fn typed_visits<const N: usize>(
        &self,
        types: [Option<TypeId>; N],
    ) -> impl ExactSizeIterator<Item = Option<(TypeId, NodeId)>> + '_ {
        let mut lists = types.map(|t| t.map_or(&[][..], |r| self.entries(r)));
        (0..self.len).map(move |i| {
            let mut hit = None;
            for (ty, list) in types.iter().zip(&mut lists) {
                if let Some(&(rank, source)) = list.first() {
                    if rank == i {
                        hit = ty.map(|rel| (rel, source));
                        *list = &list[1..];
                    }
                }
            }
            hit
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_incidence_matches_ordered_edges_through_edits() {
        let mut reverse = Incoming::default();
        let mut flat = Vec::<(TypeId, NodeId)>::new();
        let mut seed = 17u64;
        for _ in 0..1024 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let source = (seed >> 32) as usize % 7;
            let relation = ((seed >> 48) % 5) as TypeId;
            let pair = (relation, source);
            if seed & 3 == 0 || flat.len() < 10 {
                reverse.push(pair);
                flat.push(pair);
            } else {
                let replace = (seed & 3 == 1).then_some(((seed >> 16) % 5) as TypeId);
                let found = flat.iter().position(|&edge| edge == pair);
                assert_eq!(reverse.change(relation, source, replace), found.is_some());
                if let Some(i) = found {
                    if let Some(r) = replace {
                        flat[i].0 = r;
                    } else {
                        flat.remove(i);
                    }
                }
            }
            assert_eq!(reverse.is_empty(), flat.is_empty());
            for r in 0..=5 {
                let expected = flat.iter().filter(|e| e.0 == r).map(|e| e.1);
                assert!(reverse.sources(r).eq(expected));
                let requested = [None, Some(r), Some(relation), Some(r)];
                let actual = reverse.visits(requested);
                assert_eq!(actual.len(), flat.len());
                assert!(actual.eq(flat
                    .iter()
                    .map(|&(ty, src)| requested.contains(&Some(ty)).then_some(src))));
            }
            assert!(reverse.visits([]).eq(flat.iter().map(|_| None)));
        }
    }
}
