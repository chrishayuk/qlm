//! The spelled words a document remembers, as an address: groups of Tokens with equal spellings, one score each.

use crate::reads::{ranked, Address, Scores};
use crate::state::{Graph, NodeId, StateError, TypeId};
use std::collections::BTreeMap;

/// The Tokens that carry a sequence: its length in one dense type and its values in the type named by `rows` and that
/// length. Equal sequences form one group for scoring, and every Token in it keeps its identity.
#[derive(Clone, Copy, Debug)]
pub struct Sequences<'a> {
    pub length: TypeId,
    pub rows: &'a str,
}

impl Sequences<'_> {
    /// First occurrence order, with each group's members in Token order.
    pub fn groups(self, g: &Graph) -> Result<Vec<Vec<NodeId>>, StateError> {
        self.sequence_groups(g, |_, n| n)
    }

    /// Keep each occurrence's zero-based position in the full directed Token
    /// sequence. Non-spelled words count towards age too.
    pub fn occurrences(self, g: &Graph) -> Result<Vec<Vec<(usize, NodeId)>>, StateError> {
        self.sequence_groups(g, |i, n| (i, n))
    }

    fn sequence_groups<T>(
        self,
        g: &Graph,
        item: impl Fn(usize, NodeId) -> T,
    ) -> Result<Vec<Vec<T>>, StateError> {
        let Self { length, rows } = self;
        let mut groups: Vec<Vec<T>> = Vec::new();
        let mut at = BTreeMap::new();
        for (i, n) in g.token_sequence()?.into_iter().enumerate() {
            let Some(row) = g.dense(n, length) else {
                continue;
            };
            let &[l] = row else {
                return Err(StateError::Malformed("invalid sequence length"));
            };
            let width = l as usize;
            let v = g
                .types
                .get(&format!("{rows}{width}"))
                .and_then(|t| g.dense(n, t))
                .filter(|r| r.len() == width && width as f64 == l)
                .ok_or(StateError::Malformed("missing sequence row"))?;
            let key: Vec<_> = v.iter().map(|x| x.to_bits()).collect();
            let group = *at.entry(key).or_insert_with(|| {
                groups.push(vec![]);
                groups.len() - 1
            });
            groups[group].push(item(i, n));
        }
        Ok(groups)
    }
}

/// The querying node carries one score per group. The caller cannot
/// substitute another node for the row's candidate.
pub struct Typed<'a> {
    pub candidates: Sequences<'a>,
    pub row: TypeId,
}
impl Address for Typed<'_> {
    fn scores(&self, g: &Graph, from: NodeId) -> Result<Scores, StateError> {
        let row = g
            .dense(from, self.row)
            .ok_or(StateError::Malformed("missing score row"))?;
        let groups = self.candidates.groups(g)?;
        if row.len() != groups.len() {
            return Err(StateError::Malformed(
                "score row and typed candidates disagree",
            ));
        }
        ranked(
            groups
                .iter()
                .map(|group| group[0])
                .zip(row.iter().copied())
                .collect(),
        )
    }
}
