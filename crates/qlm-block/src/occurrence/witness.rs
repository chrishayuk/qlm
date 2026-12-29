//! Resolve the live graph at the read boundary. Only inspection follows a detached edge.
use super::ReadError;
use crate::lexical::{attached, detached_form, Rows};
use crate::state::{Graph, NodeId};
use std::collections::HashMap;

/// The refusal of a read whose composition carries no index of the rows its Forms name.
const MISSING_ROWS: &str = "missing row index for the composition";

/// Selection uses log weight. Absence is an omitted edge. A zero score,
/// including one from underflow, cannot represent a live alternative.
pub(crate) fn selection_weight(weight: f64) -> Result<f64, ReadError> {
    if weight.is_finite() && weight > 0. {
        Ok(weight)
    } else {
        Err(ReadError::InvalidSelectionWeight)
    }
}

pub(crate) fn sequence(
    g: &Graph,
    width: usize,
    limit: usize,
) -> Result<crate::state::runs::Path<'_>, ReadError> {
    sequence_of(g, crate::lexical::FORM, width, limit)
}

/// The same reading along any relation from Tokens to forms: the relation's name is the caller's data.
pub(crate) fn sequence_of<'g>(
    g: &'g Graph,
    relation: &str,
    width: usize,
    limit: usize,
) -> Result<crate::state::runs::Path<'g>, ReadError> {
    g.occurrences_in(relation, width, limit, width)
        .map_err(resolution)
}

fn resolution(e: crate::state::runs::Error) -> ReadError {
    use crate::state::runs::Error;
    match e {
        Error::Limit => ReadError::TokenLimit,
        Error::Graph(e) => ReadError::Graph(e),
        Error::Malformed(n) => ReadError::Identity(crate::lexical::Unresolved::Malformed(n)),
        Error::OutsideVocabulary => ReadError::Invalid("token outside the vocabulary"),
    }
}

/// A copy operator may follow extended tokens above its evidence vocabulary.
pub(crate) fn sequence_in(
    g: &Graph,
    width: usize,
    limit: usize,
    input_width: usize,
) -> Result<crate::state::runs::Path<'_>, ReadError> {
    g.occurrences_in(crate::lexical::FORM, width, limit, input_width)
        .map_err(resolution)
}

pub(crate) fn identities(
    g: &Graph,
    width: usize,
    limit: usize,
) -> Result<Vec<(NodeId, NodeId, bool)>, ReadError> {
    Ok(sequence(g, width, limit)?
        .sources()
        .iter()
        .filter(|o| !o.boundary)
        .filter_map(|o| {
            let n = o.token;
            o.form
                .map(|form| (n, form, true))
                .or_else(|| detached_form(g, n).map(|form| (n, form, false)))
        })
        .collect())
}

impl Rows {
    /// Keep the form alongside the outcome until the caller has resolved
    /// witnesses. Spelled forms can exist without a vocabulary row.
    pub(crate) fn member(
        &self,
        g: &Graph,
        token: NodeId,
        width: usize,
    ) -> Result<Option<(NodeId, u32)>, ReadError> {
        let (form, word) = self.outcome(g, token, width)?;
        Ok(form.zip(word))
    }

    pub(crate) fn outcome(
        &self,
        g: &Graph,
        token: NodeId,
        width: usize,
    ) -> Result<(Option<NodeId>, Option<u32>), ReadError> {
        let Some(form) = attached(g, token).map_err(ReadError::Identity)? else {
            return Ok((None, None));
        };
        let rows = self.checked(width).ok_or(MISSING_ROWS)?;
        Ok((Some(form), rows.row(g, form)))
    }

    /// [`Self::member`] for many Tokens of one graph: each Form's row is found once.
    pub(crate) fn members<'a>(&'a self, g: &'a Graph, width: usize) -> Resolver<'a> {
        Resolver {
            rows: self,
            g,
            width,
            found: HashMap::new(),
        }
    }
}

/// The outcomes of a document's Tokens, for the length of one read. The graph cannot change while it is borrowed here,
/// so a Form's row cannot either. Nothing is kept after the read.
pub(crate) struct Resolver<'a> {
    rows: &'a Rows,
    g: &'a Graph,
    width: usize,
    found: HashMap<NodeId, Option<u32>>,
}

impl Resolver<'_> {
    /// What [`Rows::member`] answers for `token`, with the same refusals.
    pub(crate) fn member(&mut self, token: NodeId) -> Result<Option<(NodeId, u32)>, ReadError> {
        let Some(form) = attached(self.g, token).map_err(ReadError::Identity)? else {
            return Ok(None);
        };
        let row = match self.found.get(&form) {
            Some(&row) => row,
            None => {
                let row = (self.rows.checked(self.width))
                    .ok_or(MISSING_ROWS)?
                    .row(self.g, form);
                self.found.insert(form, row);
                row
            }
        };
        Ok(row.map(|row| (form, row)))
    }
}
