//! Resolve the live graph at the read boundary. Only inspection follows a detached edge.
use super::ReadError;
use crate::lexical::{attached, detached_form, Rows};
use qlm_wgraph::{basics::NodeId, Graph};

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
) -> Result<qlm_wgraph::occurrence::Path<'_>, ReadError> {
    sequence_of(g, crate::lexical::FORM, width, limit)
}

/// The same reading along any relation from Tokens to forms: the relation's name is the caller's data.
pub(crate) fn sequence_of<'g>(
    g: &'g Graph,
    relation: &str,
    width: usize,
    limit: usize,
) -> Result<qlm_wgraph::occurrence::Path<'g>, ReadError> {
    g.occurrences_in(relation, width, limit, width)
        .map_err(resolution)
}

fn resolution(e: qlm_wgraph::occurrence::Error) -> ReadError {
    use qlm_wgraph::occurrence::Error;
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
) -> Result<qlm_wgraph::occurrence::Path<'_>, ReadError> {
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
        let rows = self
            .checked(width)
            .ok_or("missing row index for the composition")?;
        Ok((Some(form), rows.row(g, form)))
    }
}
