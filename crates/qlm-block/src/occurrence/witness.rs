//! Resolve the live graph at the read boundary. Only inspection follows a detached edge.
use super::ReadError;
use crate::lexical::{attached, detached_form, Rows};
use qlm_wgraph::{basics::NodeId, Graph};

pub(crate) fn sequence(
    g: &Graph,
    width: usize,
    limit: usize,
) -> Result<qlm_wgraph::occurrence::Path<'_>, ReadError> {
    sequence_in(g, width, limit, width)
}

/// A copy operator may follow extended tokens above its evidence vocabulary.
pub(crate) fn sequence_in(
    g: &Graph,
    width: usize,
    limit: usize,
    input_width: usize,
) -> Result<qlm_wgraph::occurrence::Path<'_>, ReadError> {
    use qlm_wgraph::occurrence::Error;
    g.occurrences_in(crate::lexical::FORM, width, limit, input_width)
        .map_err(|e| match e {
            Error::Limit => ReadError::TokenLimit,
            Error::Graph(e) => ReadError::Graph(e),
            Error::Malformed(n) => ReadError::Identity(crate::lexical::Unresolved::Malformed(n)),
            Error::OutsideVocabulary => ReadError::Invalid("token outside the vocabulary"),
        })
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
        let Some(form) = attached(g, token).map_err(ReadError::Identity)? else {
            return Ok(None);
        };
        let rows = self
            .checked(width)
            .ok_or("missing row index for the composition")?;
        Ok(rows.row(g, form).map(|id| (form, id)))
    }
}
