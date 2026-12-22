//! Resolve the live graph at the read boundary. Only inspection follows a detached edge.
use super::ReadError;
use crate::lexical::{attached, detached_form, Rows};
use qlm_wgraph::{basics::NodeId, Graph};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Symbol {
    /// The word, by its form on the graph.
    Word(NodeId),
    End,
    /// No identity: not known to be the same word as any other occurrence.
    Unresolved,
}

impl Symbol {
    pub(super) fn same(self, other: Symbol) -> bool {
        match (self, other) {
            (Symbol::Word(a), Symbol::Word(b)) => a == b,
            (Symbol::End, Symbol::End) => true,
            _ => false,
        }
    }
}

pub(super) fn sequence(
    g: &Graph,
    width: usize,
    limit: usize,
) -> Result<Vec<(NodeId, Symbol)>, ReadError> {
    let nodes = g.token_sequence().map_err(ReadError::Graph)?;
    if nodes.len() > limit {
        return Err(ReadError::TokenLimit);
    }
    nodes
        .into_iter()
        .map(|n| {
            let row = g
                .token(n)
                .and_then(|t| usize::try_from(t).ok())
                .filter(|&i| i < width)
                .ok_or(ReadError::Invalid("token outside the vocabulary"))?;
            let symbol = if row + 1 == width {
                Symbol::End
            } else {
                attached(g, n)
                    .map_err(ReadError::Identity)?
                    .map_or(Symbol::Unresolved, Symbol::Word)
            };
            Ok((n, symbol))
        })
        .collect()
}

pub(crate) fn identities(
    g: &Graph,
    width: usize,
    limit: usize,
) -> Result<Vec<(NodeId, NodeId, bool)>, ReadError> {
    let known = |(n, symbol)| match symbol {
        Symbol::Word(form) => Some((n, form, true)),
        Symbol::Unresolved => detached_form(g, n).map(|form| (n, form, false)),
        Symbol::End => None,
    };
    Ok(sequence(g, width, limit)?
        .into_iter()
        .filter_map(known)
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
