//! The document's words by their identity on the graph, as every fitted read of this section sees them.
use super::ReadError;
use crate::compose::form_edit::detached_form;
use crate::lexical::{form_of, Unresolved};
use qlm_wgraph::{basics::NodeId, Graph};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Symbol {
    /// The word, by its form on the graph.
    Word(NodeId),
    End,
    /// No identity: not known to be the same word as any other occurrence.
    Unresolved,
}

/// The Tokens in order. `end` is the row of END; a document of more than `max_tokens` is refused.
pub(crate) fn sequence(
    g: &Graph,
    end: usize,
    max_tokens: usize,
) -> Result<Vec<(NodeId, Symbol)>, ReadError> {
    let nodes = g.token_sequence().map_err(ReadError::Graph)?;
    if nodes.len() > max_tokens {
        return Err(ReadError::TokenLimit);
    }
    nodes
        .into_iter()
        .map(|n| {
            // END is the text's structure, not a word: nothing repeats it, and no edit takes it away
            if g.token(n).and_then(|t| usize::try_from(t).ok()) == Some(end) {
                return Ok((n, Symbol::End));
            }
            match form_of(g, n) {
                Ok(form) => Ok((n, Symbol::Word(form))),
                Err(Unresolved::NoForm(_)) => Ok((n, Symbol::Unresolved)),
                Err(e) => Err(ReadError::Identity(e)),
            }
        })
        .collect()
}

/// Every occurrence of a word that has, or had, an identity edge ([`super::Form::identities`]).
pub(super) fn identities(
    g: &Graph,
    end: usize,
    max_tokens: usize,
) -> Result<Vec<(NodeId, NodeId, bool)>, ReadError> {
    let known = |(n, symbol)| match symbol {
        Symbol::Word(form) => Some((n, form, true)),
        Symbol::Unresolved => detached_form(g, n).map(|form| (n, form, false)),
        Symbol::End => None,
    };
    let tokens = sequence(g, end, max_tokens)?;
    Ok(tokens.into_iter().filter_map(known).collect())
}
