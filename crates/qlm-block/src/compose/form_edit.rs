//! **The identity edit** ([`GraphEditRequest::FormLink`](super::edit_request::GraphEditRequest::FormLink)): takes one
//! occurrence's word identity away, or gives it back. The Token stays in the text and keeps its word; readers of
//! [`crate::lexical::form_of`] find it unresolved until it is attached again.
//!
//! What moves is decided and written by the one lexical writer ([`crate::lexical::link_writes`]); this module routes the
//! edit, refuses it while a region is open, and invalidates the clause read's pending selections it changes.
//!
//! The edge is derived (its writer puts it back whenever the push is replayed), so detaching is an intervention: it is
//! committed to the session's log and re-applied, at its place, by every reconstruction.
use super::graph_edit::GraphEdit;
use crate::cycle::{write_occurrence_lists, WriteRefusal};
use crate::lexical::{link_writes, LinkRefusal, Unresolved};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;

/// Why an identity edit was refused. Nothing was changed.
#[derive(Clone, Debug, PartialEq)]
pub enum FormEditError {
    /// The occurrence has no identity to take away.
    Unresolved(Unresolved),
    /// The occurrence was not detached.
    NotDetached(NodeId),
    /// A region is open on the graph.
    RegionOpen,
    Write(WriteRefusal),
    Sequence(qlm_wgraph::StateError),
}

impl std::fmt::Display for FormEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unresolved(e) => write!(f, "no identity to detach: {e}"),
            Self::NotDetached(n) => write!(f, "Token {n} is not detached from its form"),
            Self::RegionOpen => f.write_str("an identity edit while a region is open"),
            Self::Write(e) => write!(f, "the identity edit was refused: {e}"),
            Self::Sequence(e) => write!(f, "identity edit sequence: {e:?}"),
        }
    }
}

impl std::error::Error for FormEditError {}

impl From<LinkRefusal> for FormEditError {
    fn from(e: LinkRefusal) -> Self {
        match e {
            LinkRefusal::Unresolved(u) => Self::Unresolved(u),
            LinkRefusal::NotDetached(n) => Self::NotDetached(n),
        }
    }
}

/// Moves `token`'s identity edge off (`attached` false) or back; its record.
pub(crate) fn link_form(
    g: &mut Graph,
    token: NodeId,
    attached: bool,
) -> Result<GraphEdit, FormEditError> {
    let mut writes = link_writes(g, token, attached)?;
    if g.open_regions() > 0 {
        return Err(FormEditError::RegionOpen);
    }
    crate::clause_read::invalidate(g, &mut writes).map_err(FormEditError::Sequence)?;
    write_occurrence_lists(g, &[writes]).map_err(FormEditError::Write)?;
    Ok(GraphEdit::FormLink { token, attached })
}
