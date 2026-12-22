//! **The identity edit** ([`GraphEditRequest::FormLink`](super::edit_request::GraphEditRequest::FormLink)): takes one
//! occurrence's word identity away, or gives it back. The Token stays in the text and keeps its word; readers of
//! [`crate::lexical::form_of`] find it unresolved until it is attached again.
//!
//! The edge moves between [`FORM`] and [`DETACHED`], so the graph itself holds which form the occurrence had: a
//! spelled word's Token alone does not say. Only the form it had can be given back. Naming another word is a Token
//! edit, not this one.
//!
//! The edge is derived (its writer puts it back whenever the push is replayed), so detaching is an intervention: it is
//! committed to the session's log and re-applied, at its place, by every reconstruction.
use super::graph_edit::GraphEdit;
use crate::cycle::{write_occurrence_lists, GraphWrite, Place, WriteRefusal};
use crate::lexical::{form_of, Unresolved, FORM};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;

/// The relation from an occurrence to the form an identity edit took from it. No read addresses it.
pub const DETACHED: &str = "lexical.detached";

/// Why an identity edit was refused. Nothing was changed.
#[derive(Clone, Debug, PartialEq)]
pub enum FormEditError {
    /// The occurrence has no identity to take away.
    Unresolved(Unresolved),
    /// The occurrence was not detached.
    NotDetached(NodeId),
    /// A region is open on the graph.
    RegionOpen,
    Sequence(qlm_wgraph::StateError),
    Write(WriteRefusal),
}

impl std::fmt::Display for FormEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unresolved(e) => write!(f, "no identity to detach: {e}"),
            Self::NotDetached(n) => write!(f, "Token {n} is not detached from its form"),
            Self::Sequence(e) => write!(f, "identity edit sequence: {e:?}"),
            Self::RegionOpen => f.write_str("an identity edit while a region is open"),
            Self::Write(e) => write!(f, "the identity edit was refused: {e}"),
        }
    }
}

impl std::error::Error for FormEditError {}

/// The form an identity edit took from Token `token`.
pub fn detached_form(g: &Graph, token: NodeId) -> Option<NodeId> {
    let edges = g.edges(token, g.types.get(DETACHED)?);
    edges.first().map(|e| e.dst)
}

/// Moves `token`'s identity edge off (`attached` false) or back; its record.
pub(crate) fn link_form(
    g: &mut Graph,
    token: NodeId,
    attached: bool,
) -> Result<GraphEdit, FormEditError> {
    let (form, from, to) = if attached {
        let form = detached_form(g, token).ok_or(FormEditError::NotDetached(token))?;
        (form, DETACHED, FORM)
    } else {
        let form = form_of(g, token).map_err(FormEditError::Unresolved)?;
        (form, FORM, DETACHED)
    };
    if g.open_regions() > 0 {
        return Err(FormEditError::RegionOpen);
    }
    let mut writes = vec![
        GraphWrite::RemoveEdges {
            from: Place::Node(token),
            relation: from.into(),
        },
        GraphWrite::Edge {
            from: Place::Node(token),
            relation: to.into(),
            to: Place::Node(form),
            weight: 1.0,
        },
    ];
    crate::clause_read::invalidate(g, &mut writes).map_err(FormEditError::Sequence)?;
    write_occurrence_lists(g, &[writes]).map_err(FormEditError::Write)?;
    Ok(GraphEdit::FormLink { token, attached })
}
