//! Supplied holder lists are interventions. A declared fresh Entity belongs to
//! this Token occurrence, even when a namesake already exists. Reading the
//! holder still resolves the Token on demand. No holder extractor or policy.
use super::{
    edit_request::{GraphEditError, TokenBounds},
    graph_edit::{editable_checked, GraphEdit, MentionEditError},
};
use crate::cycle::{
    apply_writes, identity, GraphWrite, IdentityReason, Place, Resolution, WriteRefusal,
    ENTITY_WORD,
};
use crate::quantity::graph::names::HOLDER;
use qlm_alu::Value;
use qlm_wgraph::{basics::NodeId, Graph, Mode, NodeKind, Provenance};
use std::collections::BTreeSet;

/// One supplied holder occurrence. Existing preserves an unresolved set.
/// Fresh explicitly asserts an independent Entity for an unexamined Token.
/// The expected word prevents silent reinterpretation during reconstruction.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum HolderRef<T = NodeId> {
    Existing(T),
    Fresh { token: T, word: u32 },
}
impl<T> HolderRef<T> {
    pub(super) fn asserted_word(&self) -> Option<u32> {
        match self {
            Self::Existing(_) => None,
            Self::Fresh { word, .. } => Some(*word),
        }
    }
    pub(super) fn token(&self) -> &T {
        match self {
            Self::Existing(t) | Self::Fresh { token: t, .. } => t,
        }
    }
    pub(super) fn by<U, E>(&self, f: impl FnOnce(&T) -> Result<U, E>) -> Result<HolderRef<U>, E> {
        Ok(match self {
            Self::Existing(t) => HolderRef::Existing(f(t)?),
            Self::Fresh { token, word } => HolderRef::Fresh {
                token: f(token)?,
                word: *word,
            },
        })
    }
}
#[derive(Clone, Debug, PartialEq)]
pub enum HolderError {
    Duplicate(NodeId),
    InvalidToken(NodeId),
    NotFresh(NodeId),
    NoEntity(NodeId),
    Identity(identity::IdentityReadError),
    Write(WriteRefusal),
    RegionOpen,
}

pub(super) fn replace(
    g: &mut Graph,
    mention: NodeId,
    holders: Vec<HolderRef>,
    bounds: TokenBounds,
    slot_model: bool,
    visit: &mut crate::cycle::selection::Visit<'_>,
) -> Result<GraphEdit, GraphEditError> {
    use GraphEditError::{Holder, Mention};
    if g.open_regions() != 0 {
        return Err(Holder(HolderError::RegionOpen));
    }
    if holders.len()
        > g.scope_budgets()
            .map_err(|_| Mention(MentionEditError::Budget))?
            .max_edges
        || holders.len() > g.token_nodes().len()
    {
        return Err(Mention(MentionEditError::Budget));
    }
    use crate::cycle::selection::EligibilityError;
    let refuse = |e| match e {
        EligibilityError::Identity(e) => Holder(HolderError::Identity(e)),
        EligibilityError::Cancelled => GraphEditError::Cancelled,
        EligibilityError::Budget => Mention(MentionEditError::Budget),
        other => Mention(MentionEditError::Eligibility(other)),
    };
    editable_checked(g, mention, visit).map_err(|e| match e {
        MentionEditError::Eligibility(EligibilityError::Cancelled) => GraphEditError::Cancelled,
        other => Mention(other),
    })?;
    let mut old = Vec::new();
    if let Some(t) = g.types.get(HOLDER) {
        let mut edges = g.relation_visits(mention, [Some(t)]);
        for _ in 0..edges.len().max(1) {
            visit(1, old.len() as u64 + 1).map_err(refuse)?;
            if let Some(Some(e)) = edges.next() {
                old.push(e.dst);
            }
        }
    }
    // Keep the previous list and at most one membership, three
    // assertions, one candidate and one link per supplied holder.
    let held = old.len() as u64 + 6 * holders.len() as u64 + 1;
    visit(0, held).map_err(refuse)?;
    let mut seen = BTreeSet::new();
    let mut writes = vec![GraphWrite::RemoveEdges {
        from: Place::Node(mention),
        relation: HOLDER.into(),
    }];
    let mut fresh = 0;
    for spec in &holders {
        visit(1, held).map_err(refuse)?;
        let token = *spec.token();
        if !seen.insert(token) {
            return Err(Holder(HolderError::Duplicate(token)));
        }
        let word = g
            .token(token)
            .and_then(|w| u32::try_from(w).ok())
            .filter(|w| *w < bounds.end && Some(*w) != bounds.spelled)
            .ok_or(Holder(HolderError::InvalidToken(token)))?;
        let state =
            identity::resolve_checked(g, token, &mut |n, h| visit(n, held + h)).map_err(refuse)?;
        match spec {
            HolderRef::Existing(_) => {
                let Resolution::Identified(set) = state else {
                    return Err(Holder(HolderError::NoEntity(token)));
                };
                let live = held + 2 * set.len() as u64;
                for (n, _) in set {
                    visit(1, live).map_err(refuse)?;
                    if g.kind(n) != Some(NodeKind::Entity) {
                        return Err(Holder(HolderError::NoEntity(token)));
                    }
                }
            }
            HolderRef::Fresh { word: expected, .. } => {
                // A slot model already owns creation and deferred resolution
                // of its Entities. Never bypass its binding lifecycle.
                if slot_model || state != Resolution::Unexamined || *expected != word {
                    return Err(Holder(HolderError::NotFresh(token)));
                }
                writes.extend([
                    GraphWrite::Node {
                        kind: NodeKind::Entity,
                        provenance: Provenance {
                            mode: Mode::Supplied,
                            by: None,
                            op: HOLDER.into(),
                        },
                    },
                    GraphWrite::Attr {
                        at: Place::New(fresh),
                        name: ENTITY_WORD.into(),
                        value: Value::int(i64::from(word)),
                    },
                    GraphWrite::Identity {
                        mention: Place::Node(token),
                        candidates: vec![(Place::New(fresh), 1.0, IdentityReason::Asserted)],
                    },
                ]);
                fresh += 1;
            }
        }
        writes.push(GraphWrite::Edge {
            from: Place::Node(mention),
            relation: HOLDER.into(),
            to: Place::Node(token),
            weight: 1.0,
        });
    }
    visit(1, held).map_err(refuse)?;
    apply_writes(g, None, &writes).map_err(|e| Holder(HolderError::Write(e)))?;
    Ok(GraphEdit::Holders {
        mention,
        old,
        holders,
    })
}
