//! What the clause read writes at a word start.
//!
//! - Each clause of a completed sentence becomes one [`NodeKind::Clause`] node, once, with one [`MEMBER`] edge to
//!   each of its Tokens, in their order. Its provenance's `op` ([`CUTS_SUPPLIED`]) says that its boundaries came
//!   from the supplied cut words.
//! - The last Token gets one [`SELECTS`] edge to each earlier clause, weighted by p(clause): the read's choice for
//!   the word after that Token, uncommitted. The edges stay on that Token as history.
//! - [`READ_MADE`] on the Token records that the read was made there (the number of edges), so
//!   a word start is read once, and an edit of the edges is not written over.
//!
//! The edges start at the last Token and not at the position being predicted: a position's prediction runs in a
//! region that is discarded when it returns (`compose::steps::run_chain`), so nothing written there would stay.
//! Everything here is derived: a replay writes it again from the Tokens and the policy.
use super::ClauseRead;
use crate::cycle::{apply_writes, GraphWrite, Place};
use crate::occurrence::ReadError;
use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, NodeKind, Provenance, StateError};

/// A clause's edge to each of its Tokens, in their order.
pub const MEMBER: &str = "clause.member";
/// The edge from a Token to each clause the read considers for the next word, weighted by p(clause).
pub const SELECTS: &str = "clause.selects";
/// On a Token: the number of selects edges the read wrote there.
pub const READ_MADE: &str = "clause.read";
/// The provenance `op` of a clause whose boundaries came from the supplied cut words.
pub const CUTS_SUPPLIED: &str = "clause.cuts.supplied";

// An explicit replacement, including an empty selection, outranks learned writes.
pub(crate) const INTERVENTION: i64 = -3;
const STALE: i64 = -2;
fn marker(g: &Graph, at: NodeId) -> Option<&Value> {
    g.attr(at, g.types.get(READ_MADE)?)
}

/// Invalidate only the pending learned read, atomically with the form edit.
/// Earlier choices remain historical and explicit interventions remain authoritative.
pub(crate) fn invalidate(g: &Graph, writes: &mut Vec<GraphWrite>) -> Result<(), StateError> {
    if g.types.get(READ_MADE).is_none() {
        return Ok(());
    }
    if let Some(&last) = g.token_sequence()?.last() {
        if marker(g, last).is_some_and(|v| *v != Value::int(INTERVENTION)) {
            writes.push(GraphWrite::RemoveEdges {
                from: Place::Node(last),
                relation: SELECTS.into(),
            });
            writes.push(GraphWrite::Attr {
                at: Place::Node(last),
                name: READ_MADE.into(),
                value: Value::int(STALE),
            });
        }
    }
    Ok(())
}

/// The actual edge set, including explicit removal and the witnesses each edge reached.
pub(super) fn live(g: &Graph) -> Result<serde_json::Value, ReadError> {
    use serde_json::json;
    let Some(&last) = g.token_sequence().map_err(ReadError::Graph)?.last() else {
        return Ok(json!({"status":"no_token","edges":[]}));
    };
    let status = match marker(g, last) {
        None => "unread",
        Some(v) if *v == Value::int(STALE) => "invalidated",
        Some(v) if *v == Value::int(INTERVENTION) => "intervention",
        Some(_) => "learned",
    };
    let mut edges = vec![];
    if let Some(t) = g.types.get(SELECTS) {
        for edge in g.edges(last, t) {
            let tokens: Vec<_> = g
                .types
                .get(MEMBER)
                .into_iter()
                .flat_map(|m| g.edges(edge.dst, m))
                .map(|e| e.dst)
                .collect();
            edges.push(json!({"node":edge.dst,"weight":edge.weight,"tokens":tokens}));
        }
    }
    Ok(json!({"token":last,"status":status,"edges":edges}))
}

/// The types the read writes, all derived.
pub(super) const DERIVED: [&str; 3] = [MEMBER, SELECTS, READ_MADE];

impl ClauseRead {
    /// The read at the current word start (see the module docs). False when there is no Token, or the read was
    /// already made at this one.
    pub(super) fn write_selection(&self, g: &mut Graph) -> Result<bool, ReadError> {
        let Some(&last) = g.token_sequence().map_err(ReadError::Graph)?.last() else {
            return Ok(false);
        };
        if marker(g, last).is_some_and(|v| *v != Value::int(STALE)) {
            return Ok(false);
        }
        let found = self.read(g)?;
        let logp = match found.clauses.is_empty() {
            true => vec![],
            false => self.choose(&found)?,
        };
        let member = g.types.get(MEMBER);
        let mut writes = vec![];
        let mut fresh = 0;
        let mut places = vec![];
        for c in &found.clauses {
            let held = member.and_then(|m| {
                (g.incoming(c.start(), m).into_iter()).find(|&n| {
                    g.kind(n) == Some(NodeKind::Clause)
                        && g.edges(n, m)
                            .iter()
                            .map(|e| e.dst)
                            .eq(c.tokens.iter().copied())
                })
            });
            if let Some(n) = held {
                places.push(Place::Node(n));
                continue;
            }
            writes.push(GraphWrite::Node {
                kind: NodeKind::Clause,
                provenance: Provenance {
                    mode: Mode::Supplied,
                    by: None,
                    op: CUTS_SUPPLIED.into(),
                },
            });
            for &t in &c.tokens {
                writes.push(GraphWrite::Edge {
                    from: Place::New(fresh),
                    relation: MEMBER.into(),
                    to: Place::Node(t),
                    weight: 1.0,
                });
            }
            places.push(Place::New(fresh));
            fresh += 1;
        }
        for (to, lp) in places.into_iter().zip(&logp) {
            writes.push(GraphWrite::Edge {
                from: Place::Node(last),
                relation: SELECTS.into(),
                to,
                weight: crate::occurrence::witness::selection_weight(lp.exp())?,
            });
        }
        writes.push(GraphWrite::Attr {
            at: Place::Node(last),
            name: READ_MADE.into(),
            value: Value::int(logp.len() as i64),
        });
        apply_writes(g, None, &writes).map_err(ReadError::Write)?;
        Ok(true)
    }
}
