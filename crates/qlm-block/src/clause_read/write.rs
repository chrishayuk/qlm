//! What the clause read writes at a word start.
//!
//! - Each clause of a completed sentence becomes one [`NodeKind::Clause`] node, once, with one [`MEMBER`] edge to
//!   each of its Tokens, in their order. Its provenance's `op` ([`CUTS_SUPPLIED`]) says that its boundaries came
//!   from the supplied cut words.
//! - The last Token gets one [`SELECTS`] edge to each earlier clause, weighted by p(clause): the read's choice for
//!   the word after that Token, uncommitted. It is the only learned choice on the graph: the list that writes it
//!   removes the one before it, which nothing reads any more. What was chosen for an earlier word is read from the
//!   document as it was then. An intervention stays where it was made.
//! - Each of the read's word tables is one [`NodeKind::Collection`] node, written once: a set of words the model
//!   supplied ([`LINKS`], [`COMMON`]). Its provenance's `op` says which table it came
//!   from. Every Form of the document whose word is in the table has one edge to it, so that a declared path can
//!   ask whether a Form is in the set. Every Form the document has at the read is covered; a Form made later
//!   has no edge until the next read. A Form is looked up once and marked ([`LISTED`]): an edit of its edges
//!   is not written over. The tables themselves are still read by [`super::clauses`].
//! - [`READ_MADE`] on the Token records that the read was made there (the number of edges), so
//!   a word start is read once, and an edit of the edges is not written over.
//!
//! The edges start at the last Token and not at the position being predicted: a position's prediction runs in a
//! region that is discarded when it returns (`compose::steps::run_chain`), so nothing written there would stay.
//! Everything here is derived: a replay writes it again from the Tokens and the policy.
use super::ClauseRead;
use crate::cycle::{apply_writes, GraphWrite, Place};
use crate::occurrence::ReadError;
use crate::state::NodeId;
use crate::state::{Graph, Mode, NodeKind, Provenance, StateError};
use qlm_alu::Value;

/// A clause's edge to each of its Tokens, in their order.
pub const MEMBER: &str = "clause.member";
/// The edge from a Token to each clause the read considers for the next word, weighted by p(clause).
pub const SELECTS: &str = "clause.selects";
/// On a Token: the number of selects edges the read wrote there. It stays when a later choice takes their place.
pub const READ_MADE: &str = "clause.read";
/// From a Form to the set of the words that can link two clauses, and to the set of the common words.
pub const LINKS: &str = "clause.links";
pub const COMMON: &str = "clause.common";
/// The provenance `op` of each set: which of the read's word tables it came from.
pub(crate) const LINKS_ARRAY: &str = "clause_read_links";
pub(crate) const COMMON_ARRAY: &str = "clause_read_common";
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

/// The Token before `last` whose learned choice is still on the graph.
fn superseded(g: &Graph, last: NodeId) -> Result<Option<NodeId>, ReadError> {
    let Some(selects) = g.types.get(SELECTS) else {
        return Ok(None);
    };
    let tokens = g.token_sequence().map_err(ReadError::Graph)?;
    let read = tokens.into_iter().rev().filter(|&t| t != last);
    let before = read.map(|t| (t, marker(g, t))).find(|(_, m)| m.is_some());
    Ok(before
        .filter(|(t, m)| {
            *m != Some(&Value::int(INTERVENTION)) && g.outgoing(*t).of(selects).next().is_some()
        })
        .map(|(t, _)| t))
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
pub(super) const DERIVED: [&str; 6] = [MEMBER, SELECTS, READ_MADE, LINKS, COMMON, LISTED];

/// On a Form the read has looked up in its word tables: its edges to the word sets were written then, once.
/// The read does not write them again, so an edit of one stays.
pub const LISTED: &str = "clause.listed";

/// The node of the word set whose provenance names `array`.
pub fn word_set(g: &Graph, array: &str) -> Option<NodeId> {
    let sets = g.nodes_of(NodeKind::Collection);
    let named = |n: &NodeId| g.provenance(*n).is_some_and(|p| p.op == array);
    sets.into_iter().find(named)
}

impl ClauseRead {
    /// The Tokens whose Forms this read has to look at for the word sets: those since the read before it.
    /// All of them when a set is not on the graph yet, or when a Form edit made this read stale (the edit may
    /// have made a Form anywhere), so the cost follows what is new and not the length of the document.
    pub(super) fn unlisted(&self, g: &Graph) -> Result<Vec<NodeId>, ReadError> {
        let mut tokens = g.token_sequence().map_err(ReadError::Graph)?;
        let Some(&last) = tokens.last() else {
            return Ok(tokens);
        };
        let written = [LINKS_ARRAY, COMMON_ARRAY].map(|array| word_set(g, array));
        if written.contains(&None) || marker(g, last).is_some() {
            return Ok(tokens);
        }
        let read = |t: &NodeId| marker(g, *t).is_some();
        let since = tokens.iter().rposition(read).map_or(0, |at| at + 1);
        Ok(tokens.split_off(since))
    }

    /// The writes that put each word table on the graph: its node if it has none (the nodes this list adds
    /// are counted in `fresh`), and for every Form [`Self::unlisted`] gives that is not [`LISTED`] yet, an
    /// edge to each set its word is in, and the mark.
    fn word_set_writes(&self, g: &Graph, fresh: &mut usize) -> Result<Vec<GraphWrite>, ReadError> {
        let listed = g.types.get(LISTED);
        let mut forms = std::collections::BTreeMap::new();
        let mut resolver = self.rows.members(g, self.width);
        for token in self.unlisted(g)? {
            if let Some((form, word)) = resolver.member(token)? {
                if listed.is_none_or(|mark| g.attr(form, mark).is_none()) {
                    forms.insert(form, word as usize);
                }
            }
        }
        let tables = [
            (LINKS, LINKS_ARRAY, &self.data.links),
            (COMMON, COMMON_ARRAY, &self.data.common),
        ];
        let mut writes = vec![];
        for (relation, array, table) in tables {
            let to = match word_set(g, array) {
                Some(node) => Place::Node(node),
                None => {
                    writes.push(GraphWrite::Node {
                        kind: NodeKind::Collection,
                        provenance: Provenance {
                            mode: Mode::Supplied,
                            by: None,
                            op: array.into(),
                        },
                    });
                    *fresh += 1;
                    Place::New(*fresh - 1)
                }
            };
            // END and a spelled word have no entry in a table
            let holds = |word: &usize| table.get(*word).copied().unwrap_or(false);
            for (&form, _) in forms.iter().filter(|(_, word)| holds(word)) {
                writes.push(GraphWrite::Edge {
                    from: Place::Node(form),
                    relation: relation.into(),
                    to: to.clone(),
                    weight: 1.0,
                });
            }
        }
        for &form in forms.keys() {
            writes.push(GraphWrite::Attr {
                at: Place::Node(form),
                name: LISTED.into(),
                value: Value::int(1),
            });
        }
        Ok(writes)
    }

    /// The read at the current word start (see the module docs). False when there is no Token, or the read was
    /// already made at this one.
    pub(super) fn write_selection(&self, g: &mut Graph) -> Result<bool, ReadError> {
        let Some(&last) = g.token_sequence().map_err(ReadError::Graph)?.last() else {
            return Ok(false);
        };
        if marker(g, last).is_some_and(|v| *v != Value::int(STALE)) {
            return Ok(false);
        }
        // the two relations are named after the write, which cannot be undone: refuse before it if they cannot be
        if !g.types.room_for(&DERIVED) {
            return Err(ReadError::Graph(StateError::Budget("type names")));
        }
        let found = self.read(g)?;
        let logp = match found.clauses.is_empty() {
            true => vec![],
            false => self.choose(&found)?,
        };
        let member = g.types.get(MEMBER);
        let mut fresh = 0;
        let mut writes = vec![];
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
        // after the clauses: a first read numbers its Clause nodes as it did before the sets were written
        writes.extend(self.word_set_writes(g, &mut fresh)?);
        if let Some(before) = superseded(g, last)? {
            writes.push(GraphWrite::RemoveEdges {
                from: Place::Node(before),
                relation: SELECTS.into(),
            });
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
        // a table with no word of the document in it wrote no edge: its relation is named all the same, so that
        // "no Form is in the set" is read from the graph and is not an unwritten relation
        for relation in [LINKS, COMMON] {
            g.types.id(relation);
        }
        Ok(true)
    }
}
