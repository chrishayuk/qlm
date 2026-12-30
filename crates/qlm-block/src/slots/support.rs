//! **A slot read over several identities (C3, S2b).** A read takes each focus word's referents from its latest
//! identified or pending mention ([`crate::cycle::identity::resolve`], the one normaliser of identity weights) and never picks
//! one: it reads once per identity *assignment* (one candidate per focus mention) and offers each value at
//! `Σ_a P(a) · offer_a(v)`, `P(a)` the product of the assignment's shares. With one candidate per mention there is one
//! assignment at `P = 1` and the read is the single-referent read, bit for bit.
//!
//! - A focus word with no identified mention reads the Entities labelled with it only when there is exactly one (the
//!   pure memory, which has no Tokens, and an Entity an edit introduced); several are refused
//!   ([`super::SlotWriteError::Ambiguous`]): a read without a mention has no identity edge to depend on.
//! - A mention waiting for its identity ([`crate::cycle::identity::Resolution::Pending`]) offers nothing.
//! - More assignments than the policy's `max_assignments` is a refusal ([`super::SlotWriteError::Assignments`]),
//!   never a truncation and never a fallback to one candidate.
//!
//! **Support nodes.** A settled read that marginalises (several assignments) records, for the value the text said, one
//! [`NodeKind::Support`] node per assignment and supported destination: `slots.support` (the value's word),
//! `slots.support.value → v` (weight `offer_a(v)`), `slots.support.via → e` for each unresolved mention's candidate
//! (weight its share), `derived_from` only the versions leading to that destination and the mentions whose identity it used;
//! the reading Token is `derived_from` each. They are derived (rebuilt by replay, never authoritative). The
//! engine follows only their `derived_from`; the rest is for whoever inspects the graph. A resolved read writes none: its support is its pins.

use super::SlotWriteError;
use crate::cycle::identity::{resolve, Resolution};
use crate::state::NodeId;
use crate::state::{Graph, NodeKind};

/// The declared type of a support node: an attribute holding the supported value's word.
pub const SLOT_SUPPORT: &str = "slots.support";
/// Support node → the value node it supports, weighted by the assignment's own offer.
pub const SUPPORT_VALUE: &str = "slots.support.value";
/// Support node → the candidate an unresolved mention took in the assignment, weighted by its share.
pub const SUPPORT_VIA: &str = "slots.support.via";

/// A focus word's referents.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum FocusSet {
    /// No Entity carries the word.
    Absent,
    /// The latest mention lost its head. It supplies no start and
    /// cannot safely exclude a destination from another start.
    Detached,
    /// Its mention waits for its identity: it offers nothing.
    Waiting,
    /// Each referent with its share (summing to one), and the mention they came from (None: the word's one
    /// labelled Entity, read without a mention).
    Referents {
        mention: Option<NodeId>,
        members: Vec<(NodeId, f64)>,
    },
}

/// One identity assignment of a read.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Assignment {
    /// The product of its shares.
    pub p: f64,
    /// The Entities the read starts from, sorted and distinct.
    pub starts: Vec<NodeId>,
    /// For each unresolved mention (several candidates): (mention, the candidate taken, its share).
    pub via: Vec<(NodeId, NodeId, f64)>,
}

/// What one read reads: its assignments and the Entities it excludes besides each assignment's starts.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ReadScope {
    pub assignments: Vec<Assignment>,
    pub exclude: Vec<NodeId>,
}

impl ReadScope {
    /// Whether the read marginalises (several assignments): only then does it write support nodes.
    pub fn marginalises(&self) -> bool {
        self.assignments.len() > 1
    }
    /// The Entities assignment `a` excludes: its starts and the excluded words' referents.
    pub fn excluded(&self, a: &Assignment) -> Vec<NodeId> {
        let mut out = a.starts.clone();
        out.extend(&self.exclude);
        out
    }
}

/// Resolve before considering older mentions or a label-only read. A pending
/// identity has no candidates yet and must still stop the search.
#[cfg(test)]
pub(crate) fn focus_set(
    g: &Graph,
    sequence: &[NodeId],
    word: u32,
) -> Result<FocusSet, SlotWriteError> {
    focus_set_charged(g, sequence, word, &mut |_, _| Ok(()))
}

pub(crate) fn focus_set_charged(
    g: &Graph,
    sequence: &[NodeId],
    word: u32,
    charge: &mut crate::cycle::selection::Visit<'_>,
) -> Result<FocusSet, SlotWriteError> {
    for &t in sequence.iter().rev() {
        if g.token(t) != Some(i64::from(word)) {
            continue;
        }
        match resolve(g, t).map_err(|e| SlotWriteError::from(e.to_string()))? {
            Resolution::Pending { .. } => return Ok(FocusSet::Waiting),
            Resolution::Identified(members)
                if members
                    .iter()
                    .all(|&(n, _)| g.kind(n) == Some(NodeKind::Entity)) =>
            {
                return Ok(FocusSet::Referents {
                    mention: Some(t),
                    members,
                });
            }
            // A slot requires Entity assignments. A non-Entity alternative
            // cannot be discarded or replaced by an earlier namesake.
            Resolution::Identified(_) => return Ok(FocusSet::Waiting),
            Resolution::Unexamined => {
                // A detached head can leave a revision owned by this
                // Token. It is no longer addressable. Neither an older
                // namesake nor a unique label can supply its referent.
                // Ordinary surface text has no such revision.
                use super::versions::{relation, RelationKey};
                use crate::cycle::selection::names::IDENTITY;
                use crate::slots::versions::names::STATE_OF;
                if let (Some(of), Some(id)) = (g.types.get(STATE_OF), g.types.get(IDENTITY)) {
                    // A valid owner cannot mask a malformed sibling revision.
                    // Check all relations before classifying a detached head.
                    let mut detached = false;
                    charge(1, 0).map_err(SlotWriteError::Eligibility)?;
                    let mut sources = g.arrivals(t).sources(of);
                    for _ in 0..sources.len() {
                        charge(1, 0).map_err(SlotWriteError::Eligibility)?;
                        let v = sources.next().expect("exact reverse length");
                        let key = relation(g, v).map_err(|error| {
                            SlotWriteError::IdentityRead(
                                crate::cycle::identity::IdentityReadError::History {
                                    mention: t,
                                    error,
                                },
                            )
                        })?;
                        detached |= key == RelationKey(id);
                    }
                    if detached {
                        return Ok(FocusSet::Detached);
                    }
                }
            }
        }
    }
    match crate::cycle::construct::labelled(g, word).as_slice() {
        [] => Ok(FocusSet::Absent),
        [e] => Ok(FocusSet::Referents {
            mention: None,
            members: vec![(*e, 1.0)],
        }),
        many => Err(SlotWriteError::Ambiguous {
            word,
            candidates: many.len(),
        }),
    }
}

/// The scope of a read of `focus` excluding `exclude`, at most `max_assignments` assignments.
#[cfg(test)]
pub(crate) fn read_scope(
    g: &Graph,
    focus: &[u32],
    exclude: &[u32],
    max_assignments: usize,
) -> Result<ReadScope, SlotWriteError> {
    read_scope_charged(g, focus, exclude, max_assignments, &mut |_, _| Ok(()))
}

pub(crate) fn read_scope_charged(
    g: &Graph,
    focus: &[u32],
    exclude: &[u32],
    max_assignments: usize,
    charge: &mut crate::cycle::selection::Visit<'_>,
) -> Result<ReadScope, SlotWriteError> {
    let sequence = g.token_sequence().map_err(SlotWriteError::Sequence)?;
    let mut sets = Vec::new();
    let mut detached = false;
    for &w in focus {
        match focus_set_charged(g, &sequence, w, charge)? {
            FocusSet::Referents { mention, members } => sets.push((mention, members)),
            FocusSet::Detached => detached = true,
            FocusSet::Absent | FocusSet::Waiting => {}
        }
    }
    // Each start also excludes its referent from every other start's walk.
    // A damaged start is harmless only when there is no walk.
    if detached && !sets.is_empty() {
        return Err(SlotWriteError::Dependency);
    }
    let count = (sets.iter()).try_fold(1usize, |n, s| n.checked_mul(s.1.len()));
    match count {
        Some(n) if n <= max_assignments => {}
        _ => {
            return Err(SlotWriteError::Assignments {
                count: count.unwrap_or(usize::MAX),
                max: max_assignments,
            })
        }
    }
    let mut assignments = vec![Assignment {
        p: 1.0,
        starts: Vec::new(),
        via: Vec::new(),
    }];
    for (mention, members) in &sets {
        let mut next = Vec::with_capacity(assignments.len() * members.len());
        for a in &assignments {
            for &(e, share) in members {
                let mut b = a.clone();
                b.p *= share;
                b.starts.push(e);
                if let (Some(m), true) = (mention, members.len() > 1) {
                    b.via.push((*m, e, share));
                }
                next.push(b);
            }
        }
        assignments = next;
    }
    for a in &mut assignments {
        a.starts.sort_unstable();
        a.starts.dedup();
    }
    let mut excluded = Vec::new();
    for &w in exclude {
        match focus_set_charged(g, &sequence, w, charge)? {
            FocusSet::Referents { members, .. } => {
                excluded.extend(members.into_iter().map(|m| m.0));
            }
            // No start means no walk and no possible exclusion leak.
            // A live start, however, cannot proceed without its exclusion.
            FocusSet::Detached if !sets.is_empty() => return Err(SlotWriteError::Dependency),
            FocusSet::Detached | FocusSet::Absent | FocusSet::Waiting => {}
        }
    }
    Ok(ReadScope {
        assignments,
        exclude: excluded,
    })
}
