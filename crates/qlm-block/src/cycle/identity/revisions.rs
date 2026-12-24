//! The same validated revision chain for current reads, ordered uses and
//! historical inspection. The visitor receives physical visits and peak
//! temporary values, independent of the number of matching candidates.
use super::{Candidate, IdentityReadError, IdentityReason, IDENTITY, IDENTITY_USE, REVISION_KIND};
use crate::cycle::selection::names::DERIVED_FROM;
use qlm_wgraph::{basics::NodeId, Graph};

/// Whether `r` is an identity revision: of [`REVISION_KIND`], holding identity edges and the mention it belongs to.
pub fn is_revision(g: &Graph, r: NodeId) -> bool {
    revision_links(g, r).is_some()
}

// A malformed owner still marks a revision. It must fail validation,
// never fall through to the ordinary unexamined mention case.
struct RevisionLinks {
    owner: Option<NodeId>,
}
fn revision_links(g: &Graph, r: NodeId) -> Option<RevisionLinks> {
    let id = g.types.get(IDENTITY)?;
    let of = g.types.get(crate::effects::state::names::STATE_OF)?;
    if g.kind(r) != Some(REVISION_KIND)
        || crate::slots::versions::relation(g, r) != Ok(crate::slots::versions::RelationKey(id))
    {
        return None;
    }
    let candidates = g.relation_edges(r, id);
    let mut owners = g.relation_edges(r, of);
    if candidates.len() == 0 {
        return None;
    }
    let first = owners.next()?;
    let owner = (first.qualifier.is_none() && owners.len() == 0).then_some(first.dst);
    Some(RevisionLinks { owner })
}

/// The current identity revision of `mention` (C2, S3 §3): the node its one `identity` edge heads to (None: no
/// identity written). Each identity write adds a revision holding the whole set and superseding the previous one,
/// which keeps its set: what a consumer read through it stays readable ([`history`]), and a consumer pinned to it
/// is no longer eligible once it is superseded ([`crate::cycle::selection::is_eligible`]).
pub fn revision(g: &Graph, mention: NodeId) -> Result<Option<NodeId>, IdentityReadError> {
    Ok(history(g, mention)?.first().copied())
}

/// A consumer that predates identification lacks the corresponding pin.
/// A pin itself holds qualified candidates, not another mention head.
pub fn read_under_identity(g: &Graph, c: NodeId, d: NodeId) -> Result<bool, IdentityReadError> {
    check_use(g, c, d, false, None, &mut |_, _| Ok(()))
}

// Identity and ownership are indexed per source. Independently of
// duplicate counts, two exact slices establish presence and cardinality.
// Outside the shared walk, retain the earlier conservative admission
// envelope for historical replay. The read itself is always indexed.
fn revision_cost(g: &Graph, n: NodeId) -> u64 {
    if g.kind(n) == Some(REVISION_KIND) {
        g.out_degree(n) as u64
    } else {
        0
    }
}
fn projected_cost(g: &Graph, n: NodeId, indexed: bool) -> u64 {
    if !indexed {
        return revision_cost(g, n);
    }
    if g.kind(n) != Some(REVISION_KIND) {
        return 0;
    }
    let Some(id) = g.types.get(IDENTITY) else {
        return 0;
    };
    if crate::slots::versions::relation(g, n) == Ok(crate::slots::versions::RelationKey(id)) {
        2
    } else {
        1
    }
}

/// Membership proofs for an immutable group of roots. No consumer's
/// use or eligibility is implied by another consumer's membership.
#[derive(Default)]
pub(in crate::cycle) struct Memberships {
    sets: std::collections::BTreeMap<NodeId, std::collections::BTreeSet<NodeId>>,
    owners: std::collections::BTreeMap<NodeId, NodeId>,
    pub(in crate::cycle) held: u64,
}

impl Memberships {
    fn get<E: From<IdentityReadError>>(
        &mut self,
        g: &Graph,
        mention: NodeId,
        visit: &mut dyn FnMut(u64, u64) -> Result<(), E>,
    ) -> Result<&std::collections::BTreeSet<NodeId>, E> {
        use std::collections::btree_map::Entry;
        match self.sets.entry(mention) {
            Entry::Occupied(v) => {
                visit(1, 0)?;
                Ok(v.into_mut())
            }
            Entry::Vacant(v) => {
                let chain = history_for(g, mention, true, visit)?;
                let count = chain.len() as u64;
                visit(0, 1 + 3 * count)?;
                for &r in &chain {
                    self.owners.insert(r, mention);
                }
                self.held += 1 + 2 * count;
                Ok(v.insert(chain.into_iter().collect()))
            }
        }
    }
}

pub(in crate::cycle) fn check_use<E: From<IdentityReadError>>(
    g: &Graph,
    c: NodeId,
    d: NodeId,
    require_head: bool,
    shared: Option<(&mut Memberships, &super::super::selection::Uses)>,
    visit: &mut dyn FnMut(u64, u64) -> Result<(), E>,
) -> Result<bool, E> {
    let (mut members, uses) = match shared {
        Some((m, u)) => (Some(m), Some(u)),
        None => (None, None),
    };
    if !require_head {
        if let Some((m, u)) = members.as_ref().zip(uses) {
            if let Some(&mention) = m.owners.get(&d) {
                return Ok(u.consumes(mention));
            }
        }
        visit(projected_cost(g, d, members.is_some()), 0)?;
        if let Some(links) = revision_links(g, d) {
            let before = members.as_ref().map_or(0, |m| m.held);
            let mention = checked_owner(g, d, links, members.as_deref_mut(), visit)?;
            if let Some(u) = uses {
                return Ok(u.consumes(mention));
            }
            let extra = members.as_ref().map_or(0, |m| m.held) - before;
            for name in [DERIVED_FROM, IDENTITY_USE] {
                if let Some(rel) = g.types.get(name) {
                    for e in g.relation_visits(c, [Some(rel)]) {
                        visit(1, extra)?;
                        if e.is_some_and(|e| e.dst == mention) {
                            return Ok(true);
                        }
                    }
                }
            }
            return Ok(false);
        }
    }
    let single;
    let (pins, held) = if let Some(m) = members {
        let known = m.sets.contains_key(&d);
        let pins = m.get(g, d, visit)?;
        (pins, if known { 0 } else { 1 + 2 * pins.len() as u64 })
    } else {
        let read = checked_history(g, d, visit)?;
        if read.is_empty() {
            return Ok(!require_head);
        }
        let held = 2 * read.len() as u64;
        visit(0, held)?;
        single = read.into_iter().collect::<std::collections::BTreeSet<_>>();
        (&single, held)
    };
    if pins.is_empty() {
        return Ok(!require_head);
    }
    if let Some(u) = uses {
        return Ok(u.pinned(pins));
    }
    if let Some(from) = g.types.get(DERIVED_FROM) {
        for e in g.relation_visits(c, [Some(from)]) {
            visit(1, held)?;
            if e.is_some_and(|e| pins.contains(&e.dst)) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub(super) fn owner(g: &Graph, r: NodeId) -> Option<NodeId> {
    revision_links(g, r)?.owner
}

/// A pin is metadata for a dependency on its owner. Validate both ends.
pub(crate) fn pin_owner(g: &Graph, r: NodeId) -> Result<NodeId, IdentityReadError> {
    let links = revision_links(g, r).ok_or(IdentityReadError::Head { mention: r })?;
    checked_owner(g, r, links, None, &mut |_, _| Ok(()))
}

fn checked_owner<E: From<IdentityReadError>>(
    g: &Graph,
    r: NodeId,
    links: RevisionLinks,
    members: Option<&mut Memberships>,
    visit: &mut dyn FnMut(u64, u64) -> Result<(), E>,
) -> Result<NodeId, E> {
    let mention = links.owner.ok_or(IdentityReadError::Head { mention: r })?;
    let present = match members {
        Some(m) => m.get(g, mention, visit)?.contains(&r),
        None => checked_history(g, mention, visit)?.contains(&r),
    };
    if !present {
        return Err(IdentityReadError::ForeignRevision {
            mention,
            revision: r,
        }
        .into());
    }
    Ok(mention)
}

pub(in crate::cycle) fn validate_dependency<E: From<IdentityReadError>>(
    g: &Graph,
    n: NodeId,
    visit: &mut dyn FnMut(u64, u64) -> Result<(), E>,
) -> Result<(), E> {
    visit(revision_cost(g, n), 0)?;
    if let Some(links) = revision_links(g, n) {
        checked_owner(g, n, links, None, visit).map(|_| ())
    } else {
        checked_history(g, n, visit).map(|_| ())
    }
}

/// Every identity revision of the mention, newest first. Check membership
/// even for superseded revisions before exposing any part of the chain.
pub fn history(g: &Graph, mention: NodeId) -> Result<Vec<NodeId>, IdentityReadError> {
    checked_history(g, mention, &mut |_, _| Ok(()))
}

pub(crate) fn checked_history<E: From<IdentityReadError>>(
    g: &Graph,
    mention: NodeId,
    visit: &mut dyn FnMut(u64, u64) -> Result<(), E>,
) -> Result<Vec<NodeId>, E> {
    history_for(g, mention, false, visit)
}

fn history_for<E: From<IdentityReadError>>(
    g: &Graph,
    mention: NodeId,
    indexed: bool,
    visit: &mut dyn FnMut(u64, u64) -> Result<(), E>,
) -> Result<Vec<NodeId>, E> {
    use crate::slots::versions;
    let Some(rel) = g.types.get(IDENTITY) else {
        return Ok(vec![]);
    };
    let belongs = |r| owner(g, r) == Some(mention);
    let mut head = None;
    let mut raw = g.relation_visits(mention, [Some(rel)]);
    let mut typed = g.relation_edges(mention, rel);
    let len = if indexed { typed.len() } else { raw.len() };
    for _ in 0..len {
        visit(1, 0)?;
        let e = if indexed {
            typed.next()
        } else {
            raw.next().flatten()
        };
        if e.is_some_and(|e| e.qualifier.is_some() || head.replace(e.dst).is_some()) {
            return Err(IdentityReadError::Head { mention }.into());
        }
    }
    let Some(head) = head else {
        return Ok(vec![]);
    };
    visit(projected_cost(g, head, indexed), 0)?;
    if !belongs(head) {
        return Err(IdentityReadError::Head { mention }.into());
    }
    let malformed = |error| E::from(IdentityReadError::History { mention, error });
    let chain = versions::history_checked(
        g,
        Some(head),
        belongs,
        |n, depth| {
            let rel = g.types.get(crate::effects::state::names::VERSION_OF);
            let edges = if indexed {
                rel.map_or(0, |t| g.relation_edges(n, t).len())
            } else {
                g.relation_visits(n, [rel]).len()
            } as u64;
            let owner = if depth > 1 {
                projected_cost(g, n, indexed)
            } else {
                0
            };
            visit(edges + owner, 2 * depth)
        },
        malformed,
    )?;
    let held = chain.len() as u64;
    // The complete walk already proved each adjacent version_of,
    // revision kind, identity relation and unique owner. A predecessor
    // with an unrejected successor cannot be current. Where that proof
    // stops (head or rejected successor), check all incoming versions.
    let possible = chain
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (i == 0 || crate::cycle::is_rejected(g, chain[i - 1])).then_some(v));
    if versions::current_of_checked(g, possible, |scratch| visit(1, held + scratch), malformed)?
        != Some(head)
    {
        return Err(IdentityReadError::Head { mention }.into());
    }
    Ok(chain)
}

fn validate_revision(g: &Graph, mention: NodeId, r: NodeId) -> Result<(), IdentityReadError> {
    if history(g, mention)?.contains(&r) {
        Ok(())
    } else {
        Err(IdentityReadError::ForeignRevision {
            mention,
            revision: r,
        })
    }
}

/// The current revision's candidates, in written order.
pub fn candidates(g: &Graph, mention: NodeId) -> Result<Vec<Candidate>, IdentityReadError> {
    match revision(g, mention)? {
        Some(r) => read_candidates(g, mention, r),
        None => Ok(vec![]),
    }
}

/// The identity set held by revision `r` of `mention` (current or superseded), in written order.
pub fn revision_candidates(
    g: &Graph,
    mention: NodeId,
    r: NodeId,
) -> Result<Vec<Candidate>, IdentityReadError> {
    validate_revision(g, mention, r)?;
    read_candidates(g, mention, r)
}

fn read_candidates(
    g: &Graph,
    mention: NodeId,
    r: NodeId,
) -> Result<Vec<Candidate>, IdentityReadError> {
    checked_candidates(g, mention, r, &mut |_, _| Ok(()))
}

pub(super) fn checked_candidates<E: From<IdentityReadError>>(
    g: &Graph,
    mention: NodeId,
    r: NodeId,
    visit: &mut dyn FnMut(u64, u64) -> Result<(), E>,
) -> Result<Vec<Candidate>, E> {
    let rel = g
        .types
        .get(IDENTITY)
        .ok_or(IdentityReadError::Head { mention })?;
    let mut choices = vec![];
    for link in g.relation_visits(r, [Some(rel)]) {
        let held = (choices.len() + usize::from(link.is_some())) as u64;
        visit(
            1,
            held * std::mem::size_of::<Candidate>().div_ceil(std::mem::size_of::<f64>()) as u64,
        )?;
        let Some(e) = link else {
            continue;
        };
        let reason = e
            .qualifier
            .and_then(|q| IdentityReason::from_qualifier(g.types.name(q)))
            .ok_or(IdentityReadError::Qualifier {
                mention,
                candidate: e.dst,
            })?;
        choices.push(Candidate {
            node: e.dst,
            weight: e.weight,
            reason,
        });
    }
    Ok(choices)
}
