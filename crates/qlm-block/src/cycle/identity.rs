//! **Identity (contract C3).** What a mention may be: every candidate node (a Token occurrence, an Entity or a Result)
//! with the strength of the evidence for it and the kind of that evidence. One relation carries it,
//! [`super::selection::names::IDENTITY`], written only by [`super::GraphWrite::Identity`], which sets a mention's whole
//! candidate set in one write (the previous set is replaced). Each edge's evidence kind is the edge's qualifier, one of
//! the closed set [`IdentityReason`] declares; any other qualifier is refused.
//!
//! Weights are unnormalised evidence strengths: [`resolve`] is the one place they are normalised. A set of one
//! candidate is resolved; a set of several is unresolved, and its alternatives coexist. Whether a candidate may be
//! used in current computation is a separate question (eligibility), never encoded here.
//!
//! Identity is a dependency: a mention depends on what it may be, as a Result depends on what it was derived from.
//! [`DEPENDENCY`] lists the dependency relations, and a write that would close a cycle over them is refused.

pub mod reference;
pub use super::selection::names::DEPENDENCY;
use super::selection::names::{AWAITS, DERIVED_FROM, IDENTITY};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind};

/// The prefix of every identity edge qualifier ([`IdentityReason::qualifier`]).
pub const IDENTITY_REASON_PREFIX: &str = "identity.reason/";
/// A consumer of the identity alone names its owner separately. Its
/// derived_from dependency is the immutable revision, so the owner's
/// unrelated derivations are outside this use.
pub(crate) const IDENTITY_USE: &str = "identity.use";
/// The prefix of every pending edge qualifier ([`PendingRole::qualifier`]).
pub const PENDING_ROLE_PREFIX: &str = "pending.role/";

/// The kinds of node a mention may be identified with.
pub const CANDIDATE_KINDS: [NodeKind; 3] = [NodeKind::Token, NodeKind::Entity, NodeKind::Result];

/// The kind of evidence for one identity candidate (the closed set of the identity relation's qualifiers).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IdentityReason {
    /// The candidate has the mention's surface form. Never decisive alone.
    Lexical,
    /// The mention introduces the candidate: nothing earlier matched.
    Introduced,
    /// The text states the identity ("X is Y").
    Asserted,
    /// A saying expresses the candidate (the observed value's held Results).
    Said,
    /// An edit set it (a re-point).
    Intervention,
}

impl IdentityReason {
    /// Every reason, in declaration order.
    pub const ALL: [IdentityReason; 5] = [
        IdentityReason::Lexical,
        IdentityReason::Introduced,
        IdentityReason::Asserted,
        IdentityReason::Said,
        IdentityReason::Intervention,
    ];

    /// The interned name of this reason as an identity edge's qualifier.
    pub const fn qualifier(self) -> &'static str {
        match self {
            IdentityReason::Lexical => "identity.reason/lexical",
            IdentityReason::Introduced => "identity.reason/introduced",
            IdentityReason::Asserted => "identity.reason/asserted",
            IdentityReason::Said => "identity.reason/said",
            IdentityReason::Intervention => "identity.reason/intervention",
        }
    }

    /// The reason a qualifier name declares, if it is one of the closed set.
    pub fn from_qualifier(name: &str) -> Option<IdentityReason> {
        Self::ALL.into_iter().find(|r| r.qualifier() == name)
    }
}

/// What a node still waits for ([`super::GraphWrite::Pending`]): a role the text implies but has not supplied yet.
/// The closed set of the pending relation's qualifiers. A name that might be new is not pending: it gets an identity
/// set with an [`IdentityReason::Introduced`] candidate. Waking is not on the edge: a waiting computation resumes
/// through the one revision signal (eligibility, C6). D4 adds the roles its binding writes retire (operand, unit) when
/// those writes exist; [`PendingRole::Binding`] is the slot binding's (S2b).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PendingRole {
    /// The node's identity (a pronoun with no antecedent yet, "the other one"); an identity write retires it.
    Identity,
    /// A slot binding waits on this mention: the mention (its holder or its target) is not resolved to one referent
    /// yet, so no binding was written (a binding never takes a share). It sits on each unresolved mention of the
    /// binding, which has an identity set; the binding, written once all of them resolve, retires every one in the
    /// same list (D4's wake, S2b-2).
    Binding,
}

impl PendingRole {
    /// Every role, in declaration order.
    pub const ALL: [PendingRole; 2] = [PendingRole::Identity, PendingRole::Binding];

    /// The interned name of this role as a pending edge's qualifier.
    pub const fn qualifier(self) -> &'static str {
        match self {
            PendingRole::Identity => "pending.role/identity",
            PendingRole::Binding => "pending.role/binding",
        }
    }

    /// The role a qualifier name declares, if it is one of the closed set.
    pub fn from_qualifier(name: &str) -> Option<PendingRole> {
        Self::ALL.into_iter().find(|r| r.qualifier() == name)
    }
}

/// The kinds of node a pending role waits in.
pub const PENDING_SCOPE_KINDS: [NodeKind; 1] = [NodeKind::Sentence];

/// Why an identity write was refused (nothing was written).
#[derive(Clone, Debug, PartialEq)]
pub enum IdentityRefusal {
    Malformed(IdentityReadError),
    /// The candidate set is empty: a mention with no candidate has no identity write.
    Empty,
    /// A weight is not finite or not above zero.
    Weight(f64),
    /// A candidate appears twice in the set.
    Duplicate,
    /// A candidate's kind is not one a mention may be ([`CANDIDATE_KINDS`]).
    Kind(NodeKind),
    /// The mention is its own candidate.
    SelfIdentity,
    /// An identity or pending edge was written as a plain edge: each is written only by its own write.
    NotByEdge,
    /// A generic write would change the history of an identity.
    ProtectedRevision(NodeId),
    /// A pending write names a scope whose kind is not one a role waits in ([`PENDING_SCOPE_KINDS`]).
    ScopeKind(NodeKind),
    /// The node already waits for this role.
    AlreadyPending,
    /// A node with an identity set cannot wait for its identity: it is identified.
    Identified,
    /// The weights' ratio cannot be represented in shares (one is too small beside the largest).
    Unrepresentable,
}

impl std::fmt::Display for IdentityRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Malformed(e) => e.fmt(f),
            IdentityRefusal::Empty => write!(f, "an identity set needs at least one candidate"),
            IdentityRefusal::Weight(w) => {
                write!(f, "identity weight {w} is not finite and above zero")
            }
            IdentityRefusal::Duplicate => write!(f, "an identity set names a candidate twice"),
            IdentityRefusal::Kind(k) => {
                write!(f, "a mention cannot be identified with a {k:?} node")
            }
            IdentityRefusal::SelfIdentity => write!(f, "a mention cannot be its own identity"),
            IdentityRefusal::ProtectedRevision(n) => write!(f, "protected identity revision {n}"),
            IdentityRefusal::NotByEdge => {
                write!(
                    f,
                    "identity and pending edges are written only by their own writes"
                )
            }
            IdentityRefusal::ScopeKind(k) => write!(f, "a role cannot wait in a {k:?} node"),
            IdentityRefusal::AlreadyPending => write!(f, "the node already waits for this role"),
            IdentityRefusal::Identified => {
                write!(f, "an identified node cannot wait for its identity")
            }
            IdentityRefusal::Unrepresentable => {
                write!(f, "the identity weights' ratio has no representable shares")
            }
        }
    }
}

/// Why an identity set could not be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdentityReadError {
    /// An identity edge carries no qualifier, or one outside [`IdentityReason`]'s closed set.
    Qualifier { mention: NodeId, candidate: NodeId },
    /// A pending edge carries no qualifier, or one outside [`PendingRole`]'s closed set.
    Role { node: NodeId, scope: NodeId },
    /// The node both waits for its identity and has an identity set (the writes never leave this).
    PendingAndIdentified(NodeId),
    /// The set's evidence ratio cannot be represented in shares (the write refuses such a set).
    Unrepresentable(NodeId),
    /// A mention's identity edges do not head one identity revision ([`revision`]): a malformed graph (the writes
    /// never leave this), never read as unidentified.
    Head { mention: NodeId },
    /// The requested revision is outside the mention's chain.
    ForeignRevision { mention: NodeId, revision: NodeId },
    /// A malformed version chain cannot justify a dependency.
    History {
        mention: NodeId,
        error: crate::slots::versions::VersionError,
    },
}

impl std::fmt::Display for IdentityReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IdentityReadError::Qualifier { mention, candidate } => write!(
                f,
                "identity edge {mention} -> {candidate} has no declared evidence kind"
            ),
            IdentityReadError::Role { node, scope } => {
                write!(f, "pending edge {node} -> {scope} has no declared role")
            }
            IdentityReadError::PendingAndIdentified(n) => {
                write!(f, "node {n} both waits for its identity and has one")
            }
            Self::ForeignRevision { mention, revision } => write!(
                f,
                "revision {revision} does not belong to mention {mention}"
            ),
            Self::History { mention, error } => {
                write!(f, "invalid identity history for {mention}: {error}")
            }
            IdentityReadError::Head { mention } => write!(
                f,
                "mention {mention}'s identity edges do not lead to one identity revision"
            ),
            IdentityReadError::Unrepresentable(n) => {
                write!(
                    f,
                    "node {n}'s identity weights have no representable shares"
                )
            }
        }
    }
}

/// One candidate of a mention's identity set as read from the graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub node: NodeId,
    /// Unnormalised evidence strength.
    pub weight: f64,
    pub reason: IdentityReason,
}

/// The kind of an identity revision node (C2: a stated identity is an event of the text or of an intervention, as a
/// slot version is).
pub const REVISION_KIND: NodeKind = crate::slots::versions::VERSION_KIND;

/// The edges an identity revision holds besides its candidates: its mention (`state_of`) and the revision it
/// supersedes (`version_of`).
pub const REVISION_EXTRA_EDGES: usize = 2;

/// The revisions one dependency edge pins at most: a `derived_from` edge to an identified mention also pins that
/// mention's current revision, written by C1 beside it ([`super::apply_writes`]). Budgets that size a consumer's
/// dependency edges size its pins with this.
pub const PINS_PER_DEPENDENCY: usize = 1;

/// Whether `r` is an identity revision: of [`REVISION_KIND`], holding identity edges and the mention it belongs to.
pub fn is_revision(g: &Graph, r: NodeId) -> bool {
    let has = |name: &str| (g.types.get(name)).is_some_and(|t| !g.edges(r, t).is_empty());
    g.kind(r) == Some(REVISION_KIND)
        && g.types.get(IDENTITY).is_some_and(|t| {
            crate::slots::versions::relation(g, r) == Ok(crate::slots::versions::RelationKey(t))
        })
        && has(IDENTITY)
        && has(crate::effects::state::names::STATE_OF)
}

/// The current identity revision of `mention` (C2, S3 §3): the node its one `identity` edge heads to (None: no
/// identity written). Each identity write adds a revision holding the whole set and superseding the previous one,
/// which keeps its set: what a consumer read through it stays readable ([`history`]), and a consumer pinned to it
/// is no longer eligible once it is superseded ([`super::selection::is_eligible`]).
pub fn revision(g: &Graph, mention: NodeId) -> Result<Option<NodeId>, IdentityReadError> {
    Ok(history(g, mention)?.first().copied())
}

/// A consumer that predates identification lacks the corresponding pin.
/// A pin itself holds qualified candidates, not another mention head.
pub fn read_under_identity(g: &Graph, c: NodeId, d: NodeId) -> Result<bool, IdentityReadError> {
    if is_revision(g, d) {
        let mention = pin_owner(g, d)?;
        return Ok([DERIVED_FROM, IDENTITY_USE].iter().any(|name| {
            g.types
                .get(name)
                .is_some_and(|rel| g.relation_edges(c, rel).any(|e| e.dst == mention))
        }));
    }
    let read = history(g, d)?;
    Ok(read.is_empty()
        || g.types
            .get(DERIVED_FROM)
            .is_some_and(|from| g.relation_edges(c, from).any(|e| read.contains(&e.dst))))
}

fn owner(g: &Graph, r: NodeId) -> Option<NodeId> {
    let rel = g.types.get(crate::effects::state::names::STATE_OF)?;
    let mut edges = g.relation_edges(r, rel);
    let one = edges.next()?;
    (one.qualifier.is_none() && is_revision(g, r) && edges.next().is_none()).then_some(one.dst)
}

/// Every reverse entry scanned for this dependency. Only true entries need history storage.
/// A revision validates the history of its owner. An unrelated Entity
/// with no identity head does not cause a scan of its slot versions.
/// This is an upper bound for admission only. It never resolves a pin.
pub(crate) fn dependency_history(g: &Graph, n: NodeId) -> impl Iterator<Item = bool> + '_ {
    let at = if is_revision(g, n) {
        owner(g, n)
    } else {
        g.types
            .get(IDENTITY)
            .and_then(|id| g.relation_edges(n, id).next())
            .map(|_| n)
    };
    let rel = g.types.get(crate::effects::state::names::STATE_OF);
    at.zip(rel)
        .into_iter()
        .flat_map(move |(at, rel)| g.incoming_visits(at, [Some(rel)]).map(|s| s.is_some()))
}

/// A pin is metadata for a dependency on its owner. Validate both ends
/// before any consumer treats it as evidence about that dependency.
pub(crate) fn pin_owner(g: &Graph, r: NodeId) -> Result<NodeId, IdentityReadError> {
    let mention = owner(g, r).ok_or(IdentityReadError::Head { mention: r })?;
    validate_revision(g, mention, r)?;
    Ok(mention)
}

pub(super) fn validate_dependency(g: &Graph, n: NodeId) -> Result<(), IdentityReadError> {
    if is_revision(g, n) {
        pin_owner(g, n).map(|_| ())
    } else {
        history(g, n).map(|_| ())
    }
}

/// Every identity revision of the mention, newest first. Check membership
/// even for superseded revisions before exposing any part of the chain.
pub fn history(g: &Graph, mention: NodeId) -> Result<Vec<NodeId>, IdentityReadError> {
    use crate::slots::versions;
    let Some(rel) = g.types.get(IDENTITY) else {
        return Ok(vec![]);
    };
    let belongs = |r| owner(g, r) == Some(mention);
    let mut links = g.relation_edges(mention, rel);
    let head = match (links.next(), links.next()) {
        (None, None) => return Ok(vec![]),
        (Some(one), None) if one.qualifier.is_none() && belongs(one.dst) => one.dst,
        _ => return Err(IdentityReadError::Head { mention }),
    };
    let malformed = |error| IdentityReadError::History { mention, error };
    let chain = versions::history(g, Some(head), belongs).map_err(malformed)?;
    if versions::current_of(g, &chain).map_err(malformed)? != Some(head) {
        return Err(IdentityReadError::Head { mention });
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
    let rel = g
        .types
        .get(IDENTITY)
        .ok_or(IdentityReadError::Head { mention })?;
    g.relation_edges(r, rel)
        .map(|e| {
            let reason = (e.qualifier)
                .and_then(|q| IdentityReason::from_qualifier(g.types.name(q)))
                .ok_or(IdentityReadError::Qualifier {
                    mention,
                    candidate: e.dst,
                })?;
            Ok(Candidate {
                node: e.dst,
                weight: e.weight,
                reason,
            })
        })
        .collect()
}

/// The nodes `mention` may be (the identity relation's targets, in written order), for traversals that follow the
/// relation's structure: lifetime, eligibility and edits. Weights and reasons are read with [`candidates`].
pub fn targets(g: &Graph, mention: NodeId) -> Vec<NodeId> {
    // Structural traversal only. Never pick a head from an ambiguous relation.
    match (g.types.get(IDENTITY), revision(g, mention)) {
        (Some(rel), Ok(Some(r))) => g.edges(r, rel).iter().map(|e| e.dst).collect(),
        _ => Vec::new(),
    }
}

/// The roles `node` waits for, each with the scope it waits in, in written order.
pub fn pending(g: &Graph, node: NodeId) -> Result<Vec<(PendingRole, NodeId)>, IdentityReadError> {
    let Some(rel) = g.types.get(AWAITS) else {
        return Ok(Vec::new());
    };
    (g.edges(node, rel).into_iter())
        .map(|e| {
            let role = (e.qualifier)
                .and_then(|q| PendingRole::from_qualifier(g.types.name(q)))
                .ok_or(IdentityReadError::Role { node, scope: e.dst })?;
            Ok((role, e.dst))
        })
        .collect()
}

/// What is known of a mention's identity: three states that never share an encoding, and no reader may take one
/// for another.
#[derive(Clone, Debug, PartialEq)]
pub enum Resolution {
    /// Nothing has examined it: no identity set and no pending identity.
    Unexamined,
    /// It was examined and no candidate has evidence yet: the text implies a referent it has not supplied. It waits in
    /// `scope`.
    Pending { scope: NodeId },
    /// Each candidate with its share of the evidence (summing to one): resolved with one, unresolved with several.
    Identified(Vec<(NodeId, f64)>),
}

/// The identity of `mention`, the one normaliser of identity weights: never an empty distribution and never a guess.
pub fn resolve(g: &Graph, mention: NodeId) -> Result<Resolution, IdentityReadError> {
    let set = candidates(g, mention)?;
    let waits = (pending(g, mention)?.into_iter()).find(|p| p.0 == PendingRole::Identity);
    match (waits, set.is_empty()) {
        (Some(_), false) => Err(IdentityReadError::PendingAndIdentified(mention)),
        (Some((_, scope)), true) => Ok(Resolution::Pending { scope }),
        (None, true) => Ok(Resolution::Unexamined),
        (None, false) => {
            let weights: Vec<f64> = set.iter().map(|c| c.weight).collect();
            let shares = shares(&weights).ok_or(IdentityReadError::Unrepresentable(mention))?;
            Ok(Resolution::Identified(
                set.iter().zip(shares).map(|(c, p)| (c.node, p)).collect(),
            ))
        }
    }
}

/// How evidence reweights an identity set ([`posterior`]): declared model data, never an engine default. `floor` is
/// the least likelihood any candidate keeps: `max(likelihood, floor)`. Above zero it smooths (no evidence eliminates
/// a candidate); zero lets a likelihood of zero take a candidate's share to zero. Reweighting retires and commits
/// nothing: a zero share is still a held alternative.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReweightPolicy {
    floor: f64,
}

impl ReweightPolicy {
    /// Refused unless `0 <= floor < 1`: a floor of one would make every likelihood equal.
    pub fn new(floor: f64) -> Result<ReweightPolicy, PosteriorError<std::convert::Infallible>> {
        if floor.is_finite() && (0.0..1.0).contains(&floor) {
            Ok(ReweightPolicy { floor })
        } else {
            Err(PosteriorError::Floor(floor))
        }
    }

    pub fn floor(&self) -> f64 {
        self.floor
    }
}

/// Why a posterior could not be formed (typed; nothing is assumed).
#[derive(Clone, Debug, PartialEq)]
pub enum PosteriorError<E> {
    /// A floor outside `[0, 1)`.
    Floor(f64),
    /// The identity set could not be read.
    Identity(IdentityReadError),
    /// The mention has no identity set to reweight (it is unexamined or pending).
    NotIdentified(NodeId),
    /// The evidence for a candidate could not be read.
    Evidence(E),
    /// A likelihood outside `[0, 1]`.
    Likelihood { candidate: NodeId, value: f64 },
    /// Every candidate's reweighted evidence is zero: nothing the evidence allows.
    Unsupported(NodeId),
    /// The reweighted shares cannot be represented.
    Unrepresentable(NodeId),
}

/// The posterior identity of `mention` given evidence: each candidate's share is proportional to its evidence weight
/// (the identity edge, as [`resolve`] reads it) times `max(likelihood(candidate), floor)`, normalised by the one
/// normaliser of identity weights (the shares [`resolve`] forms). A candidate whose reweighted weight is zero keeps
/// share zero, in place. Candidates in written order. Derived each time from the graph and the evidence, never stored.
/// D2's supplied-state acceptance and D3's learned reversal are this rule with different likelihoods.
pub fn posterior<E>(
    g: &Graph,
    mention: NodeId,
    policy: &ReweightPolicy,
    mut likelihood: impl FnMut(NodeId) -> Result<f64, E>,
) -> Result<Vec<(NodeId, f64)>, PosteriorError<E>> {
    let set = candidates(g, mention).map_err(PosteriorError::Identity)?;
    if set.is_empty() {
        return Err(PosteriorError::NotIdentified(mention));
    }
    let mut weights = Vec::with_capacity(set.len());
    for c in &set {
        let l = likelihood(c.node).map_err(PosteriorError::Evidence)?;
        if !(l.is_finite() && (0.0..=1.0).contains(&l)) {
            return Err(PosteriorError::Likelihood {
                candidate: c.node,
                value: l,
            });
        }
        weights.push(c.weight * l.max(policy.floor));
    }
    let live: Vec<f64> = weights.iter().copied().filter(|w| *w > 0.0).collect();
    if live.is_empty() {
        return Err(PosteriorError::Unsupported(mention));
    }
    let mut shares = shares(&live)
        .ok_or(PosteriorError::Unrepresentable(mention))?
        .into_iter();
    // one share per live weight, in order: a live weight without one is a mismatch, refused, never a zero
    (set.iter().zip(&weights))
        .map(|(c, &w)| match w > 0.0 {
            true => (shares.next())
                .map(|p| (c.node, p))
                .ok_or(PosteriorError::Unrepresentable(mention)),
            false => Ok((c.node, 0.0)),
        })
        .collect()
}

/// Each weight's share of the total, summing to one, or None when a share cannot be represented. The weights are
/// first rescaled by the largest, so the sum never overflows however large they are; a weight whose share would
/// underflow to zero is unrepresentable, never silently dropped.
pub(crate) fn shares(weights: &[f64]) -> Option<Vec<f64>> {
    let max = weights.iter().copied().fold(0.0_f64, f64::max);
    if !(max.is_finite() && max > 0.0) {
        return None;
    }
    let scaled: Vec<f64> = weights.iter().map(|w| w / max).collect();
    let total: f64 = scaled.iter().sum();
    let out: Vec<f64> = scaled.iter().map(|w| w / total).collect();
    (out.iter().all(|p| p.is_finite() && *p > 0.0)).then_some(out)
}

/// Removes `node`'s pending edges of `role`, keeping its other roles in order; returns how many were removed. The
/// caller has checked that `node` is writable.
pub(crate) fn retire_pending(
    g: &mut Graph,
    node: NodeId,
    role: PendingRole,
) -> Result<usize, qlm_wgraph::StateError> {
    let (Some(rel), Some(q)) = (g.types.get(AWAITS), g.types.get(role.qualifier())) else {
        return Ok(0);
    };
    let (gone, kept): (Vec<_>, Vec<_>) =
        (g.edges(node, rel).into_iter()).partition(|e| e.qualifier == Some(q));
    if gone.is_empty() {
        return Ok(0);
    }
    g.remove_edges(node, rel)?;
    for e in kept {
        g.add_qualified_edge(node, rel, e.dst, e.weight, e.qualifier)?;
    }
    Ok(gone.len())
}

/// The number of `node`'s pending edges of `role` on the graph.
pub(crate) fn pending_count(g: &Graph, node: NodeId, role: PendingRole) -> usize {
    match (g.types.get(AWAITS), g.types.get(role.qualifier())) {
        (Some(rel), Some(q)) => (g.edges(node, rel).iter())
            .filter(|e| e.qualifier == Some(q))
            .count(),
        _ => 0,
    }
}

/// Whether adding the `planned` dependency edges (source, target) closes a cycle, where `existing(s)` gives the
/// targets `s` already depends on that the same list leaves in place. Each planned edge a -> b closes one when b
/// already reaches a. Generic over the node handle, so a list's nodes not yet on the graph are covered.
pub(crate) fn closes_cycle<S: Ord + Copy>(
    planned: &[(S, S)],
    existing: impl Fn(S) -> Vec<S>,
) -> bool {
    use std::collections::BTreeSet;
    let next = |s: S| -> Vec<S> {
        let mut v = existing(s);
        v.extend(planned.iter().filter(|e| e.0 == s).map(|e| e.1));
        v
    };
    planned.iter().any(|&(a, b)| {
        let (mut seen, mut todo) = (BTreeSet::new(), vec![b]);
        while let Some(s) = todo.pop() {
            if s == a {
                return true;
            }
            if seen.insert(s) {
                todo.extend(next(s));
            }
        }
        false
    })
}

#[cfg(test)]
#[path = "identity_tests.rs"]
mod tests;
