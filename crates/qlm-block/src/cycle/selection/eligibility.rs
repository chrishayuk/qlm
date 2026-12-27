//! Whether a node may still be selected: held, eligible, and why not, with the walk over what it depends on.

use super::*;

mod verified;
#[cfg(test)]
pub(in crate::cycle) use verified::verify_writes;
pub(crate) use verified::{apply_verified, checked_value};

pub(super) fn is_true(g: &Graph, n: NodeId, name: &str) -> bool {
    (g.types.get(name)).is_some_and(|t| g.attr(n, t) == Some(&Value::Bool(true)))
}

/// Whether Result `n` is held: committed, or expressed by an observation (a Token's `expresses` edge: a saying
/// holds every Result that explains it, committed or not). Under deferred commitment a held Result is a live
/// hypothesis: it does not expire with its offer, and a mention may be identified with it. The one rule for
/// "this Result is still part of the computation", used by the lifetime traversal and the graph edits.
pub fn is_held(g: &Graph, n: NodeId) -> bool {
    g.kind(n) == Some(NodeKind::Result)
        && (is_true(g, n, names::COMMITTED)
            || (g.types.get(names::EXPRESSES)).is_some_and(|r| {
                (g.incoming(n, r).into_iter()).any(|t| g.kind(t) == Some(NodeKind::Token))
            }))
}

/// Whether node `n` is eligible for current computation (plan #218, C6): it is not expired or rejected, and everything
/// it depends on over [`names::DEPENDENCY`] is current. Historical truth and current eligibility are separate: an edit
/// writes a new version of what it changes (C2, [`crate::slots::supersede`]), the old version keeps what it held, and a
/// Result computed from it stays held (it explains what was observed) and reaches the exact value it read, but it is
/// not eligible, so no read consumes it as an operand. Computed from the graph each time, never stored. Recursively:
/// - a direct source that is not current ([`crate::slots::is_current`]: superseded or retired) makes `n` ineligible;
/// - a source Result must itself be eligible;
/// - a mention source with identity candidates must have at least one eligible candidate (an explanation whose every
///   witness is stale is stale). A mention with no identity is an observation: eligible.
///
/// Committed Results are eligible: an edit that would change one is refused before any mutation. Each node is visited
/// once. A dependency cycle is refused ([`EligibilityError::Cycle`]; the write plan refuses one, so meeting it means the
/// graph was written around it), never defaulted.
pub fn is_eligible(g: &Graph, n: NodeId) -> Result<bool, EligibilityError> {
    Ok(ineligibility(g, n)?.is_none())
}

/// Why node `n` is not eligible, `None` when it is ([`is_eligible`]): the first cause its walk meets, at the node that
/// has it, which may be a source of a source.
pub fn ineligibility(g: &Graph, n: NodeId) -> Result<Option<Ineligible>, EligibilityError> {
    ineligibility_charged(g, n, &mut |_, _| Ok(()))
}

/// Physical admission for the same walk. The callback cannot change
/// dependency order, evidence or eligibility. Charge before following
/// each link, even if the destination is already in the memo.
pub type Visit<'a> = dyn FnMut(u64, u64) -> Result<(), EligibilityError> + 'a;

pub(crate) fn ineligibility_charged(
    g: &Graph,
    n: NodeId,
    visit: &mut Visit<'_>,
) -> Result<Option<Ineligible>, EligibilityError> {
    let mut one = Eligibility::new(g);
    one.members = None;
    one.inspect(n, visit)
}

/// A group of eligibility roots in a single immutable graph borrow.
/// Consumers still check each directed use before consulting a completed
/// verdict. Discard all scratch on error, including in-progress entries.
pub(crate) struct Eligibility<'g> {
    g: &'g Graph,
    memo: std::collections::HashMap<NodeId, Walk>,
    members: Option<crate::cycle::identity::Memberships>,
    rows: u64,
}

impl<'g> Eligibility<'g> {
    pub(crate) fn checked(
        &mut self,
        n: NodeId,
        visit: &mut Visit<'_>,
    ) -> Result<Option<Ineligible>, EligibilityError> {
        visit(1, self.held() + 1)?;
        if verified::checked(self.g, n) {
            return Ok(None);
        }
        self.inspect(n, visit)
    }
    pub(crate) fn new(g: &'g Graph) -> Self {
        Self {
            g,
            memo: Default::default(),
            members: Some(Default::default()),
            rows: 0,
        }
    }
    pub(crate) fn held(&self) -> u64 {
        self.rows + self.memo.len() as u64 + self.members.as_ref().map_or(0, |m| m.held)
    }
    pub(crate) fn inspect(
        &mut self,
        n: NodeId,
        visit: &mut Visit<'_>,
    ) -> Result<Option<Ineligible>, EligibilityError> {
        let result =
            visit(1, self.held() + 1).and_then(|()| ineligible(self.g, n, None, self, visit));
        if result.is_err() {
            self.memo.clear();
            self.members = self.members.take().map(|_| Default::default());
        }
        result
    }
}

/// A cause of ineligibility and the node that has it ([`ineligibility`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ineligible {
    /// A Result whose offer ended without its commitment.
    Expired { node: NodeId },
    /// A Result the cycle's goal test rejected.
    Rejected { node: NodeId },
    /// A source that is not current ([`crate::slots::not_current`]).
    Source {
        node: NodeId,
        cause: NotCurrentCause,
    },
    /// A source read under an identity it no longer has.
    Identity { node: NodeId },
    /// A mention none of whose identity candidates is eligible.
    NoCandidate { node: NodeId },
}

impl std::fmt::Display for Ineligible {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Ineligible::Expired { node } => write!(f, "Result {node} expired"),
            Ineligible::Rejected { node } => write!(f, "Result {node} was rejected"),
            Ineligible::Source { node, cause } => write!(f, "source {node} is {cause}"),
            Ineligible::Identity { node } => write!(f, "source {node} has another identity"),
            Ineligible::NoCandidate { node } => {
                write!(f, "mention {node} has no eligible candidate")
            }
        }
    }
}

/// Why eligibility could not be decided (typed: a reader refuses its read with it, never assumes either answer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EligibilityError {
    Budget,
    Cancelled,
    Identity(crate::cycle::identity::IdentityReadError),
    /// The dependency walk from a node reached `node` again while deciding it: a cycle over [`names::DEPENDENCY`].
    Cycle {
        node: NodeId,
    },
}

impl std::fmt::Display for EligibilityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Budget => f.write_str("eligibility dependency budget"),
            Self::Cancelled => f.write_str("eligibility walk cancelled"),
            Self::Identity(e) => e.fmt(f),
            EligibilityError::Cycle { node } => {
                write!(f, "eligibility: a dependency cycle through node {node}")
            }
        }
    }
}

impl std::error::Error for EligibilityError {}

/// A node's state in one eligibility walk.
#[derive(Clone, Copy)]
enum Walk {
    /// Being decided: meeting it again is a cycle.
    InProgress,
    Decided(Option<Ineligible>),
}

fn ineligible(
    g: &Graph,
    n: NodeId,
    via: Option<Requires>,
    memo: &mut Eligibility<'_>,
    visit: &mut Visit<'_>,
) -> Result<Option<Ineligible>, EligibilityError> {
    match memo.memo.get(&n) {
        Some(Walk::Decided(known)) => return Ok(*known),
        Some(Walk::InProgress) => return Err(EligibilityError::Cycle { node: n }),
        None => {}
    }
    memo.memo.insert(n, Walk::InProgress);
    let result = g.kind(n) == Some(NodeKind::Result);
    let verdict = if result && is_true(g, n, names::COMMITTED) {
        None
    } else if result && is_true(g, n, names::EXPIRED) {
        Some(Ineligible::Expired { node: n })
    } else if result && is_true(g, n, crate::cycle::REJECTED) {
        Some(Ineligible::Rejected { node: n })
    } else {
        let uses = memo
            .members
            .as_ref()
            .map(|_| Uses::project(g, n, memo.held(), visit))
            .transpose()?;
        let held = uses.as_ref().map_or(0, |u| u.held);
        memo.rows += held;
        let result = dependencies(g, n, via, memo, uses.as_ref(), visit);
        memo.rows -= held;
        result?
    };
    memo.memo.insert(n, Walk::Decided(verdict));
    Ok(verdict)
}

impl From<crate::cycle::identity::IdentityReadError> for EligibilityError {
    fn from(err: crate::cycle::identity::IdentityReadError) -> Self {
        Self::Identity(err)
    }
}

// Preserve relation priority, insertion order and short circuiting.
// A failed match costs a visit, never a witness or a memo entry.
fn dependencies(
    g: &Graph,
    n: NodeId,
    via: Option<Requires>,
    memo: &mut Eligibility<'_>,
    uses: Option<&Uses>,
    visit: &mut Visit<'_>,
) -> Result<Option<Ineligible>, EligibilityError> {
    // After a complete pass, the next priority can only start where a
    // lower priority first matched. Keep the suffix, never an edge list.
    let types = names::DEPENDENCY.map(|name| g.types.get(name));
    let mut start = 0;
    for (index, name) in names::DEPENDENCY.into_iter().enumerate() {
        let Some(rel) = types[index] else { continue };
        let rule = names::requires(name).expect("every DEPENDENCY relation has a rule");
        let mut tried = false;
        let mut later = None;
        let mut suffix = g.relation_visits_from(n, types, start);
        let row = uses.map(|u| u.row(index));
        for at in start..start + row.map_or_else(|| suffix.len(), |r| r.len()) {
            let saved = memo.held();
            let d = if let Some(r) = row {
                r[at]
            } else {
                // Reserve before evaluating the typed filter, even on a miss.
                visit(1, saved)?;
                let Some(e) = suffix.next().expect("exact outbound length") else {
                    continue;
                };
                if e.rel != rel {
                    if later.is_none() && types[index + 1..].contains(&Some(e.rel)) {
                        later = Some(at);
                    }
                    continue;
                }
                e.dst
            };
            visit(1, saved + 1)?;
            let mut charge = |reads, held| visit(reads, saved + 1 + held);
            match rule {
                Requires::Any => {
                    // An Every edge can recurse only after check_use
                    // validated this very node's history on this graph.
                    // An entry point or an Any candidate has no such check.
                    if !tried && via != Some(Requires::Every) {
                        crate::cycle::identity::validate_dependency(
                            g,
                            n,
                            memo.members.as_mut(),
                            &mut charge,
                        )?;
                    }
                    tried = true;
                    if ineligible(g, d, Some(rule), memo, visit)?.is_none() {
                        // Short circuit only this relation. Any uninspected
                        // suffix could contain a lower-priority dependency.
                        later.get_or_insert(at + 1);
                        tried = false;
                        break;
                    }
                }
                Requires::Revision | Requires::Every => {
                    let full = matches!(rule, Requires::Every);
                    if full {
                        if let Some(cause) =
                            crate::slots::versions::not_current_charged(g, d, |scratch| {
                                charge(1, scratch)
                            })?
                        {
                            return Ok(Some(Ineligible::Source { node: d, cause }));
                        }
                    }
                    if !crate::cycle::identity::check_use(
                        g,
                        n,
                        d,
                        !full,
                        memo.members.as_mut().zip(uses),
                        &mut charge,
                    )? {
                        return Ok(Some(Ineligible::Identity { node: d }));
                    }
                    if full {
                        if let Some(cause) = ineligible(g, d, Some(rule), memo, visit)? {
                            return Ok(Some(cause));
                        }
                    }
                }
            }
        }
        if tried {
            return Ok(Some(Ineligible::NoCandidate { node: n }));
        }
        if row.is_some() {
            continue;
        }
        let Some(next) = later else { break };
        start = next;
    }
    Ok(None)
}
