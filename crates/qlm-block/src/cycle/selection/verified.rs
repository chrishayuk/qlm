//! Positive eligibility of a group of newly written, pinned consumers.
//! The check runs during settlement. Only the immutable dependency
//! projection is reusable. Rankings, choices and witness paths are not.
use super::{names, Eligibility, EligibilityError, Graph, NodeId, Visit};
use crate::effects::state::names::{STATE_OF, VERSION_OF};
use std::collections::BTreeSet;

struct Verified;
const WATCH: &[&str] = &{
    let [usage, source, identity] = names::DEPENDENCY;
    [usage, source, identity, STATE_OF, VERSION_OF]
};
pub(super) fn checked(g: &Graph, n: NodeId) -> bool {
    g.checked(Verified, n)
}

/// Keep application and proof in the same exclusive borrow. A caller
/// cannot present a prior receipt or one from a different graph.
/// The enclosing settlement transaction rolls back on any refusal.
pub(crate) fn apply_verified(
    g: &mut Graph,
    token: NodeId,
    list: &[crate::cycle::GraphWrite],
    charge: &mut Visit<'_>,
) -> Result<crate::cycle::AppliedWrites, String> {
    let written = crate::cycle::apply_writes(g, Some(token), list).map_err(|e| e.to_string())?;
    verify_writes(g, &written, charge).map_err(|e| e.to_string())?;
    Ok(written)
}

/// Only the immediate receipt of one successful apply_writes on this
/// graph is admissible. Never use a saved, joined or replayed receipt.
pub(in crate::cycle) fn verify_writes(
    g: &mut Graph,
    w: &crate::cycle::AppliedWrites,
    charge: &mut Visit<'_>,
) -> Result<(), EligibilityError> {
    if w.pins.is_empty() {
        return Ok(());
    }
    let mut roots = BTreeSet::new();
    for &(n, _) in &w.pins {
        // Settlement already has the allocation record in id order.
        // Reserve scratch before insertion. inspect pays for the first
        // graph access. Existing consumers cannot gain a mark here.
        charge(0, roots.len() as u64 + 1)?;
        if w.nodes
            .binary_search_by_key(&n, |&(_, id)| id)
            .is_ok_and(|i| w.nodes[i].0 == qlm_wgraph::NodeKind::Event)
        {
            roots.insert(n);
        }
    }
    if roots.is_empty() {
        return Ok(());
    }
    let mut check = Eligibility::new(g);
    let mut visit = |r, h| charge(r, h + roots.len() as u64);
    let mut inputs = BTreeSet::new();
    if !from_receipt(w, &roots, &mut inputs, &mut check, &mut visit)? {
        inputs.clear();
        check = Eligibility::new(g);
        for &n in &roots {
            if check.inspect(n, &mut visit)?.is_some() {
                return Ok(());
            }
        }
    }
    // Every full dependency is recorded by check_use in the membership
    // index (including an empty history). Any candidates and Result states
    // are covered by the node walk. A root that is also a dependency must
    // therefore subscribe to incoming version changes too.
    let bound = check.held() + inputs.len() as u64;
    visit(0, 2 * bound + roots.len() as u64)?;
    inputs.extend(check.memo.keys().filter(|n| !roots.contains(n)).copied());
    if let Some(m) = check.members.as_ref() {
        inputs.extend(m.observed());
    }
    // Reserve the reverse lookup on every input before installing anything.
    visit(inputs.len() as u64, 2 * bound + roots.len() as u64)?;
    g.remember_checked(Verified, &roots, &inputs, WATCH, VERSION_OF);
    Ok(())
}

// An identity.use always pins its revision in the writer. For a newly
// allocated row whose only other dependencies are fresh, unidentified
// Events, the receipt proves the pairing without reading those edges
// back. Check the whole shape before using it. Every use can emit at
// most one pin, so equality of the totals proves one for *each* use.
// This does not imply eligibility of any source or candidate.
fn from_receipt(
    w: &crate::cycle::AppliedWrites,
    roots: &BTreeSet<NodeId>,
    inputs: &mut BTreeSet<NodeId>,
    check: &mut Eligibility<'_>,
    visit: &mut Visit<'_>,
) -> Result<bool, EligibilityError> {
    use super::{ineligible, Requires};
    let mut uses = 0;
    let mut sources = BTreeSet::new();
    let mut pins = BTreeSet::new();
    let mut held = 0;
    for &(src, pin) in &w.pins {
        if roots.contains(&src) {
            visit(0, held + 2)?;
            held += 2 * u64::from(pins.insert(pin));
        }
    }
    for (src, name, dst, _) in &w.edges {
        if !roots.contains(src) {
            continue;
        }
        match names::requires(name) {
            Some(Requires::Revision) => {
                visit(0, held + 1)?;
                held += u64::from(inputs.insert(*dst));
                uses += 1;
            }
            Some(Requires::Every)
                if w.nodes
                    .binary_search_by_key(dst, |&(_, id)| id)
                    .is_ok_and(|i| w.nodes[i].0 == qlm_wgraph::NodeKind::Event) =>
            {
                visit(0, held + 2)?;
                held += 2 * u64::from(sources.insert(*dst));
            }
            Some(_) => return Ok(false),
            None => {}
        }
    }
    if uses != w.pins.iter().filter(|(n, _)| roots.contains(n)).count()
        || w.revisions
            .iter()
            .any(|(m, _)| roots.contains(m) || sources.contains(m))
    {
        return Ok(false);
    }
    let g = check.g;
    let mut charge = |r, h| visit(r, h + held);
    // A source must be current. remember_checked additionally requires
    // *no* incoming version on any input, even a rejected one.
    for n in sources.union(&pins).copied() {
        charge(1, check.held() + 1)?;
        if crate::cycle::is_rejected(g, n) || crate::slots::versions::is_retired(g, n) {
            return Ok(false);
        }
        if pins.contains(&n) {
            // A longer history also needs subscriptions to predecessors.
            // Leave that case to the complete membership walk.
            if let Some(t) = g.types.get(VERSION_OF) {
                charge(1, check.held() + 1)?;
                if g.relation_edges(n, t).len() != 0 {
                    return Ok(false);
                }
            }
        }
        // As with check_use, the writer validated the owner of each pin.
        // Execute ordinary eligibility on every distinct endpoint.
        if ineligible(g, n, Some(Requires::Every), check, &mut charge)?.is_some() {
            return Ok(false);
        }
        inputs.insert(n);
    }
    Ok(true)
}
