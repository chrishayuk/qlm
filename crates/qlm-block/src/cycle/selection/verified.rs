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

pub(crate) fn verify_writes(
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
    for &n in &roots {
        if check.inspect(n, &mut visit)?.is_some() {
            return Ok(());
        }
    }
    // Every full dependency is recorded by check_use in the membership
    // index (including an empty history). Any candidates and Result states
    // are covered by the node walk. A root that is also a dependency must
    // therefore subscribe to incoming version changes too.
    let bound = check.held();
    visit(0, 2 * bound + roots.len() as u64)?;
    let mut inputs = check
        .memo
        .keys()
        .filter(|n| !roots.contains(n))
        .copied()
        .collect::<BTreeSet<_>>();
    if let Some(m) = check.members.as_ref() {
        inputs.extend(m.observed());
    }
    // Reserve the reverse lookup on every input before installing anything.
    visit(inputs.len() as u64, 2 * bound + roots.len() as u64)?;
    g.remember_checked(Verified, &roots, &inputs, WATCH, VERSION_OF);
    Ok(())
}
