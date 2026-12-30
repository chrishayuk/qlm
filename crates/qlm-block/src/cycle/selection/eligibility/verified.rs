//! Positive eligibility of a group of newly written, pinned consumers.
//! The check runs during settlement. Only the immutable dependency
//! projection is reusable. Rankings, choices and witness paths are not.
use super::{names, Eligibility, EligibilityError, Graph, NodeId, Visit};
use crate::slots::versions::names::{RELATION, RETIRED, VALUE_OF};
use crate::slots::versions::names::{STATE_OF, VERSION_OF};
use crate::state::Watched;
use std::collections::{BTreeMap, BTreeSet};

struct Verified;
/// Everything that eligibility reads by name.
const WATCH: Watched = Watched {
    edges: &{
        let [usage, source, identity] = names::DEPENDENCY;
        [usage, source, identity, STATE_OF, VERSION_OF, VALUE_OF]
    },
    reverse: VERSION_OF,
    attributes: &[
        names::COMMITTED,
        names::EXPIRED,
        crate::cycle::REJECTED,
        RETIRED,
        RELATION,
    ],
};
pub(super) fn checked(g: &Graph, n: NodeId) -> bool {
    g.checked(Verified, n)
}

pub(crate) fn checked_value(
    rows: &mut crate::reads::walk::NumberedRows<'_>,
    n: NodeId,
    rel: Option<crate::state::TypeId>,
) -> Option<Option<NodeId>> {
    rows.checked_link(Verified, n, rel)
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
    let mut single = BTreeMap::new();
    let written =
        crate::cycle::writes::apply_checked(g, Some(token), list, charge, Some(&mut single))
            .map_err(|e| e.to_string())?;
    verify_writes(g, &written, &single, charge).map_err(|e| e.to_string())?;
    Ok(written)
}

/// Only the immediate receipt of one successful apply_writes on this
/// graph is admissible. Never use a saved, joined or replayed receipt.
pub(in crate::cycle) fn verify_writes(
    g: &mut Graph,
    w: &crate::cycle::AppliedWrites,
    single: &BTreeMap<NodeId, NodeId>,
    charge: &mut Visit<'_>,
) -> Result<(), EligibilityError> {
    let mut charge = |r, h| charge(r, h + 2 * single.len() as u64);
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
            .is_ok_and(|i| w.nodes[i].0 == crate::state::NodeKind::Event)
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

    let currency = from_receipt(w, &roots, &mut inputs, single, &mut check, &mut visit)?;
    if currency.is_none() {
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
    let bound =
        check.held() + inputs.len() as u64 + currency.as_ref().map_or(0, |s| s.len() as u64);
    visit(0, 2 * bound + roots.len() as u64)?;
    inputs.extend(check.memo.keys().filter(|n| !roots.contains(n)).copied());
    if let Some(m) = check.members.as_ref() {
        inputs.extend(m.observed());
    }
    // An identity choice needs one eligible candidate. A leaf reached
    // through Any has no currency requirement. Neither does the owner of
    // a pinned use. Every nested history or directed use passes through
    // Memberships. On such a read, require the complete reverse check.
    let leaves_only = check
        .members
        .as_ref()
        .is_some_and(|m| m.observed().next().is_none());
    let current = currency.as_ref().filter(|_| leaves_only).unwrap_or(&inputs);
    visit(current.len() as u64, 2 * bound + roots.len() as u64)?;
    // The subscriptions need at most a second copy of each input.
    // Root counts, ordinal requests and installed records each hold
    // at most one key/value pair (and an option tag) per root.
    let scratch = 2 * bound + 8 * roots.len() as u64;
    visit(0, scratch)?;
    let links = projected(g, w, &roots);
    visit(links.values().flatten().count() as u64, scratch)?;
    g.remember_checked(Verified, &links, &inputs, WATCH, current);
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
    single: &BTreeMap<NodeId, NodeId>,
    check: &mut Eligibility<'_>,
    visit: &mut Visit<'_>,
) -> Result<Option<BTreeSet<NodeId>>, EligibilityError> {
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
                    .is_ok_and(|i| w.nodes[i].0 == crate::state::NodeKind::Event) =>
            {
                visit(0, held + 2)?;
                held += 2 * u64::from(sources.insert(*dst));
            }
            Some(_) => return Ok(None),
            None => {}
        }
    }
    if uses != w.pins.iter().filter(|(n, _)| roots.contains(n)).count()
        || w.revisions
            .iter()
            .any(|(m, _)| roots.contains(m) || sources.contains(m))
    {
        return Ok(None);
    }
    let g = check.g;
    // A source allocated by this write cannot have an earlier successor.
    // An explicit successor must be in this receipt. Implicit version
    // links point only to revision nodes, which places cannot name.
    if w.edges
        .iter()
        .any(|(_, rel, dst, _)| rel == VERSION_OF && sources.contains(dst))
    {
        return Ok(None);
    }
    // Index the receipt once. Each assertion reserves owner, latest
    // revision, uniqueness, one possible new leaf, and its subscription.
    held += 5 * w.revisions.len() as u64;
    visit(0, held)?;
    let mut latest = BTreeMap::new();
    let mut leaves = BTreeSet::new();
    for (&(owner, pin), (_, choices)) in w.revisions.iter().zip(&w.identities) {
        latest
            .entry(owner)
            .and_modify(|entry| *entry = (pin, false))
            .or_insert((pin, true));
        if let [(target, _, _)] = choices.as_slice() {
            if w.nodes
                .binary_search_by_key(target, |&(_, id)| id)
                .is_ok_and(|i| w.nodes[i].0 == crate::state::NodeKind::Entity)
            {
                leaves.insert(*target);
            }
        }
    }
    for (src, rel, _, _) in &w.edges {
        if names::requires(rel).is_some() {
            leaves.remove(src);
        }
    }
    let fresh_leaf = |pin| {
        let i = w
            .revisions
            .binary_search_by_key(&pin, |&(_, rev)| rev)
            .ok()?;
        let (owner, choices) = &w.identities[i];
        let [(target, _, _)] = choices.as_slice() else {
            return None;
        };
        (latest.get(owner) == Some(&(pin, true))
            && !latest.contains_key(target)
            && leaves.contains(target))
        .then_some(*target)
    };
    let mut charge = |r, h| visit(r, h + held);
    // A fresh Event starts with no dependencies, rejection or retirement.
    // All writes to it are in this list, including retirement attributes.
    // A source with any such write takes the ordinary graph walk.
    let bare = !w
        .edges
        .iter()
        .any(|(n, rel, _, _)| sources.contains(n) && names::requires(rel).is_some())
        && !w.attrs.iter().any(|(n, key, _)| {
            sources.contains(n)
                && (key == crate::cycle::REJECTED || key == crate::slots::versions::names::RETIRED)
        });
    for n in sources.union(&pins).copied() {
        if let Some(target) = fresh_leaf(n).filter(|_| pins.contains(&n)) {
            inputs.insert(target);
            charge(1, check.held() + 1)?;
            // A new identity revision and its one new Entity are completely
            // described by the receipt. A previous revision still requires
            // full history validation and subscriptions.
            if let Some(t) = g
                .types
                .get(VERSION_OF)
                .filter(|_| g.outgoing(n).as_slice().len() != 2)
            {
                charge(1, check.held() + 1)?;
                if g.outgoing(n).of(t).len() != 0 {
                    return Ok(None);
                }
            }
            inputs.insert(n);
            continue;
        }
        if bare && sources.contains(&n) {
            inputs.insert(n);
            continue;
        }
        charge(1, check.held() + 1)?;
        // Preflight visited this protected revision, checked currency
        // and found exactly an owner and one candidate. No write can
        // change that pair. A new successor still disqualifies the pin
        // in the final reverse check. Only the endpoint needs visiting.
        if let Some(&target) = single.get(&n).filter(|_| pins.contains(&n)) {
            if ineligible(g, target, Some(Requires::Any), check, &mut charge)?.is_some() {
                return Ok(None);
            }
            inputs.insert(n);
            continue;
        }
        if crate::cycle::is_rejected(g, n) || crate::slots::versions::is_retired(g, n) {
            return Ok(None);
        }
        if pins.contains(&n) {
            // A longer history also needs subscriptions to predecessors.
            // Leave that case to the complete membership walk.
            if let Some(t) = g
                .types
                .get(VERSION_OF)
                .filter(|_| g.outgoing(n).as_slice().len() != 2)
            {
                charge(1, check.held() + 1)?;
                if g.outgoing(n).of(t).len() != 0 {
                    return Ok(None);
                }
            }
        }
        // As with check_use, the writer validated the owner of each pin.
        // Execute ordinary eligibility on every distinct endpoint.
        if ineligible(g, n, Some(Requires::Every), check, &mut charge)?.is_some() {
            return Ok(None);
        }
        inputs.insert(n);
    }
    // Every source is new. Only pins that predate this list can have
    // unobserved incoming links. Never drop the invalidation subscription.
    for &(last, _) in latest.values() {
        pins.remove(&last);
    }
    Ok(Some(pins))
}

// A fresh root has no earlier edges. Only an explicit Edge can
// supply its owner. Request the graph's real value edge only where
// ownership is unambiguous. A miss takes ordinary validation.
fn projected(
    g: &Graph,
    w: &crate::cycle::AppliedWrites,
    roots: &BTreeSet<NodeId>,
) -> BTreeMap<NodeId, Option<crate::state::TypeId>> {
    let mut owners: BTreeMap<_, _> = roots.iter().map(|&n| (n, 0usize)).collect();
    for (src, name, _, _) in &w.edges {
        if name == STATE_OF {
            if let Some(count) = owners.get_mut(src) {
                *count += 1;
            }
        }
    }
    let rel = g.types.get(VALUE_OF);
    owners
        .into_iter()
        .map(|(n, count)| (n, rel.filter(|_| count == 1)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cycle::{
        apply_writes, identity::IDENTITY_USE, AppliedWrites, GraphWrite, IdentityReason, Place,
    };
    use crate::state::{Mode, NodeKind, Provenance, StateBudgets};
    use qlm_alu::Value;

    // Ask the receipt verifier directly. Full eligibility can mask a
    // fallback, and a normal writer won't emit an unpaired identity use.
    fn accepts(g: &Graph, receipt: &AppliedWrites) -> bool {
        let root = receipt.nodes[0].1;
        from_receipt(
            receipt,
            &BTreeSet::from([root]),
            &mut BTreeSet::new(),
            &BTreeMap::new(),
            &mut Eligibility::new(g),
            &mut |_, _| Ok(()),
        )
        .unwrap()
        .is_some()
    }

    fn receipt(status: Option<&str>) -> (Graph, AppliedWrites) {
        let mut g = Graph::new();
        g.set_state_budgets(StateBudgets {
            max_nodes: 12,
            max_edges: 8,
            max_dense_values: 0,
        });
        g.add(1);
        let owner = g.token_nodes()[0];
        let node = |kind| GraphWrite::Node {
            kind,
            provenance: Provenance {
                mode: Mode::Observed,
                by: None,
                op: "receipt".into(),
            },
        };
        apply_writes(
            &mut g,
            None,
            &[
                node(NodeKind::Entity),
                GraphWrite::Identity {
                    mention: Place::Node(owner),
                    candidates: vec![(Place::New(0), 1., IdentityReason::Said)],
                },
            ],
        )
        .unwrap();
        let edge = |rel: &str, to| GraphWrite::Edge {
            from: Place::New(0),
            relation: rel.into(),
            to,
            weight: 1.,
        };
        let mut writes = vec![
            node(NodeKind::Event),
            node(NodeKind::Event),
            edge(IDENTITY_USE, Place::Node(owner)),
            edge(names::DERIVED_FROM, Place::New(1)),
        ];
        if let Some(name) = status {
            writes.push(GraphWrite::Attr {
                at: Place::New(1),
                name: name.into(),
                value: Value::Bool(true),
            });
        }
        let applied = apply_writes(&mut g, None, &writes).unwrap();
        assert_eq!(applied.pins.len(), 1);
        (g, applied)
    }

    #[test]
    fn receipt_requires_a_pin_for_every_identity_use() {
        let (g, mut w) = receipt(None);
        assert!(accepts(&g, &w));
        // Keep one pin so the outer verifier would also process this root.
        let usage = w
            .edges
            .iter()
            .find(|e| e.1 == IDENTITY_USE)
            .unwrap()
            .clone();
        w.edges.push(usage);
        assert!(!accepts(&g, &w));
        w.edges.pop();
        w.pins.clear();
        assert!(!accepts(&g, &w));
    }

    #[test]
    fn receipt_refuses_rejected_or_retired_source_events() {
        let (g, good) = receipt(None);
        assert!(accepts(&g, &good));
        for status in [
            crate::cycle::REJECTED,
            crate::slots::versions::names::RETIRED,
        ] {
            let (g, dirty) = receipt(Some(status));
            assert!(!accepts(&g, &dirty), "{status}");
        }
    }

    /// A checked consumer of `source`, which stood in the graph before.
    fn consumer_of(source: NodeKind, prepare: impl FnOnce(&mut Graph, NodeId)) -> (Graph, NodeId) {
        let mut g = receipt(None).0;
        let provenance = || Provenance {
            mode: Mode::Observed,
            by: None,
            op: "receipt".into(),
        };
        let source = g.add_node(source, provenance()).unwrap();
        prepare(&mut g, source);
        let list = [
            GraphWrite::Node {
                kind: NodeKind::Event,
                provenance: provenance(),
            },
            GraphWrite::Edge {
                from: Place::New(0),
                relation: names::DERIVED_FROM.into(),
                to: Place::Node(source),
                weight: 1.,
            },
            GraphWrite::Edge {
                from: Place::New(0),
                relation: IDENTITY_USE.into(),
                to: Place::Node(g.token_nodes()[0]),
                weight: 1.,
            },
        ];
        let token = g.token_nodes()[0];
        let w = apply_verified(&mut g, token, &list, &mut |_, _| Ok(())).unwrap();
        (g, w.nodes[0].1)
    }

    /// Wherever a proof still stands after a write, a check made afresh on the same graph agrees with it. The names are
    /// those the engine gives to attributes and one it does not know, never the list that a proof watches: a name
    /// missing there is found here.
    #[test]
    fn a_standing_proof_agrees_with_a_fresh_check_after_any_attribute_is_written() {
        use crate::slots::versions::names as versions;
        let (mut said, w) = receipt(None);
        verify_writes(&mut said, &w, &BTreeMap::new(), &mut |_, _| Ok(())).unwrap();
        let superseded_elsewhere = |g: &mut Graph, n: NodeId| {
            let relation = g.types.id(versions::RELATION);
            g.set_attr(n, relation, Value::int(1)).unwrap();
            let other = g.add_node(NodeKind::Event, g.provenance(n).unwrap().clone());
            let version = g.types.id(VERSION_OF);
            g.add_edge(other.unwrap(), version, n, 1.).unwrap();
        };
        let shapes = [
            ("said", (said, w.nodes[0].1), true),
            ("result", consumer_of(NodeKind::Result, |_, _| {}), true),
            ("event", consumer_of(NodeKind::Event, |_, _| {}), true),
            // a source that another relation's version points at is checked at every read: it takes no proof
            (
                "beside",
                consumer_of(NodeKind::Event, superseded_elsewhere),
                false,
            ),
        ];
        let mark = crate::compose::graph_edit::NODE_MARK;
        let engine = [
            names::COMMITTED,
            names::EXPIRED,
            crate::cycle::REJECTED,
            versions::RETIRED,
            versions::RETIRED_AT,
            versions::RELATION,
            crate::cycle::ENTITY_WORD,
            crate::slots::versions::names::UNKNOWN,
            crate::quantity::graph::names::VALUE,
            crate::compose::SAID_AUTHOR,
            crate::compose::WORD_AUTHOR,
            mark,
            "a name that no rule knows",
        ];
        let (mut kept, mut ended) = (0, 0);
        for (shape, (g, root), proved) in shapes {
            assert_eq!(checked(&g, root), proved, "{shape}");
            let interned = (0..g.types.len()).map(|t| g.types.name(t as _).to_string());
            let all: BTreeSet<_> = interned.chain(engine.map(String::from)).collect();
            for name in &all {
                for value in [Value::Bool(true), Value::Bool(false), Value::int(1)] {
                    for n in 0..g.len() {
                        let mut g = g.clone();
                        let t = g.types.id(name);
                        g.set_attr(n, t, value.clone()).unwrap();
                        if !checked(&g, root) {
                            ended += usize::from(proved);
                            continue;
                        }
                        kept += 1;
                        let fresh = Eligibility::new(&g).inspect(root, &mut |_, _| Ok(()));
                        assert_eq!(fresh, Ok(None), "{shape}: {name} = {value:?} on {n}");
                    }
                }
            }
            let mut marked = g;
            let t = marked.types.id(mark);
            for n in 0..marked.len() {
                marked.set_attr(n, t, Value::int(0)).unwrap();
            }
            assert_eq!(
                checked(&marked, root),
                proved,
                "{shape}: the mark of an edit"
            );
        }
        assert!(kept > 100 && ended > 20, "{kept} kept, {ended} ended");
    }
}
