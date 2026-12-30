//! Exercise the same graph before and after single-candidate settlement,
//! then edit dependencies, consumers and revision currency independently.
use super::*;

#[test]
fn preflight_candidate_and_full_walk_agree_before_and_after_edits() {
    use crate::cycle::selection::{apply_verified, ineligibility, Eligibility};
    use crate::slots::versions::names::RETIRED;
    use crate::slots::versions::names::{STATE_OF, VERSION_OF};
    use qlm_alu::Value;
    let mut cases = 0;
    let mut hits = 0;
    let mut checked = 0;
    for target_kind in [NodeKind::Result, NodeKind::Entity] {
        let (mut base, [m, r, b, e, _]) = graph(88);
        base.set_state_budgets(StateBudgets {
            max_nodes: 56,
            max_edges: 88,
            max_dense_values: 0,
        });
        let tok = base.token_nodes()[0];
        let t = if target_kind == NodeKind::Result {
            r
        } else {
            e
        };
        let react = |dst| set(m, &[(Place::Node(dst), 1., IdentityReason::Said)]);
        let attr = |n, name: &str| GraphWrite::Attr {
            at: Place::Node(n),
            name: name.into(),
            value: Value::Bool(true),
        };
        let link = |a, rel: &str, b| GraphWrite::Edge {
            from: a,
            to: b,
            relation: rel.into(),
            weight: 1.,
        };
        let pin = apply_writes(&mut base, None, &[react(t)])
            .unwrap()
            .revisions[0]
            .1;
        let dep = link(Place::Node(t), DERIVED_FROM, Place::Node(b));
        let own = link(Place::New(0), IDENTITY_USE, Place::Node(m));
        let claim = || GraphWrite::Node {
            kind: NodeKind::Event,
            provenance: prov(),
        };
        let use_t = link(Place::New(0), DERIVED_FROM, Place::Node(t));
        let reject = crate::cycle::REJECTED;
        let version = base.types.id(VERSION_OF);
        let owner = base.types.id(STATE_OF);
        let rejected = base.types.id(reject);
        let retired = base.types.id(RETIRED);
        let id = base.types.id(IDENTITY);
        let derived = base.types.id(DERIVED_FROM);
        let irrelevant = base.types.id("unrelated");
        for index in 0..16 {
            let mut list = vec![claim(), own.clone()];
            match index {
                0 => {}
                1 => list.push(own.clone()),
                2 => list.push(react(b)),
                3 => list.extend([react(b), own.clone()]),
                4 => list.extend([attr(t, reject)]),
                5 => list.extend([attr(t, RETIRED)]),
                6 => list.extend([dep.clone(), attr(b, reject)]),
                7 => list.extend([dep.clone()]),
                8 => list.extend([set(t, &[(Place::Node(b), 1., IdentityReason::Said)])]),
                9 => list.extend([
                    set(t, &[(Place::Node(b), 1., IdentityReason::Said)]),
                    attr(b, reject),
                ]),
                10 => list.extend([link(Place::Node(b), VERSION_OF, Place::Node(t))]),
                11 => list.extend([
                    link(Place::Node(b), VERSION_OF, Place::Node(t)),
                    use_t.clone(),
                ]),
                12 => list.extend([claim(), link(Place::New(1), IDENTITY_USE, Place::Node(m))]),
                13 => list.extend([
                    claim(),
                    link(Place::New(1), IDENTITY_USE, Place::Node(m)),
                    react(b),
                ]),
                14 => list.extend([
                    react(b),
                    claim(),
                    link(Place::New(1), IDENTITY_USE, Place::Node(m)),
                ]),
                _ => list.extend([
                    attr(b, reject),
                    attr(t, reject),
                    attr(t, crate::cycle::selection::names::COMMITTED),
                ]),
            }
            let mut ordinary = base.clone();
            let mut g = base.clone();
            let before = apply_writes(&mut ordinary, Some(tok), &list).unwrap();
            let mut paid = 0;
            let applied = apply_verified(&mut g, tok, &list, &mut |r, _| {
                paid += r;
                Ok(())
            })
            .unwrap();
            assert_eq!(before, applied);
            assert_eq!(ordinary.first_difference(&g, &|_| false), None);
            let got = applied.nodes[0].1;
            for edit in 0..20 {
                let mut g = g.clone();
                match edit {
                    0 => {}
                    1 => g.set_attr(pin, rejected, Value::Bool(true)).unwrap(),
                    2 => g.set_attr(t, rejected, Value::Bool(true)).unwrap(),
                    3 => g.set_attr(b, rejected, Value::Bool(true)).unwrap(),
                    4 => g.set_attr(pin, retired, Value::Bool(true)).unwrap(),
                    5 => g.add_edge(pin, owner, b, 1.).unwrap(),
                    6 => g.add_edge(pin, version, b, 1.).unwrap(),
                    7 => g.add_edge(b, version, pin, 1.).unwrap(),
                    8 => g.add_edge(pin, id, b, 1.).unwrap(),
                    9 => {
                        g.remove_edges(pin, id).unwrap();
                    }
                    10 => {
                        g.remove_edges(m, id).unwrap();
                    }
                    11 => g.add_edge(m, id, b, 1.).unwrap(),
                    12 => g.add_edge(got, irrelevant, b, 1.).unwrap(),
                    13 => g.add_edge(t, derived, b, 1.).unwrap(),
                    14 => g.add_edge(t, derived, t, 1.).unwrap(),
                    15 => g.add_edge(t, id, b, 1.).unwrap(),
                    16 => g.add_edge(got, derived, b, 1.).unwrap(),
                    17 => {
                        apply_writes(&mut g, None, &[react(b)]).unwrap();
                    }
                    18 => g.set_attr(got, rejected, Value::Bool(true)).unwrap(),
                    _ => g.add_edge(pin, irrelevant, t, 1.).unwrap(),
                }
                for &(_, root) in &applied.nodes {
                    let mut reads = 0;
                    let cached = Eligibility::new(&g).checked(root, &mut |n, _| {
                        reads += n;
                        Ok(())
                    });
                    let cold = ineligibility(&g, root);
                    if reads == 1 {
                        hits += 1;
                    }
                    if edit == 0 && index == 0 {
                        assert_eq!(reads, 1);
                    }
                    assert_eq!(
                        cached, cold,
                        "kind={target_kind:?} index={index} edit={edit} root={root} reads={reads}"
                    );
                    checked += 1;
                }
                cases += 1;
            }
            assert!(paid > 0);
        }
    }
    assert_eq!(cases, 640);
    assert_eq!(checked, 760);
    assert!(hits > 0);
}
