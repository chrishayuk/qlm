#[test]
fn late_resolution_probe() {
    use qlm_block::{
        compose::edit_request::GraphEditRequest as R,
        cycle::{
            identity::{history, pending, revision},
            selection::{is_eligible, names::DERIVED_FROM},
        },
        slots::deferred::binding,
    };
    use sha2::{Digest, Sha256};
    let m = model();
    let c = composition(&m, BESIDE);
    for (arm, edits) in [
        ("holder_changes", vec![(1, 0), (1, 1), (0, 0), (2, 0)]),
        (
            "both_targets_change",
            vec![(0, 0), (2, 0), (0, 1), (2, 1), (1, 0)],
        ),
        ("split", vec![(1, 0), (0, 0), (1, 1), (2, 0)]),
        ("same_before", vec![(1, 0), (1, 0), (2, 0), (0, 0)]),
        ("same_after", vec![(0, 0), (1, 0), (2, 0), (1, 0)]),
        ("changed_after", vec![(0, 0), (1, 0), (2, 0), (1, 1)]),
        (
            "return_holder",
            vec![(0, 0), (1, 0), (2, 0), (1, 1), (1, 0)],
        ),
        ("unchanged", vec![(0, 0), (1, 0), (2, 0)]),
        ("single_same", vec![(0, 0), (1, 0), (2, 0), (0, 0)]),
        ("single_changed", vec![(0, 0), (1, 0), (2, 0), (0, 1)]),
        ("reverse_order", vec![(2, 0), (1, 0), (0, 0)]),
        ("partial", vec![(0, 0), (2, 0)]),
        ("unrelated", vec![]),
    ] {
        let mut s = pushed(&c, &m, &span(&m));
        // Both spans now write requests. Validate the immediate ones before
        // measuring replacement and wake-up in the second span.
        let early = {
            let g = s.document().graph();
            let mut early = Vec::new();
            for n in g.nodes_of(NodeKind::Event) {
                let Some(b) = binding(&g, n).unwrap() else {
                    continue;
                };
                let effect = b.effect.expect("immediate binding");
                assert_eq!(b.effects, [effect]);
                assert!(is_eligible(&g, effect).unwrap());
                let deps = g.edges(effect, g.types.get(DERIVED_FROM).unwrap());
                for role in [b.holder, b.target] {
                    let pin = revision(&g, role).unwrap().unwrap();
                    assert!(deps.iter().any(|e| e.dst == pin));
                }
                assert!(deps.iter().any(|e| e.dst == n));
                early.push((n, b.holder, b.target, b.end, b.class, effect));
            }
            assert_eq!(early.len(), 2);
            early
        };
        let mut ws = span(&m);
        let end = ws.pop().unwrap();
        for w in ws {
            s.push(w).unwrap();
        }
        let refs = {
            let g = s.document().graph();
            g.token_sequence()
                .unwrap()
                .into_iter()
                .skip(span(&m).len())
                .filter_map(|t| {
                    let cs = candidates(&g, t).unwrap();
                    if cs.len() != 2 {
                        return None;
                    }
                    assert_eq!(cs[0].reason, IdentityReason::Lexical);
                    assert_eq!(cs[1].reason, IdentityReason::Introduced);
                    Some((t, [cs[0].node, cs[1].node]))
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(refs.len(), 3);
        s.push(end).unwrap();
        let trace = |s: &Session| {
            let g = s.document().graph();
            let mut req = vec![];
            let pos = |n| refs.iter().position(|x| x.0 == n).unwrap();
            let revisions = refs
                .iter()
                .map(|&(n, _)| revision(&g, n).unwrap().unwrap())
                .collect::<Vec<_>>();
            for n in g.nodes_of(NodeKind::Event) {
                let Some(b) = binding(&g, n).unwrap() else {
                    continue;
                };
                if let Some(old) = early.iter().find(|x| x.0 == n) {
                    assert_eq!(
                        (n, b.holder, b.target, b.end, b.class, b.effect.unwrap()),
                        *old
                    );
                    assert_eq!(b.effects, [old.5]);
                    continue;
                }
                assert_eq!(pos(b.holder), 1);
                assert_eq!(pos(b.target), 2 - b.class as usize);
                assert_eq!(g.token(b.end), Some(end as i64));
                let mut effect = serde_json::Value::Null;
                if let Some(v) = b.effect {
                    let links = |r: &str| {
                        g.edges(v, g.types.get(r).unwrap())
                            .iter()
                            .map(|e| e.dst)
                            .collect::<Vec<_>>()
                    };
                    let from = links("state_of")[0];
                    let to = links("value_of")[0];
                    let deps = links(DERIVED_FROM);
                    let mut endpoints = vec![];
                    for (t, value) in [(b.holder, from), (b.target, to)] {
                        let i = pos(t);
                        let side = refs[i].1.iter().position(|&e| e == value).unwrap();
                        let pin = history(&g, t)
                            .unwrap()
                            .into_iter()
                            .find(|r| deps.contains(r))
                            .unwrap();
                        endpoints.push((i, side, pin, revisions[i] == pin));
                    }
                    assert!(deps.contains(&n));
                    effect = json!({"version":v,"endpoints":endpoints,"eligible":is_eligible(&g,v).unwrap(),"deps":deps,"reason":format!("{:?}",qlm_block::cycle::selection::ineligibility(&g,v).unwrap()),"current":qlm_block::slots::is_current(&g,v)});
                    let inspect = |x| {
                        json!([
                            x,
                            format!("{:?}", g.kind(x)),
                            format!("{:?}", qlm_block::cycle::selection::ineligibility(&g, x))
                        ])
                    };
                    effect["direct"] = json!(deps
                        .iter()
                        .map(|&d| {
                            let children = g
                                .edges(d, g.types.get(DERIVED_FROM).unwrap())
                                .iter()
                                .map(|e| inspect(e.dst))
                                .collect::<Vec<_>>();
                            json!([inspect(d), children])
                        })
                        .collect::<Vec<_>>());
                }
                let archive = b
                    .effects
                    .iter()
                    .map(|&v| {
                        json!([
                            v,
                            qlm_block::slots::is_current(&g, v),
                            is_eligible(&g, v).unwrap()
                        ])
                    })
                    .collect::<Vec<_>>();
                req.push(json!({"node":n,"holder":pos(b.holder),"target":pos(b.target),"class":b.class,"tick":b.tick,"end":b.end,"checks":b.checks,"effect":effect,"archive":archive}));
            }
            for &(n, ..) in &early {
                assert!(binding(&g, n).unwrap().is_some());
            }
            assert_eq!(req.len(), 2);
            let current = (0..g.len())
                .filter(|&v| {
                    qlm_block::slots::is_version(&g, v) && qlm_block::slots::is_current(&g, v)
                })
                .map(|v| {
                    let links = |r: &str| {
                        g.edges(v, g.types.get(r).unwrap())
                            .into_iter()
                            .map(|x| x.dst)
                            .collect::<Vec<_>>()
                    };
                    json!([v, links("state_of"), links("value_of")])
                })
                .collect::<Vec<_>>();
            json!({"requests":req,"revisions":revisions,"waiting":refs.iter().enumerate().filter_map(|(i,x)|(!pending(&g,x.0).unwrap().is_empty()).then_some(i)).collect::<Vec<_>>(),"versions":versions(&g),"current":current})
        };
        let mut states = vec![trace(&s)];
        let mut refused = None;
        let mut costs = vec![];
        for &(j, side) in &edits {
            let (mention, targets) = refs[j];
            let before = s.step_costs();
            if let Err(err) = s.apply_graph_edit(R::MentionRepoint {
                mention,
                to: targets[side],
            }) {
                assert_eq!(arm, "return_holder");
                assert_eq!(states.len(), 5);
                assert_eq!(&trace(&s), states.last().unwrap());
                assert_eq!(s.step_costs(), before);
                refused = Some(format!("{err:?}"));
                break;
            }
            costs.push((
                s.step_costs().work - before.work,
                s.step_costs().applications - before.applications,
            ));
            states.push(trace(&s));
        }
        if arm == "unrelated" {
            s.apply_graph_edit(R::SlotSet {
                key: 12,
                class: 1,
                value: 13,
            })
            .unwrap();
            states.push(trace(&s));
        }
        let mut digests = vec![];
        for _ in 0..2 {
            let before = s.step_costs();
            let mut h = Sha256::new();
            for p in s.next_log_probs().unwrap() {
                h.update(p.to_le_bytes());
            }
            digests.push(format!("{:x}", h.finalize()));
            costs.push((
                s.step_costs().work - before.work,
                s.step_costs().applications - before.applications,
            ));
            states.push(trace(&s));
        }
        assert_eq!(digests[0], digests[1]);
        assert!(s.replay_difference().unwrap().is_none());
        println!(
            "CASE {}",
            json!({"arm":arm,"edits":edits,"states":states,"row":digests[0],"costs":costs,"refused":refused})
        );
    }
}

// Matched endpoint control from Maths Acquisition. Both arms receive two
// legal edits. Change only the endpoint supplied to the same target role.
#[test]
fn delivery_binding_direction() {
    use qlm_block::compose::edit_request::GraphEditRequest::MentionRepoint;
    use qlm_block::cycle::{identity::reference, selection::is_eligible};
    let compare = |order: [usize; 2]| {
        let [(a, left), (b, right)] = [0, 2].map(|source| {
            let (mut s, roles) = pending_pair();
            let before = s.transitions().count();
            let holder = candidates(&s.document().graph(), roles[1].0).unwrap()[1].node;
            let endpoint = roles[source].1;
            let targets = [endpoint, holder];
            for i in order {
                s.apply_graph_edit(MentionRepoint {
                    mention: roles[i].0,
                    to: targets[i],
                })
                .unwrap();
            }
            assert_eq!(s.transitions().count(), before + 2);
            let effects: Vec<_> = requests(&s).iter().filter_map(|r| r.effect).collect();
            assert_eq!(effects.len(), 1);
            {
                let g = s.document().graph();
                assert!(is_eligible(&g, effects[0]).unwrap());
                let pins = reference::uses(&g, effects[0]).unwrap();
                assert_eq!(pins.len(), 2);
                for (pin, i) in pins.iter().zip([1, 0]) {
                    assert_eq!(pin.owner, roles[i].0);
                    assert_eq!(reference::target(&g, pin.revision), Ok(targets[i]));
                }
            }
            let row = s.next_log_probs().unwrap();
            assert_eq!(s.replay_difference().unwrap(), None);
            let word = label(&s.document().graph(), endpoint).unwrap();
            (usize::try_from(word).unwrap(), row)
        });
        assert!(left[a] > left[b] && right[b] > right[a]);
        assert!(left[a] > right[a] && right[b] > left[b]);
        [left, right].map(|r| r.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
    };
    assert_eq!(compare([0, 1]), compare([1, 0]));
}
