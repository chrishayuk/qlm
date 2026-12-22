#[test]
fn maths_late_resolution() {
    use qlm_block::{
        compose::edit_request::GraphEditRequest as R,
        cycle::identity::{history, pending, revision, PendingRole},
        slots,
    };
    use sha2::{Digest, Sha256};
    let m = model();
    let c = composition(&m, BESIDE);
    let mut early = std::collections::BTreeMap::new();
    for arm in ["early", "late", "repeat", "unrelated"] {
        for mask in 0usize..8 {
            if (arm == "repeat" && mask != 7) || (arm == "unrelated" && mask != 0) {
                continue;
            }
            for choice in 0..=usize::from(mask != 0) {
                let mut s = pushed(&c, &m, &span(&m));
                let mut words = span(&m);
                let end = words.pop().unwrap();
                for w in words {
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
                            Some((t, cs[0].node, cs[1].node))
                        })
                        .collect::<Vec<_>>()
                };
                assert_eq!(refs.len(), 3);
                let trace = |s: &Session| {
                    let g = s.document().graph();
                    let mut wait = vec![];
                    let mut unresolved = vec![];
                    let mut revisions = vec![];
                    for (i, &(t, _, _)) in refs.iter().enumerate() {
                        let h = history(&g, t).unwrap();
                        revisions.push(h.len());
                        if candidates(&g, t).unwrap().len() > 1 {
                            unresolved.push(i);
                        }
                        for (role, scope) in pending(&g, t).unwrap() {
                            assert_eq!(role, PendingRole::Binding);
                            assert_eq!(g.kind(scope), Some(NodeKind::Sentence));
                            wait.push((i, scope));
                        }
                    }
                    let entity = |node| {
                        for (i, &(_, a, b)) in refs.iter().enumerate() {
                            if a == node {
                                return format!("{i}L");
                            }
                            if b == node {
                                return format!("{i}I");
                            }
                        }
                        format!("other-{:?}", label(&g, node))
                    };
                    let mut effects = vec![];
                    for n in 0..g.len() {
                        if !slots::is_version(&g, n) {
                            continue;
                        }
                        let holder = g.edges(n, g.types.get("state_of").unwrap())[0].dst;
                        let target = g
                            .edges(n, g.types.get("value_of").unwrap())
                            .first()
                            .map(|edge| entity(edge.dst))
                            .unwrap_or_else(|| "withdrawn".into());
                        let rel = g.types.name(slots::version_relation(&g, n).unwrap().0);
                        let tick = g.attr(n, g.types.get("revision").unwrap()).unwrap();
                        effects.push(format!(
                            "{} {rel} {} {tick:?} current={}",
                            entity(holder),
                            target,
                            slots::is_current(&g, n)
                        ));
                    }
                    effects.sort();
                    (wait, unresolved, revisions, effects)
                };
                if arm != "early" {
                    s.push(end).unwrap();
                }

                for _ in 0..=usize::from(arm == "repeat") {
                    for (i, &(mention, left, right)) in refs.iter().enumerate() {
                        if mask & (1 << i) == 0 {
                            continue;
                        }
                        let old = revision(&s.document().graph(), mention).unwrap().unwrap();
                        let to = if choice == 0 { left } else { right };
                        s.apply_graph_edit(R::MentionRepoint { mention, to })
                            .unwrap();
                        let g = s.document().graph();
                        let cs = candidates(&g, mention).unwrap();
                        assert_eq!(cs.len(), 1);
                        assert_eq!(cs[0].node, to);
                        assert_ne!(old, revision(&g, mention).unwrap().unwrap());
                    }
                }
                if arm == "early" {
                    s.push(end).unwrap();
                }
                if arm == "unrelated" {
                    s.apply_graph_edit(R::SlotSet {
                        key: 12,
                        class: 1,
                        value: 13,
                    })
                    .unwrap();
                }

                let a = s.next_log_probs().unwrap();
                let b = s.next_log_probs().unwrap();
                assert_eq!(a.len(), b.len());
                assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()));
                let after = trace(&s);
                assert!(s.replay_difference().unwrap().is_none());
                let mut h = Sha256::new();
                for p in a {
                    h.update(p.to_le_bytes())
                }
                let digest = format!("{:x}", h.finalize());
                let (wait, unresolved, _, effects) = &after;
                let expected: Vec<_> = (0..3).filter(|i| mask & (1 << i) == 0).collect();
                assert_eq!(unresolved, &expected);
                assert_eq!(wait.iter().map(|p| p.0).collect::<Vec<_>>(), expected);
                let key = (mask, choice);
                match arm {
                    "early" => {
                        let tag = ["L", "I"][choice];
                        let mut ready = 0;
                        for i in [0, 2] {
                            if mask & 2 != 0 && mask & (1 << i) != 0 {
                                ready += 1;
                                assert!(effects.contains(&format!(
                                    "1{tag} slot/{} {i}{tag} Int(2) current=true",
                                    2 - i
                                )));
                            }
                        }
                        assert_eq!(effects.len(), 2 + ready);
                        early.insert(key, (after.clone(), digest.clone()));
                    }
                    "late" => assert_eq!(early[&key], (after.clone(), digest.clone())),
                    "repeat" => {
                        // Repointing creates fresh revisions. Compare current heads, not history length.
                        let heads = |v: &[String]| {
                            v.iter()
                                .filter(|e| e.ends_with("current=true"))
                                .cloned()
                                .collect::<Vec<_>>()
                        };
                        let (baseline, _) = &early[&key];
                        assert_eq!(heads(effects), heads(&baseline.3));
                    }
                    "unrelated" => {
                        let (baseline, _) = &early[&key];
                        assert_eq!(effects.len(), baseline.3.len() + 1);
                        assert_eq!(
                            effects
                                .iter()
                                .filter(|e| !e.starts_with("other-"))
                                .cloned()
                                .collect::<Vec<_>>(),
                            baseline.3
                        );
                    }
                    _ => unreachable!(),
                }
                println!("CASE {arm} {mask} {choice} {after:?} {digest}");
            }
        }
    }
    assert_eq!(early.len(), 15);
}
