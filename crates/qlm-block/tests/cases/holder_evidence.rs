use super::*;
#[test]
fn logged_joint_holders_preserve_namesakes_and_reject_retargeting() {
    use qlm_block::compose::{
        edit_request::GraphEditError as E,
        holder_edit::{
            HolderError,
            HolderRef::{Existing, Fresh},
        },
    };
    use qlm_block::quantity::holders::holders;
    let mut s = bound_session(false).0;
    let end = model().end() as u32;
    for w in [TOM, TOM, LILY, SAM, end] {
        s.push_unscored_from(w, Mode::Observed).unwrap();
    }
    push(&mut s, &["question", ":", "3", "and", "4", "?", "END"], &[]);
    let q = mentions_of(&s, 3)[0];
    let tokens = s.document().graph().token_nodes().to_vec();
    let (a, b, c, d) = (tokens[0], tokens[1], tokens[2], tokens[3]);
    let request = |holders| R::Holders {
        mention: q,
        holders,
    };
    let first = Fresh {
        token: a,
        word: TOM,
    };
    let other = Fresh {
        token: b,
        word: TOM,
    };
    let snapshot = |s: &Session| {
        (
            s.document().graph().len(),
            s.graph_edits().to_vec(),
            s.step_costs(),
        )
    };
    let before = snapshot(&s);
    assert_eq!(
        s.apply_graph_edit(request(vec![first.clone(), first.clone()])),
        Err(E::Holder(HolderError::Duplicate(a)))
    );
    assert_eq!(
        s.apply_graph_edit(request(vec![Existing(a)])),
        Err(E::Holder(HolderError::NoEntity(a)))
    );
    assert_eq!(
        s.apply_graph_edit(request(vec![Fresh {
            token: c,
            word: TOM
        }])),
        Err(E::Holder(HolderError::NotFresh(c)))
    );
    assert_eq!(
        s.apply_graph_edit(request(vec![Fresh {
            token: tokens[4],
            word: end
        }])),
        Err(E::Holder(HolderError::InvalidToken(tokens[4])))
    );
    assert_eq!(
        s.apply_graph_edit(request(vec![Existing(usize::MAX)])),
        Err(E::Holder(HolderError::InvalidToken(usize::MAX)))
    );
    let edit = request(vec![
        first.clone(),
        other,
        Fresh {
            token: c,
            word: LILY,
        },
    ]);
    let original = s.allowance();
    let mut limited = original;
    limited.nodes_per_token = 0;
    s = s.with_allowance(limited);
    assert_eq!(
        s.apply_graph_edit(edit.clone()),
        Err(E::Mention(
            qlm_block::compose::graph_edit::MentionEditError::Budget
        ))
    );
    assert_eq!(snapshot(&s), before);
    s = s.with_allowance(original);
    for stop in 1..=6 {
        let polls = std::cell::Cell::new(0);
        assert_eq!(
            s.apply_graph_edit_cancellable(edit.clone(), &|| {
                polls.set(polls.get() + 1);
                polls.get() == stop
            }),
            Err(E::Cancelled)
        );
        assert_eq!(snapshot(&s), before);
        assert_eq!(s.replay_difference(), Ok(None));
    }
    s.apply_graph_edit(edit).unwrap();
    assert_eq!(s.replay_difference(), Ok(None));
    let joint = holders(&s.document().graph(), q).unwrap();
    assert_eq!(
        joint.iter().map(|h| h.token).collect::<Vec<_>>(),
        vec![a, b, c]
    );
    assert_ne!(joint[0].referents, joint[1].referents);
    let before = snapshot(&s);
    assert_eq!(
        s.apply_graph_edit(request(vec![first])),
        Err(E::Holder(HolderError::NotFresh(a)))
    );
    assert!(s
        .apply_graph_edit(R::TokenSet {
            node: b,
            token: LILY
        })
        .is_err());
    assert_eq!(snapshot(&s), before);
    s.apply_graph_edit(request(vec![Existing(b), Existing(a)]))
        .unwrap();
    assert_eq!(
        holders(&s.document().graph(), q).unwrap(),
        vec![joint[1].clone(), joint[0].clone()]
    );
    assert_eq!(s.replay_difference(), Ok(None));
    // A word substitution can shift later node numbers. Token index
    // and (word, namesake rank) name the occurrences across epochs.
    let roles = |s: &Session, mention| {
        use qlm_block::compose::reconstruct::{KeyMap, LogicalKey};
        let g = s.document().graph();
        let keys = KeyMap::of(&g, &[]);
        holders(&g, mention)
            .unwrap()
            .into_iter()
            .map(|h| {
                assert_eq!(h.referents.len(), 1);
                let (entity, weight) = h.referents[0];
                assert!(matches!(keys.key(entity), Some(LogicalKey::Entity { .. })));
                (
                    keys.key(h.token).unwrap().clone(),
                    keys.key(entity).unwrap().clone(),
                    weight.to_bits(),
                )
            })
            .collect::<Vec<_>>()
    };
    let prior = roles(&s, q);
    assert_ne!(prior[0].1, prior[1].1);
    s.apply_graph_edit(R::TokenSet {
        node: d,
        token: LILY,
    })
    .unwrap();
    assert_eq!(s.replay_difference(), Ok(None));
    let q = mentions_of(&s, 3)[0];
    assert_eq!(roles(&s, q), prior);
    assert!(matches!(
        s.apply_graph_edit(R::Holders {
            mention: q,
            holders: vec![]
        }),
        Err(E::UnstampedId { .. })
    ));
}

#[test]
fn clearing_three_holders_cannot_scan_sixteen_tokens_for_two_reads() {
    use qlm_block::compose::{
        edit_request::GraphEditError as E, graph_edit::MentionEditError,
        holder_edit::HolderRef::Fresh,
    };
    use qlm_block::quantity::holders::holders;
    let (mut s, m) = bound_session(false);
    for w in [TOM, TOM, LILY, SAM, m.end() as u32] {
        s.push_unscored_from(w, Mode::Observed).unwrap();
    }
    push(&mut s, &["question", ":", "3", "and", "4", "?", "END"], &[]);
    push(&mut s, &["answer", ":", "7", "END"], &[2]);
    let q = mentions_of(&s, 3)[0];
    let tokens = s.document().graph().token_nodes().to_vec();
    let edit = |holders| R::Holders {
        mention: q,
        holders,
    };
    s.apply_graph_edit(edit(
        [TOM, TOM, LILY]
            .into_iter()
            .enumerate()
            .map(|(i, word)| Fresh {
                token: tokens[i],
                word,
            })
            .collect(),
    ))
    .unwrap();
    let graph = s.document().graph().clone();
    assert_eq!(tokens.len(), 16);
    assert_eq!(holders(&graph, q).unwrap().len(), 3);
    let offer = graph.types.get("numeric.offer").unwrap();
    assert!(tokens.iter().all(|&n| graph.edges(n, offer).is_empty()));
    let original = s.allowance();
    let before = s.step_costs();
    let log = s.transitions().count();
    let check = |s: &Session| {
        assert_eq!(s.step_costs(), before);
        assert_eq!(s.transitions().count(), log);
        assert_eq!(
            s.document().graph().first_difference(&graph, &|_| false),
            None
        );
        assert_eq!(
            graph.mutation_revision(),
            s.document().graph().mutation_revision()
        );
    };
    let mut limited = original;
    limited.nodes_per_token = 0;
    s = s.with_allowance(limited);
    assert_eq!(
        s.apply_graph_edit(edit(vec![])),
        Err(E::Mention(MentionEditError::Budget))
    );
    check(&s);
    s = s.with_allowance(original);
    for cut in [2, 8, 16] {
        let count = std::cell::Cell::new(0);
        assert_eq!(
            s.apply_graph_edit_cancellable(edit(vec![]), &|| {
                count.set(count.get() + 1);
                count.get() == cut
            }),
            Err(E::Cancelled)
        );
        check(&s);
    }
    s.apply_graph_edit(edit(vec![])).unwrap();
    assert!(s.step_costs().nodes_read_bound - before.nodes_read_bound >= 16 + 3);
    assert!(holders(&s.document().graph(), q).unwrap().is_empty());
    assert_eq!(s.replay_difference(), Ok(None));
}
