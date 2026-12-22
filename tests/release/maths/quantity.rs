#[test]
fn maths_logged_quantity_replay() {
    for i in 0..2 {
        for middle in ["40", ["3", "4"][i]] {
            let mut s = session();
            push_words(&mut s, &QUESTION);
            let original = s.mentions();
            let mut versions = vec![original[i].node];
            assert!(s.replay_difference().unwrap().is_none());
            for x in [middle, ["3", "4"][i]] {
                s.apply_graph_edit(R::MentionValue {
                    mention: *versions.last().unwrap(),
                    value: x.parse().unwrap(),
                })
                .unwrap();
                let now = s.mentions();
                assert_eq!(now[i].token, original[i].token);
                assert_eq!(now[i].value, Some(x.parse().unwrap()));
                assert_eq!(now[1 - i].node, original[1 - i].node);
                assert!(!versions.contains(&now[i].node));
                let g = s.document().graph();
                let t = QuantityTypes::lookup(&g).unwrap();
                let ops = qlm_block::invoke::operands(&g, &t, &|_| vec![]).unwrap();
                let live = |node| ops.iter().any(|o| o.node == node);
                for &prior in &versions {
                    assert!(!qlm_block::slots::is_current(&g, prior) && !live(prior));
                    assert!(g.attr(prior, t.value).is_some());
                }
                assert!(live(now[i].node) && live(now[1 - i].node));
                drop(g);
                versions.push(now[i].node);
                assert!(s.replay_difference().unwrap().is_none());
            }
            assert_eq!(s.graph_edits().len(), 2);
            println!("CASE index={i} middle={middle} versions={versions:?}");
        }
    }
}
