// Session edits are real. Earlier Results, explicit demand and commitment are fixture setup.
#[test]
fn maths_protect_committed_repoint() {
    use qlm_block::cycle::{apply_writes, identity::reference, selection};
    let mut violations = vec![];
    for protected in [None, Some(0usize), Some(1)] {
        for destination in 0..3 {
            let (mut s, rs) = with_earlier_results(&["3", "3", "5"]);
            let mentions = s.mentions();
            // Distinct owner revisions, even though the initial endpoint is shared.
            let mut uses = vec![];
            for m in &mentions {
                s.apply_graph_edit(R::MentionRepoint {
                    mention: m.node,
                    to: rs[0],
                })
                .unwrap();
                let mut g = s.document().graph_mut();
                let pin = reference::bind(&mut g, m.node).unwrap();
                let payload = reference::materialise(&mut g, pin).unwrap();
                drop(g);
                let descendant = result(&s, "6", false, &[payload]);
                uses.push((pin, payload, descendant));
            }
            assert_eq!(uses.len(), 2);
            if let Some(i) = protected {
                let mut g = s.document().graph_mut();
                let goal = g
                    .add_node(
                        NodeKind::Goal,
                        Provenance {
                            mode: Mode::Supplied,
                            by: None,
                            op: "test commit".into(),
                        },
                    )
                    .unwrap();
                let writes = selection::commit(&g, goal, uses[i].2);
                apply_writes(&mut g, None, &writes).unwrap();
            }
            let before = s.document().graph().clone();
            let costs = s.step_costs();
            let record = s.record().to_string();
            let count = s.graph_edits().len();
            let edit = s.apply_graph_edit(R::MentionRepoint {
                mention: mentions[0].node,
                to: rs[destination],
            });
            let g = s.document().graph();
            let t = QuantityTypes::lookup(&g).unwrap();
            let ops = qlm_block::invoke::operands(&g, &t, &|_| vec![]).unwrap();
            let live = |n| ops.iter().any(|o| o.node == n);
            let (pin, payload, descendant) = uses[0];
            let (peer, other, other_descendant) = uses[1];
            assert_eq!(reference::target(&g, peer), Ok(rs[0]));
            assert!(live(other) && live(other_descendant));
            println!("CASE protected={protected:?} destination={destination} refused={} old_payload={} old_descendant={}",edit.is_err(),live(payload),live(descendant));
            if protected == Some(0) {
                if edit.is_ok() {
                    violations.push(destination);
                    continue;
                }
                assert!(
                    matches!(edit,Err(GraphEditError::Mention(MentionEditError::Committed{mention,result})) if mention==mentions[0].node && [pin,payload,descendant].contains(&result))
                );
                assert!(before.first_difference(&g, &|_| false).is_none());
                assert_eq!(before.mutation_revision(), g.mutation_revision());
                assert_eq!(reference::target(&g, pin), Ok(rs[0]));
                assert!(live(payload) && live(descendant));
                drop(g);
                assert_eq!(costs, s.step_costs());
                assert_eq!(record, s.record().to_string());
                assert_eq!(count, s.graph_edits().len());
            } else {
                edit.unwrap();
                assert!(reference::target(&g, pin).is_err());
                assert!(!live(payload) && !live(descendant));
                assert_eq!(g.attr(descendant, t.value), Some(&Value::int(6)));
                drop(g);
                assert_eq!(s.mentions()[0].is, Some(rs[destination]));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "committed dependency repointed at {violations:?}"
    );
}
