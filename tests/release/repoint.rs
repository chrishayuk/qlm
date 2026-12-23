// Supplied Results and commitments are unlogged and cannot replay from session history.
// Test-only extension of compose_numeric's graph_edit fixture.
#[test]
fn delivery_committed_repoint() {
    use qlm_block::cycle::{apply_writes, identity::reference, selection};
    use qlm_block::invoke::operands;
    let mut counts = [0; 3];
    for protected in [None, Some(0), Some(1)] {
        for index in [0, 1, 2] {
            let (mut s, rs) = with_earlier_results(&["3", "3", "5"]);
            let make = |s: &mut Session, idx: usize| {
                let mention = s.mentions()[idx].node;
                s.apply_graph_edit(R::MentionRepoint { mention, to: rs[0] })
                    .unwrap();
                // The fixture supplies a computation, never a pin. The common
                // dependency writer must record the exact revision it consumed.
                let payload = result(s, "3", false, &[mention, rs[0]]);
                let pin = {
                    let g = s.document().graph();
                    let uses = reference::uses(&g, payload).unwrap();
                    assert_eq!(uses.len(), 1);
                    assert_eq!(uses[0].owner, mention);
                    uses[0].revision
                };
                let product = result(s, "6", false, &[payload]);
                let mut g = s.document().graph_mut();
                if protected == Some(idx) {
                    let goal = g
                        .add_node(
                            NodeKind::Goal,
                            Provenance {
                                mode: Mode::Supplied,
                                by: None,
                                op: "test".into(),
                            },
                        )
                        .unwrap();
                    let writes = selection::commit(&g, goal, product);
                    apply_writes(&mut g, None, &writes).unwrap();
                }
                assert_eq!(reference::target(&g, pin), Ok(rs[0]));
                assert!(selection::is_eligible(&g, product).unwrap());
                (mention, pin, payload, product)
            };
            let (mention, pin, payload, product) = make(&mut s, 0);
            let (_, peer, other_payload, other_product) = make(&mut s, 1);
            assert_ne!(pin, peer);
            let graph = s.document().graph().clone();
            let costs = s.step_costs();
            let edits = s.graph_edits().len();
            let before = s.record().to_string();
            let changed = s.apply_graph_edit(R::MentionRepoint {
                mention,
                to: rs[index],
            });
            let g = s.document().graph();
            let t = QuantityTypes::lookup(&g).unwrap();
            let visible = operands(&g, &t, &|_| vec![]).unwrap();
            let old = |node| visible.iter().any(|op| op.node == node);
            assert_eq!(reference::target(&g, peer), Ok(rs[0]));
            assert!(old(other_payload) && old(other_product));
            if protected == Some(0) {
                let Err(GraphEditError::Mention(MentionEditError::Committed {
                    mention: refused,
                    result: dependency,
                })) = changed
                else {
                    panic!("expected a typed committed refusal for target {index}");
                };
                assert_eq!(refused, mention);
                assert!([pin, payload, product].contains(&dependency));
                assert_eq!(reference::target(&g, pin), Ok(rs[0]));
                assert!(old(payload) && old(product));
                assert_eq!(graph.mutation_revision(), g.mutation_revision());
                assert!(graph.first_difference(&g, &|_| false).is_none());
                drop(g);
                assert_eq!(costs, s.step_costs());
                assert_eq!(edits, s.graph_edits().len());
                assert_eq!(before, s.record().to_string());
                counts[0] += 1;
            } else {
                changed.expect("unprotected use must remain editable");
                assert!(reference::target(&g, pin).is_err());
                assert!(!old(product) && !old(payload));
                assert_eq!(g.attr(product, t.value), Some(&Value::int(6)));
                drop(g);
                assert_eq!(s.mentions()[0].is, Some(rs[index]));
                assert_eq!(s.graph_edits().len(), edits + 1);
                counts[if protected.is_some() { 1 } else { 2 }] += 1;
            }
            println!("REPOINT protected={protected:?} target={index}");
        }
    }
    assert_eq!(counts, [3, 3, 3]);
}
