// Test-only extension of compose_numeric's graph_edit fixture.
#[test]
fn delivery_committed_repoint() {
    use qlm_block::cycle::{apply_writes, identity::reference, selection};
    use qlm_block::invoke::operands;
    for committed in [false, true] {
        for index in [0, 1, 2] {
            let (mut s, rs) = with_earlier_results(&["3", "3", "5"]);
            let mention = s.mentions()[0].node;
            s.apply_graph_edit(R::MentionRepoint { mention, to: rs[0] })
                .unwrap();
            let (pin, payload, product) = {
                let mut g = s.document().graph_mut();
                let pin = reference::bind(&mut g, mention).unwrap();
                let payload = reference::materialise(&mut g, pin).unwrap();
                drop(g);
                let product = result(&s, "6", false, &[payload]);
                let mut g = s.document().graph_mut();
                if committed {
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
                (pin, payload, product)
            };
            let before = s.record().to_string();
            let changed = s.apply_graph_edit(R::MentionRepoint {
                mention,
                to: rs[index],
            });
            if let Err(error) = changed {
                assert_eq!(before, s.record().to_string());
                println!("REPOINT committed={committed} target={index} refused={error:?}");
                continue;
            }
            let g = s.document().graph();
            let t = QuantityTypes::lookup(&g).unwrap();
            let visible = operands(&g, &t, &|_| vec![]).unwrap();
            let old = |node| visible.iter().any(|op| op.node == node);
            assert!(reference::target(&g, pin).is_err());
            println!(
                "REPOINT committed={committed} target={index} old_payload={} old_product={}",
                old(payload),
                old(product)
            );
            if !committed {
                assert!(!old(product) && !old(payload));
            }
        }
    }
}
