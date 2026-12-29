#[test]
fn maths_unlogged_bind_negative() {
    use qlm_block::cycle::identity::reference;
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let words = text(&m);
    let mut accepted = 0;
    for idx in [1, 2, 4, 7, 8] {
        let s = pushed(&c, &m, &words);
        let (owner, entity, reason) = {
            let g = s.document().graph();
            let owner = g.token_nodes()[idx];
            let set = candidates(&g, owner).unwrap();

            assert_eq!(set.len(), 1);
            (owner, set[0].node, format!("{:?}", set[0].reason))
        };
        assert!(s.replay_difference().unwrap().is_none());
        let mut g = s.document().graph_mut();
        let count = g.len();
        let binding = reference::bind(&mut g, owner);
        let Ok(pin) = binding else {
            assert!(matches!(binding,Err(reference::Refusal::Ineligible(n)) if n == owner));
            let current = qlm_block::slots::is_current(&g, owner);
            let cause = qlm_block::cycle::selection::ineligibility(&g, owner).unwrap();
            assert_eq!(g.len(), count);
            drop(g);
            assert!(s.replay_difference().unwrap().is_none());
            println!("CASE index={idx} reason={reason} owner={owner} entity={entity} bind={binding:?} current={current} cause={cause:?}");
            continue;
        };
        accepted += 1;
        let target = reference::target(&g, pin);
        assert_eq!(target, Ok(entity));
        assert_eq!(g.len(), count + 1);
        drop(g);
        assert!(s.graph_edits().is_empty());
        let diff = s.replay_difference().unwrap().unwrap();
        assert_eq!(
            diff,
            qlm_block::compose::reconstruct::ReplayDifference::Graph(
                qlm_block::state::GraphDifference::Structure("node counts")
            )
        );
        println!("CASE index={idx} reason={reason} entity={entity} owner={owner} pin={pin} target={target:?} diff={diff:?}");
    }
    assert_eq!(accepted, 4);
}
