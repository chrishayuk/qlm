#[test]
fn delivery_selected() {
    use crate::selected_read::Contribution;
    let r = read(&[(Evidence::SharedOnce, 2.)], 0.5);
    let d = document(&FACTS);
    r.write_selection(&mut d.graph_mut()).unwrap();
    let g = d.graph();
    let last = *g.token_nodes().last().unwrap();
    let rel = g.types.get(SELECTS).unwrap();
    let clauses = g.nodes_of(qlm_block::state::NodeKind::Clause);
    for (arm, weights) in [
        [0., 0.],
        [1., 0.],
        [0., 1.],
        [0.5, 0.5],
        [1., 1e-12],
        [1e-12, 1.],
        [0.25, 0.75],
    ]
    .into_iter()
    .enumerate()
    {
        let mut state = (*g).clone();
        state.remove_edges(last, rel).unwrap();
        for (&node, w) in clauses.iter().zip(weights) {
            if w > 0. {
                state.add_edge(last, rel, node, w).unwrap();
            }
        }
        for beta in [0., 0.5, 2.] {
            for strength in [None, Some(0.), Some(0.5), Some(6.)] {
                let mut s = selected(beta);
                s.contribution = strength.map(Contribution::additive);
                let support = s.support(&state, 64).unwrap();
                let before = state.mutation_revision();
                let found = support.eligible();
                let [left, right] = weights;
                let mut expected = Vec::new();
                if left > 0.0 {
                    expected.extend([(ANN, left), (CUP, left)]);
                }
                if right > 0.0 {
                    expected.extend([(BEN, right), (HAT, right), (AND, right), (STOP, right)]);
                }
                if (left > 0.0) != (right > 0.0) {
                    expected.push((HAS, left + right));
                }
                expected.sort_by_key(|x| x.0);
                assert_eq!(found.to_vec(), expected);
                let links = support.witnesses().collect::<Vec<_>>();
                let expected_links = 3 * usize::from(left > 0.0) + 5 * usize::from(right > 0.0);
                assert_eq!(links.len(), expected_links);
                let has: Vec<_> = links
                    .iter()
                    .filter(|(w, _)| w.word == Some(HAS))
                    .map(|(w, _)| w.token)
                    .collect();
                assert_eq!(
                    has.len(),
                    usize::from(left > 0.0) + usize::from(right > 0.0)
                );
                if has.len() == 2 {
                    assert_ne!(has[0], has[1]);
                }
                let p = base();
                let decision = support.decision(&p).unwrap();
                assert_eq!(
                    bits(&decision.output),
                    bits(&s.predict(&state, &p).unwrap())
                );
                if strength.unwrap_or(0.) == 0. {
                    assert_eq!(bits(&decision.redistributed), bits(&decision.output));
                }
                let mass = |row: &[f64]| {
                    found
                        .iter()
                        .map(|&(i, _)| row[i as usize].exp())
                        .sum::<f64>()
                };
                assert!((mass(&decision.redistributed) - mass(&p)).abs() < 1e-13);
                assert_eq!(before, state.mutation_revision());
                println!(
                    "B28 {arm} {beta} {strength:?} {:?} {:?} {:?} {:?} {:?}",
                    links,
                    found,
                    decision.strength,
                    bits(&decision.redistributed),
                    bits(&decision.output)
                );
            }
        }
    }
}
