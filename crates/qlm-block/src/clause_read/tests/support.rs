use super::*;

#[test]
fn support_preserves_a_tiny_rival_and_every_occurrence_before_admission() {
    use crate::cycle::selection::Admission;
    let writer = read(&[(Evidence::SharedOnce, 2.)], 0.5);
    let reader = selected(1.);
    let d = document(&[ANN, HAS, CUP, CUP, AND, BEN, HAS, CUP, STOP, END, ANN, HAS]);
    let order = d.graph().token_sequence().unwrap();
    assert_eq!(reader.support(&d.graph(), 0).unwrap().witnesses().len(), 0);
    let rank = |rival| {
        let mut g = d.graph_mut();
        writer.write_selection(&mut g).unwrap();
        let last = *order.last().unwrap();
        let rel = g.types.get(SELECTS).unwrap();
        let clauses = g.nodes_of(crate::state::NodeKind::Clause);
        g.remove_edges(last, rel).unwrap();
        for (i, c) in clauses.into_iter().enumerate() {
            g.add_edge(last, rel, c, if i == 0 { 1. } else { rival })
                .unwrap();
        }
    };
    rank(1e-12);
    assert!(matches!(
        reader.support(&d.graph(), 8),
        Err(ReadError::WitnessLimit { limit: 8 })
    ));
    let trace = || {
        let g = d.graph();
        let support = reader.support(&g, 9).unwrap();
        assert_eq!(support.witnesses().len(), 9);
        assert_eq!(support.eligible(), reader.found(&g).unwrap());
        let decision = support.decision(&base()).unwrap();
        assert_eq!(decision.strength, None);
        assert_eq!(
            bits(&decision.redistributed),
            bits(&reader.observe(&g, &base()).unwrap().0)
        );
        assert_eq!(
            bits(&decision.output),
            bits(&reader.predict(&g, &base()).unwrap())
        );
        assert!(support.decision(&base()[1..]).is_err());
        let mut seen = std::collections::BTreeMap::new();
        let mut terms = Vec::new();
        for (w, status) in support.witnesses() {
            assert_eq!(w.query, *order.last().unwrap());
            assert_eq!(w.membership, 1.);
            assert_eq!(
                support.graph().provenance(w.source).unwrap().op,
                CUTS_SUPPLIED
            );
            if status == Admission::Unique {
                seen.insert(w.word.unwrap(), w.weight);
            }
            if [order[2], order[3], order[7]].contains(&w.token) {
                terms.push((*w, status));
            }
        }
        assert_eq!(
            reader.found(&g).unwrap(),
            seen.into_iter().collect::<Vec<_>>()
        );
        (terms, bits(&reader.predict(&g, &base()).unwrap()))
    };
    let initial = trace();
    assert_eq!(initial.0.len(), 3);
    assert!(initial.0.iter().all(|(_, s)| *s == Admission::Shared));
    assert_eq!(initial.0[2].0.weight, 1e-12);
    rank(1e-9);
    let larger = trace();
    assert_eq!(larger.0[2].0.weight, 1e-9);
    assert!(larger.0.iter().all(|(_, s)| *s == Admission::Shared));
    rank(0.);
    {
        let g = d.graph();
        assert!(matches!(
            reader.support(&g, 9),
            Err(ReadError::InvalidSelectionWeight)
        ));
        assert_eq!(
            reader.predict(&g, &base()),
            Err(ReadError::InvalidSelectionWeight)
        );
    }
    {
        let mut g = d.graph_mut();
        let rel = g.types.get(SELECTS).unwrap();
        g.remove_edges(*order.last().unwrap(), rel).unwrap();
        g.add_edge(*order.last().unwrap(), rel, initial.0[0].0.source, 1.)
            .unwrap();
        let remaining = reader.support(&g, 9).unwrap();
        assert_eq!(remaining.witnesses().len(), 4);
        assert!(remaining.eligible().contains(&(CUP, 1.)));
        assert!(remaining.decision(&base()).is_ok());
    }
    rank(1e-12);
    assert_eq!(initial, trace());
    link_form(&mut d.graph_mut(), order[7], false).unwrap();
    rank(1e-12);
    let changed = trace();
    assert_eq!(changed.0[2].1, Admission::NoForm);
    assert_eq!(changed.0[2].0.token, order[7]);
    assert_eq!(changed.0[0].1, Admission::Unique);
    assert_eq!(changed.0[1].1, Admission::Unique);
    assert_ne!(initial.1, changed.1);
    link_form(&mut d.graph_mut(), order[7], true).unwrap();
    rank(1e-12);
    assert_eq!(initial, trace());
}

#[test]
fn swapping_members_swaps_support_and_output_at_fixed_selection() {
    let d = document(&FACTS);
    let reader = selected(1.);
    let writer = read(&[(Evidence::SharedOnce, 2.)], 0.5);
    writer.write_selection(&mut d.graph_mut()).unwrap();
    let order = d.graph().token_sequence().unwrap();
    let (left, right) = (order[2], order[6]);
    let sources = d.graph().nodes_of(crate::state::NodeKind::Clause);
    let member = d.graph().types.get(MEMBER).unwrap();
    let original: Vec<_> = sources
        .iter()
        .map(|&c| d.graph().edges(c, member))
        .collect();
    let inspect = || {
        let g = d.graph();
        let support = reader.support(&g, 8).unwrap();
        let pair = [left, right].map(|token| {
            let (w, status) = support.witnesses().find(|(w, _)| w.token == token).unwrap();
            assert_eq!(status, crate::cycle::selection::Admission::Unique);
            (w.source, w.weight.to_bits())
        });
        let output = support.decision(&base()).unwrap().output;
        assert_eq!(bits(&output), bits(&reader.predict(&g, &base()).unwrap()));
        (pair, bits(&output))
    };
    let rewrite = |swap: bool| {
        let mut g = d.graph_mut();
        for (&c, edges) in sources.iter().zip(&original) {
            g.remove_edges(c, member).unwrap();
            for e in edges {
                let dst = if swap && e.dst == left {
                    right
                } else if swap && e.dst == right {
                    left
                } else {
                    e.dst
                };
                g.add_edge(c, member, dst, e.weight).unwrap();
            }
        }
    };
    let before = inspect();
    assert_ne!(before.0[0].1, before.0[1].1);
    rewrite(true);
    let after = inspect();
    assert_eq!(after.0, [before.0[1], before.0[0]]);
    assert_ne!(after.1[CUP as usize], before.1[CUP as usize]);
    assert_ne!(after.1[HAT as usize], before.1[HAT as usize]);
    rewrite(false);
    assert_eq!(before, inspect());
}

#[test]
fn underflow_cannot_publish_a_partial_selection() {
    let d = document(&FACTS);
    let writer = read(&[(Evidence::SharedOnce, 2000.)], 0.5);
    let mut g = d.graph_mut();
    let before = g.mutation_revision();
    assert_eq!(
        writer.write_selection(&mut g),
        Err(ReadError::InvalidSelectionWeight)
    );
    assert_eq!(g.mutation_revision(), before);
    assert!(g.nodes_of(crate::state::NodeKind::Clause).is_empty());
    assert!(read(&[(Evidence::SharedOnce, 1.)], 0.5)
        .write_selection(&mut g)
        .unwrap());
}
