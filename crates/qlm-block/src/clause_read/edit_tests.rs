use super::*;
use crate::state::sequence::PRECEDES;

#[test]
fn directed_order_survives_allocation_permutation_and_refuses_a_broken_chain() {
    let r = read(&[(Evidence::SharedOnce, 2.)], 0.5);
    let s = selected(0.5);
    let normal = document(&FACTS);
    r.write_selection(&mut normal.graph_mut()).unwrap();
    let mut permuted = FACTS;
    permuted.swap(0, 2);
    permuted.swap(9, 10);
    let d = document(&permuted);
    let mut g = d.graph_mut();
    let seq = g.types.get(PRECEDES).unwrap();
    let mut ids = g.token_sequence().unwrap();
    for &n in &ids {
        g.remove_edges(n, seq).unwrap();
    }
    ids.swap(0, 2);
    ids.swap(9, 10);
    for pair in ids.windows(2) {
        g.add_edge(pair[0], seq, pair[1], 1.).unwrap();
    }
    r.write_selection(&mut g).unwrap();
    let sel = g.types.get(SELECTS).unwrap();
    assert!(g.edges(ids[9], sel).is_empty());
    assert_eq!(g.edges(ids[10], sel).len(), 2);
    assert_eq!(s.found(&g).unwrap(), s.found(&normal.graph()).unwrap());
    assert_eq!(
        bits(&s.predict(&g, &base()).unwrap()),
        bits(&s.predict(&normal.graph(), &base()).unwrap())
    );
    let (_, report) = r.evidence(&g, &base()).unwrap();
    assert_eq!(report["selection"]["edges"][0]["tokens"], json!(ids[..3]));
    g.remove_edges(ids[9], seq).unwrap();
    assert!(s.found(&g).is_err());
    assert!(r.write_selection(&mut g).is_err());
}

#[test]
fn exhausted_selection_is_distinct_from_a_proposal() {
    let r = read(&[(Evidence::SharedOnce, 2.)], 0.5);
    let d = document(&FACTS);
    let mut g = d.graph_mut();
    let original = g.state_budgets().unwrap();
    let mut budget = original;
    budget.max_edges = 4;
    g.set_state_budgets(budget);
    assert!(matches!(
        r.write_selection(&mut g),
        Err(crate::occurrence::ReadError::Write(
            crate::cycle::WriteRefusal::Budget(_)
        ))
    ));
    let (_, report) = r.evidence(&g, &base()).unwrap();
    assert_eq!(report["selection"]["status"], "unread");
    assert_eq!(report["selection"]["edges"], json!([]));
    g.set_state_budgets(original);
    assert!(r.write_selection(&mut g).unwrap());
    assert!(!r.write_selection(&mut g).unwrap());
}

/// Only the latest learned choice is on the graph. The one before it goes in the list that writes the next, and an
/// intervention stays. The live edges can be removed, redirected and restored like any other.
#[test]
fn one_learned_choice_is_on_the_graph_and_an_intervention_stays() {
    let r = read(&[(Evidence::SharedOnce, 2.)], 0.5);
    let s = selected(0.5);
    let mut d = document(&FACTS);
    r.write_selection(&mut d.graph_mut()).unwrap();
    let choices = |d: &crate::compose::Document| {
        let g = d.graph();
        let sel = g.types.get(SELECTS).unwrap();
        let tokens = g.token_sequence().unwrap();
        let held = tokens.iter().map(|&t| g.edges(t, sel).len());
        held.collect::<Vec<_>>()[FACTS.len() - 1..].to_vec()
    };
    let word = |d: &mut crate::compose::Document, t: u32| {
        d.push(t).unwrap();
        let mut g = d.graph_mut();
        let token = g.current().unwrap();
        let limits = FormLimits::for_document(FACTS.len() + 2, 16);
        write_occurrence(
            &mut g,
            token,
            &LexicalIdentity::word(&t.to_string()),
            limits,
        )
        .unwrap();
        r.write_selection(&mut g).unwrap();
        token
    };
    assert_eq!(choices(&d), [2]);
    let second = word(&mut d, HAT);
    assert_eq!(choices(&d), [0, 2]);
    // the superseded read still says that it was made, so it is not made again
    let made = d.graph().types.get(READ_MADE).unwrap();
    let first = d.graph().token_sequence().unwrap()[FACTS.len() - 1];
    assert_eq!(d.graph().attr(first, made), Some(&qlm_alu::Value::int(2)));

    let learned = s.found(&d.graph()).unwrap();
    {
        let mut g = d.graph_mut();
        let sel = g.types.get(SELECTS).unwrap();
        let edges = g.edges(second, sel);
        g.remove_edges(second, sel).unwrap();
        assert!(s.found(&g).unwrap().is_empty());
        g.add_edge(second, sel, edges[1].dst, 1.).unwrap();
        assert_ne!(s.found(&g).unwrap(), learned);
        g.remove_edges(second, sel).unwrap();
        for e in &edges {
            g.add_edge(second, sel, e.dst, e.weight).unwrap();
        }
        assert_eq!(s.found(&g).unwrap(), learned);
        g.set_attr(second, made, qlm_alu::Value::int(INTERVENTION))
            .unwrap();
    }
    word(&mut d, CUP);
    assert_eq!(choices(&d), [0, 2, 2], "the intervention stays");
}
