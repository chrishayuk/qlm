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
