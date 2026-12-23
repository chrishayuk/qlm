use super::*;
use crate::lexical::{form_of, FORM};

fn redirect(g: &mut Graph, token: usize, to: usize) {
    let rel = g.types.get(FORM).unwrap();
    assert_eq!(g.remove_edges(token, rel).unwrap(), 1);
    g.add_edge(token, rel, to, 1.).unwrap();
    prepare(g);
}
fn policy() -> Reuse {
    let mut r = runs(8);
    r.unknown = None;
    r.paths[0].weight = 1.;
    r
}
type Observation = (BTreeMap<u32, (Run, Vec<u64>)>, Vec<u64>);
fn observe(g: &Graph, r: &Reuse) -> Observation {
    let found = r.read(g, &base()).unwrap();
    assert!(found.gate.is_some());
    let words = found
        .candidates
        .iter()
        .map(|c| (c.word, (c.run, bits(&c.values))))
        .collect();
    (words, bits(&r.predict(g, &base()).unwrap()))
}

// C1. The second match grows without overtaking the first. Removing the
// last use of 3 changes the partition, hence also the normaliser of 2.
#[test]
fn redirect_changes_the_other_match_but_keeps_the_winner() {
    let ids = [0, 1, 2, END, 3, 2, 0, 1];
    let d = document(&ids);
    let mut g = d.graph_mut();
    let r = policy();
    let t = g.token_sequence().unwrap();
    let (one, three) = (form_of(&g, t[1]).unwrap(), form_of(&g, t[4]).unwrap());
    let span = |g: &Graph| {
        sequence(g, WIDTH, 16)
            .unwrap()
            .runs(8)
            .unwrap()
            .at(5)
            .unwrap()
            .1
            .length
    };
    let original = observe(&g, &r);
    assert_eq!(span(&g), 0);
    redirect(&mut g, t[4], one);
    let after = observe(&g, &r);
    assert_eq!(span(&g), 1);
    assert_eq!(after.0[&2].0.witness, Some(t[2]));
    assert_eq!(after.0[&2].0.length, 2);
    assert_eq!(original.0[&2], after.0[&2]);
    assert!(original.0.contains_key(&3) && !after.0.contains_key(&3));
    assert_eq!(after.1[5], original.1[5]);
    assert!((f64::from_bits(after.1[3]) - base()[3]).abs() < 1e-14);
    assert!(f64::from_bits(after.1[2]) < f64::from_bits(original.1[2]));
    // Native gate keeps used mass. Multiplying the base mass of 2
    // by 1+length adds 0.10 before normalising in each partition.
    for (row, mass) in [(&original.1, 0.60), (&after.1, 0.35)] {
        for (i, weighted) in [0.10, 0.20, 0.15].into_iter().enumerate() {
            assert!((f64::from_bits(row[i]).exp() - weighted * mass / (mass + 0.10)).abs() < 1e-14);
        }
    }
    assert!((f64::from_bits(after.1[4]) - base()[4]).abs() < 1e-14);
    let cold = document(&ids);
    let order = cold.graph().token_sequence().unwrap();
    let target = form_of(&cold.graph(), order[1]).unwrap();
    redirect(&mut cold.graph_mut(), order[4], target);
    assert_eq!(observe(&cold.graph(), &r), after);
    redirect(&mut g, t[4], three);
    assert_eq!(observe(&g, &r), original);
}

// C2. Swapping two form links shortens the winning match from four
// to two and moves the winner to the earlier Token.
#[test]
fn redirect_switches_witness_and_lowers_probability() {
    let ids = [0, 1, 2, 3, 1, 2, 3, 1];
    let r = policy();
    let swap = |g: &mut Graph| {
        let t = g.token_sequence().unwrap();
        let a = form_of(g, t[0]).unwrap();
        let b = form_of(g, t[3]).unwrap();
        redirect(g, t[0], b);
        redirect(g, t[3], a);
    };
    let d = document(&ids);
    let mut g = d.graph_mut();
    let t = g.token_sequence().unwrap();
    let original = observe(&g, &r);
    let old = original.0[&2].0;
    assert_eq!((old.witness, old.length), (Some(t[5]), 4));
    swap(&mut g);
    let after = observe(&g, &r);
    let new = after.0[&2].0;
    assert_eq!((new.witness, new.length), (Some(t[2]), 2));
    assert!(f64::from_bits(after.1[2]) < f64::from_bits(original.1[2]));
    assert_eq!(original.0[&1].0, after.0[&1].0);
    assert_eq!(original.0[&1].1[0], after.0[&1].1[0]);
    assert_eq!(&after.1[4..], &original.1[4..]);
    for i in [0, 3] {
        let odds = |row: &[u64]| f64::from_bits(row[1]) - f64::from_bits(row[i]);
        assert!((odds(&original.1) - odds(&after.1)).abs() < 1e-14);
    }
    let cold = document(&ids);
    swap(&mut cold.graph_mut());
    assert_eq!(observe(&cold.graph(), &r), after);
    swap(&mut g);
    assert_eq!(observe(&g, &r), original);
}

#[test]
fn irrelevant_edges_and_attributes_are_inert_but_duplicate_end_links_refuse() {
    let d = document(&[0, 1, 2, END, 1, 2, 0, 1]);
    let mut g = d.graph_mut();
    let t = g.token_sequence().unwrap();
    let r = policy();
    let original = observe(&g, &r);
    let sources = |g: &Graph| sequence(g, WIDTH, 16).unwrap().sources().to_vec();
    let before = sources(&g);
    let a = before[2].form.unwrap();
    let b = before[3].form.unwrap();
    let unrelated = g.types.id("test.irrelevant");
    g.add_edge(t[2], unrelated, a, 1.).unwrap();
    g.add_edge(a, unrelated, b, 1.).unwrap();
    g.set_attr(t[2], unrelated, qlm_alu::Value::Int(1.into()))
        .unwrap();
    assert_eq!(sources(&g), before);
    assert_eq!(observe(&g, &r), original);
    let rel = g.types.get(FORM).unwrap();
    g.add_edge(t[3], rel, b, 1.).unwrap();
    assert!(
        matches!(sequence(&g,WIDTH,16),Err(ReadError::Identity(crate::lexical::Unresolved::Malformed(n))) if n==t[3])
    );
    assert!(r.predict(&g, &base()).is_err());
}

// C5, C8. Compare every follower, including places a particular copy
// policy might filter out. A detached END still marks a boundary.
#[test]
fn depth_order_and_detach_match_flat_and_cold_reads() {
    let d = document(&[0, 1, END, 2, 0, 1, END, 2]);
    let t = d.graph().token_sequence().unwrap();
    let copy = |g: &Graph| {
        let row = sequence(g, WIDTH, 16).unwrap().runs(2).unwrap();
        assert_eq!(
            row.sources().iter().map(|s| s.boundary).collect::<Vec<_>>(),
            [false, false, true, false, false, false, true, false]
        );
        let match_at_four = row.at(4).unwrap().1;
        assert_eq!(
            (match_at_four.length, match_at_four.within_sentence()),
            (2, 1)
        );
        assert!(match_at_four.crosses_end());
        assert!(!row.at(3).unwrap().1.crosses_end());
        let words: Vec<_> = row.sources().iter().map(|x| x.form).collect();
        (0..words.len())
            .map(|i| {
                let span = row.at(i).unwrap().1;
                assert_eq!(
                    span.forms,
                    words[..i]
                        .iter()
                        .rev()
                        .zip(words.iter().rev())
                        .take(2)
                        .take_while(|(x, y)| x.is_some() && x == y)
                        .count()
                );
                span
            })
            .collect::<Vec<_>>()
    };
    let r = policy();
    for edit in [None, Some(2), Some(1)] {
        let mut g = d.graph_mut();
        if let Some(i) = edit {
            link_form(&mut g, t[i], false).unwrap();
            prepare(&mut g);
        }
        let cold = (*g).clone();
        let first = copy(&g);
        let full = observe(&g, &r);
        assert_eq!(copy(&g), first);
        assert_eq!(observe(&cold, &r), full);
        assert_eq!(copy(&cold), first);
        if let Some(i) = edit {
            link_form(&mut g, t[i], true).unwrap();
            prepare(&mut g);
        }
    }
}

#[test]
fn shifted_control_uses_occurrence_order_even_when_form_ids_are_reversed() {
    let ids = [0, 1, 2, 3, 1, 2, 0, 1];
    let build = |reverse: bool| {
        let mut d = Document::new(StateBudgets {
            max_nodes: 64,
            max_edges: 20,
            max_dense_values: 0,
        });
        for id in ids {
            d.push(id).unwrap();
        }
        let t = d.graph().token_sequence().unwrap();
        for i in 0..ids.len() {
            let j = if reverse { ids.len() - 1 - i } else { i };
            write_occurrence(
                &mut d.graph_mut(),
                t[j],
                &LexicalIdentity::word(&ids[j].to_string()),
                FormLimits::for_document(ids.len(), 16),
            )
            .unwrap();
        }
        prepare(&mut d.graph_mut());
        d
    };
    let mut r = policy();
    r.paths[2].weight = 1.;
    let (a, b) = (build(false), build(true));
    let forms = |g: &Graph| {
        sequence(g, WIDTH, 16)
            .unwrap()
            .sources()
            .iter()
            .map(|s| s.form)
            .collect::<Vec<_>>()
    };
    assert_ne!(forms(&a.graph()), forms(&b.graph()));
    assert_eq!(observe(&a.graph(), &r), observe(&b.graph(), &r));
    for doc in [&a, &b] {
        let mut g = doc.graph_mut();
        let t = g.token_sequence().unwrap();
        let original = observe(&g, &r);
        link_form(&mut g, t[0], false).unwrap();
        prepare(&mut g);
        // First active forms are now 1,2,3,0. The shifted evidence of
        // each must refer to the next active form, wrapping 0 back to 1.
        let changed = observe(&g, &r);
        for (w, next) in [(1, 2), (2, 3), (3, 0), (0, 1)] {
            assert_eq!(changed.0[&w].1[2], changed.0[&next].1[0]);
        }
        assert_ne!(original, changed);
        link_form(&mut g, t[0], true).unwrap();
        prepare(&mut g);
        assert_eq!(observe(&g, &r), original);
    }
}
