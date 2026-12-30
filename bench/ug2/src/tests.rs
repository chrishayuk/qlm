use crate::{data::*, graph::*, micro::*, ports::*, program::*};

fn row(v: &[u32]) -> Trial {
    Trial {
        text: v.to_vec(),
        goal: 1,
        referent: 0,
        trail: vec![],
        other: 0,
        revoke: 0,
        sham: 0,
    }
}
#[test]
fn zero_and_scope_are_absorbing() {
    let xs = [row(&[1, 2, 1]), row(&[1]), row(&[1, 2, 2, 1])];
    let mut plan = Plan::default();
    let ids = ["", "L", "R", "P", "N", "PN", "LLR"].map(|w| plan.path(w));
    plan.run(Trial::assemble(&xs).0, 2, |_, s| {
        let r = |j: usize| s.value(0, ids[j]).unwrap().map();
        assert_eq!(r(0), [0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(r(1), [0, 0, 1, 2, 0, 0, 5, 6, 7]);
        assert_eq!(r(2), [0, 2, 3, 0, 0, 6, 7, 8, 0]);
        assert_eq!(r(3), [0, 0, 0, 1, 0, 0, 0, 6, 5]);
        assert_eq!(r(4), [0, 3, 0, 0, 0, 8, 7, 0, 0]);
        assert_eq!(r(5), [0, 0, 0, 3, 0, 0, 0, 7, 8]);
        assert_eq!(r(6), [0, 0, 0, 2, 0, 0, 0, 6, 7])
    });
}
#[test]
fn fold_horizon_is_inclusive() {
    let xs = [row(&[1, 3, 4, 1])];
    let c = Code {
        before: "L".into(),
        jump: "L".into(),
        after: "".into(),
        guard: Decision::If(
            Atom { a: 0, b: 0 },
            Box::new(Decision::Stop),
            Box::new(Decision::More),
        ),
    };
    for (bound, expected) in [(1, 0), (2, 0), (3, 1), (12, 1)] {
        assert_eq!(evaluate(&xs, Some(&c), bound, false).hits, expected);
    }
    assert_eq!(evaluate(&xs, None, 1, false).missing, 1);
}
#[test]
#[should_panic]
fn zero_horizon_is_invalid() {
    lower(&mut Plan::default(), &Code::straight("L"), 0);
}
#[test]
fn candidate_count_and_duplicates() {
    assert_eq!(words(6, "LRPN").len(), 5461);
    assert_eq!(language().len(), 74);
    let a = Seed {
        seed: 7666,
        family: "all".into(),
        size: 4,
        noise: 0,
    };
    let mut b = a.clone();
    b.noise = 1;
    let x = generate(&a, 32, "feedback", 633 << 40);
    let y = generate(&b, 32, "feedback", 633 << 40);
    for (unique, dup) in x.into_iter().zip(&y) {
        assert_eq!(unique.text.len(), dup.text.len());
        assert_eq!(unique.referent, dup.referent);
        assert_eq!(unique.trail, dup.trail);
        assert_ne!(unique.goal, dup.goal)
    }
}
#[test]
fn bracket_search_hits_budget_and_preserves_exact_identity() {
    let xs = [row(&[1, 4, 2]), row(&[1, 3, 7])];
    let dict = [Code::straight("L"), Code::straight("R")];
    let data = Tables::compile(&xs, &dict, 4, 1);
    let failed = search(&data, &dict, "free", 2, 4, 0);
    assert!(failed.term.is_none() && failed.cut);
    let fit = search(&data, &dict, "free", 2, 4, 30);
    assert_eq!(fit.layer, 2);
    let z = run(&xs, &dict, fit.term.as_ref(), 4, true);
    assert_eq!((z.hits, z.refs, z.missing), (2, 2, 0));
}
#[test]
fn powered_maps_preserve_pair_domains_and_diagonal() {
    let raw = [row(&[1, 2, 3, 1, 3]), row(&[4]), row(&[2, 2, 2, 2])];
    let vocab = language();
    for bound in [1, 2, 3] {
        let a = Tables::build(&raw, &vocab, bound, 3, false);
        let b = Tables::build(&raw, &vocab, bound, 2, true);
        assert_eq!(a.parity(&b), 74 * 10 + 72 * (25 + 1 + 16))
    }
}
#[test]
fn no_zero_alias_when_comparing_missing_values() {
    let data = [[0, 0, 0], [1, 1, 3], [1, 1, 3], [1, 1, 9]];
    assert!(agrees(&data, 1, 2));
    assert!(!agrees(&data, 0, 0));
    assert!(!agrees(&data, 2, 3));
}
#[test]
fn answer_oracle_not_used_by_deployed_graph() {
    let mut a = vec![row(&[2, 3, 7, 2, 1])];
    let c = Code::straight("LP");
    let first = evaluate(&a, Some(&c), 3, false);
    assert_eq!(first.pred, vec![1]);
    a[0].goal = 55;
    a[0].trail = vec![4, 1];
    a[0].referent = 3;
    assert_eq!(first.pred, evaluate(&a, Some(&c), 3, false).pred)
}
#[test]
fn full_unlabelled_program_column_agrees_with_deployment() {
    let spec = crate::books::Slice {
        book: "frankenstein".to_string(),
        offset: 4000,
        n: 24,
    };
    let mut vocab = crate::books::Vocab::new();
    let b = crate::books::Book::read(&spec, 8, &mut vocab);
    let xs = crate::bridge::chunk(&b, false, 0, 24);
    let ops = language();
    let ids = (0..ops.len()).collect::<Vec<_>>();
    let ix = Index::compile(&xs, &ops, &ids, 8);
    for j in [0, 1, 3, 5, 9, 27, 37, 50, 73] {
        let out = execute(&xs, &ops, Some(&[j]), 8, false);
        for (i, &pos) in out.selected.iter().enumerate() {
            let k = ix.maps[&j][ix.q[i]] as usize;
            assert_eq!(pos, if k == 0 { 0 } else { k - 8 * i })
        }
    }
}
