use super::*;

#[test]
fn disjoint_rectangles_preserve_identities() {
    let cover = vec![
        vec![vec![0, 1], vec![0], vec![1]],
        vec![vec![1], vec![1], vec![1]],
        vec![vec![0], vec![1], vec![1]],
        vec![vec![1], vec![1], vec![0]],
    ];
    let members = ids(&cover, 5);
    let compact = merge(cover);
    assert!(compact.len() <= 3);
    assert_eq!(members, ids(&compact, 5));
    assert!(!members.contains(&vec![0, 1, 0]));
    let table = vec![BTreeMap::from([(0, 0), (1, 1)]); 3];
    assert!(divide(&compact, &table, 4).is_none());
    let parts = divide(&compact, &table, 5).unwrap();
    assert_eq!(parts.len(), 5);
    assert_eq!(ids(&parts, 5), members);
}
#[test]
fn every_subset_of_binary_cube() {
    for mask in 0..256 {
        let parts: Vec<Product> = (0..8)
            .filter(|&i| mask & (1 << i) != 0)
            .map(|i| (0..3).map(|j| vec![(i >> j) & 1usize]).collect())
            .collect();
        let members = ids(&parts, 8);
        assert_eq!(members, ids(&merge(parts), 8));
    }
}
#[test]
fn temporal_assignment_matches_brute_force() {
    let c = Spec {
        seed: 98401,
        audit_cap: 0,
        k: 2,
        n: 4,
        h: 3,
        depth: 1,
        limit: 20000,
        max_models: 20000,
        block: 80,
        menu: 4,
        labels: 4,
        test: 8,
        length: 5,
        bound: 16,
    };
    let xs = generate(&c, c.n, c.h, "train", 391);
    let rules = grammar(c.depth);
    let (found, summary) = resolve(&c, &xs, &rules);
    assert_eq!(summary["search_cut"], false);
    let axis = (0..rules.len()).collect::<Vec<_>>();
    let models = expand(&[vec![axis.clone(), axis]], c.max_models);
    let preds = predict(
        &c,
        &xs,
        &rules,
        &models,
        &(0..models.len()).collect::<Vec<_>>(),
        false,
        &mut Cost::default(),
    );
    let expected = models
        .into_iter()
        .zip(preds)
        .filter_map(|(a, p)| {
            xs.iter()
                .zip(p)
                .all(|(x, w)| w.value == val(x, x.obs.gold))
                .then_some(a.rules)
        })
        .collect::<BTreeSet<_>>();
    assert!(!expected.is_empty());
    assert_eq!(expected, ids(&found, c.max_models));
}
