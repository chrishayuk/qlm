use super::{
    marginal, project,
    support::{Assignment, ReadScope},
    Offer, ReadTables,
};

#[test]
fn equal_words_use_the_strongest_marginal_independent_of_node_order() {
    // The two interpretations offer distinct referents of word 0. Word 1
    // competes in both so losing mass changes the normalized prediction.
    let scope = ReadScope {
        assignments: [(3, 0.25), (4, 0.75)]
            .map(|(node, p)| Assignment {
                p,
                starts: vec![node],
                via: vec![(2, node, p)],
            })
            .into(),
        exclude: vec![],
    };
    let tables = ReadTables {
        a: 1.,
        b: 1.,
        n_classes: 1,
        ..Default::default()
    };
    let predict = |weights: &[(u32, f64)]| {
        tables
            .mix(
                &[-std::f64::consts::LN_2; 2],
                weights,
                &[0, 0],
                &vec![],
                None,
            )
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    };
    let run = |weak, strong| {
        let offers = marginal(
            &scope,
            [weak, strong]
                .map(|node| {
                    vec![
                        Offer {
                            node,
                            word: 0,
                            weight: 1.,
                        },
                        Offer {
                            node: 9,
                            word: 1,
                            weight: 0.5,
                        },
                    ]
                })
                .into(),
        );
        assert_eq!(offers.len(), 3);
        for (node, w) in [(weak, 0.25), (strong, 0.75), (9, 0.5)] {
            assert_eq!(offers.iter().find(|o| o.node == node).unwrap().weight, w);
        }
        predict(&project(offers))
    };
    let expected = predict(&[(0, 0.75), (1, 0.5)]);
    assert_ne!(expected, predict(&[(0, 0.25), (1, 0.5)]));
    assert_ne!(expected, predict(&[(0, 1.), (1, 0.5)]));
    assert_eq!(run(11, 10), expected);
    assert_eq!(run(10, 11), expected);
}

#[test]
fn ranked_and_distinct_offers_preserve_their_bits() {
    let offers = [(5, 2, 0.625), (6, 1, 0.5), (7, 2, 0.25)].map(|(node, word, weight)| Offer {
        node,
        word,
        weight,
    });
    assert_eq!(project(offers.to_vec()), vec![(1, 0.5), (2, 0.625)]);
    assert_eq!(project(offers[..2].to_vec()), vec![(1, 0.5), (2, 0.625)]);
    assert!(project(vec![]).is_empty());
}
