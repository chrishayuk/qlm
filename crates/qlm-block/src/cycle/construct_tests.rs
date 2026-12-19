//! [`super`]: the identity set a mention's word is given, under each policy, and its refusals.
use super::*;
use qlm_wgraph::{Mode, Predict, Provenance};

const ONE_PER_WORD: IdentityPolicy = IdentityPolicy {
    lexical: 1.0,
    introduced: 1.0,
    introduced_beside: 0.0,
    max_candidates: 1,
    max_assignments: 1,
};

fn graph(words: &[u32]) -> Graph {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(qlm_wgraph::StateBudgets {
        max_nodes: 8,
        max_edges: 4,
        max_dense_values: 0,
    });
    let label = g.types.id(ENTITY_WORD);
    for &w in words {
        let prov = Provenance {
            mode: Mode::Supplied,
            by: None,
            op: "fixture".into(),
        };
        let n = g.add_node(NodeKind::Entity, prov).unwrap();
        g.set_attr(n, label, Value::int(w)).unwrap();
    }
    g
}

#[test]
fn one_per_word_introduces_once_then_reads_the_word_s_entity() {
    let g = graph(&[7]);
    assert_eq!(
        construct(&g, 7, &[], &ONE_PER_WORD).unwrap(),
        [(Referent::Node(0), 1.0, IdentityReason::Lexical)]
    );
    assert_eq!(
        construct(&g, 8, &[], &ONE_PER_WORD).unwrap(),
        [(Referent::New, 1.0, IdentityReason::Introduced)]
    );
    // an Entity the same list introduced is a lexical candidate
    assert_eq!(
        construct(&g, 8, &[(8, 3)], &ONE_PER_WORD).unwrap(),
        [(Referent::Local(3), 1.0, IdentityReason::Lexical)]
    );
    assert_eq!(
        sole(&construct(&g, 7, &[], &ONE_PER_WORD).unwrap()),
        Some(Referent::Node(0))
    );
}

#[test]
fn an_open_world_policy_keeps_the_namesake_and_a_new_entity() {
    let g = graph(&[7, 7]);
    let open = IdentityPolicy {
        lexical: 2.0,
        introduced_beside: 0.5,
        max_candidates: 3,
        ..ONE_PER_WORD
    };
    let set = construct(&g, 7, &[], &open).unwrap();
    assert_eq!(
        set,
        [
            (Referent::Node(0), 2.0, IdentityReason::Lexical),
            (Referent::Node(1), 2.0, IdentityReason::Lexical),
            (Referent::New, 0.5, IdentityReason::Introduced),
        ]
    );
    // unresolved: no referent is picked
    assert_eq!(sole(&set), None);
}

#[test]
fn more_candidates_than_the_bound_is_refused_not_truncated() {
    let g = graph(&[7, 7]);
    assert_eq!(
        construct(&g, 7, &[], &ONE_PER_WORD),
        Err(ConstructError::TooMany {
            word: 7,
            candidates: 2,
            max: 1
        })
    );
}

#[test]
fn an_invalid_policy_is_refused() {
    let g = graph(&[]);
    let bad = [
        (
            IdentityPolicy {
                lexical: 0.0,
                ..ONE_PER_WORD
            },
            keys::LEXICAL,
        ),
        (
            IdentityPolicy {
                introduced: f64::NAN,
                ..ONE_PER_WORD
            },
            keys::INTRODUCED,
        ),
        (
            IdentityPolicy {
                introduced_beside: -1.0,
                ..ONE_PER_WORD
            },
            keys::INTRODUCED_BESIDE,
        ),
    ];
    for (p, name) in bad {
        match construct(&g, 1, &[], &p) {
            Err(ConstructError::Policy(PolicyError::Weight { name: n, .. })) => assert_eq!(n, name),
            other => panic!("{name}: {other:?}"),
        }
    }
    let none = IdentityPolicy {
        max_candidates: 0,
        ..ONE_PER_WORD
    };
    assert_eq!(
        construct(&g, 1, &[], &none),
        Err(ConstructError::Policy(PolicyError::NoCandidates))
    );
}
