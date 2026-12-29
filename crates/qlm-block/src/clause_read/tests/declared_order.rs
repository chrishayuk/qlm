//! The clause read's four order types as declarations whose subject is a Clause node, against the read's own
//! arithmetic bit for bit; and a count through two relations, against a direct count. Each is a path over
//! relations the graph already has: none needed a variant of its own. The declarations are supplied here; the
//! clause read does not use them yet.
use super::*;
use crate::declared::{
    Feature, Frame, Measure, Origin, Outcome, Path, Pick, Quantity, Reach, Shape, Step, Subject,
    When,
};
use crate::lexical::FORM;
use crate::state::sequence::PRECEDES;
use std::collections::BTreeSet;

/// The most Tokens a document here has, and so the edges a path may follow at each step.
const MOST: usize = 16;

/// The Tokens a Clause node holds, along the edge the clause read wrote.
fn held() -> Path {
    Path::new(Origin::Subject, vec![Step::out(MEMBER)])
}

/// From an occurrence: the nodes that hold the Tokens this way of it, apart from the ones that hold it.
fn other_holders(onward: Step) -> Path {
    let own = Path::new(Origin::Picked, vec![Step::back(MEMBER)]);
    Path::new(Origin::Picked, vec![onward.any(), Step::back(MEMBER)]).keeping(
        vec![],
        When::Misses,
        own,
    )
}

/// Measured at the clause's latest Token.
fn at_latest(path: Path, shape: Shape) -> Feature {
    let of = Quantity::Measure {
        reach: Reach::Path(held()),
        pick: Pick::Latest,
        measure: Measure::Reached { path },
    };
    Feature::new(of, shape)
}

fn is(n: u64) -> Shape {
    Shape::Within { lo: n, hi: Some(n) }
}

/// Each order type and the declaration that should equal it.
fn declared() -> Vec<(Evidence, Feature)> {
    let after = || other_holders(Step::out(PRECEDES));
    let before = other_holders(Step::back(PRECEDES));
    vec![
        (Evidence::LastClause, at_latest(after(), is(0))),
        (Evidence::SecondLastClause, at_latest(after(), is(1))),
        (Evidence::LogDistance, at_latest(after(), Shape::Ln1p)),
        (Evidence::FirstClause, at_latest(before, is(0))),
    ]
}

/// How many Tokens the clause holds.
fn size() -> Feature {
    Feature::new(Quantity::Count(Reach::Path(held())), Shape::Identity)
}

/// A count through two relations, each followed both ways: the Clause nodes that hold a use of a form this one
/// holds a use of, itself included when it holds any.
fn sharing_clauses() -> Feature {
    let there = [Step::out(MEMBER), Step::out(FORM)];
    let back = [Step::back(FORM), Step::back(MEMBER)];
    let sharing = Path::new(Origin::Subject, there.into_iter().chain(back).collect());
    Feature::new(Quantity::Count(Reach::Path(sharing)), Shape::Identity)
}

fn frame<'g>(g: &'g Graph, features: &[&Feature]) -> Frame<'g> {
    let paths: Vec<&Path> = features.iter().flat_map(|f| f.paths()).collect();
    Frame::read(g, &[FORM], &paths, WIDTH, MOST, None).unwrap()
}

/// Documents of up to 14 Tokens over the vocabulary, the unknown word and END, from a fixed generator.
fn documents(n: usize) -> Vec<Vec<u32>> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = |bound: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % bound
    };
    (0..n)
        .map(|_| {
            let length = next(15) as usize;
            (0..length).map(|_| next(WIDTH as u64) as u32).collect()
        })
        .collect()
}

#[test]
fn the_order_types_are_paths_over_the_clause_nodes_bit_for_bit() {
    let pairs = declared();
    let types: Vec<_> = pairs.iter().map(|(e, _)| (*e, 1.0)).collect();
    let r = read(&types, 1.0);
    let (own, shared) = (size(), sharing_clauses());
    let (mut clauses, mut several, mut documents_read, mut sharing) = (0, 0, 0, 0);
    for ids in documents(400) {
        let d = document(&ids);
        let found = r.read(&d.graph()).unwrap();
        // a Clause node holds at most as many Tokens as the document's edge budget for one node
        if found.clauses.is_empty() || found.clauses.iter().any(|c| c.tokens.len() > 8) {
            continue;
        }
        r.write_selection(&mut d.graph_mut()).unwrap();
        let g = d.graph();
        let member = g.types.get(MEMBER).unwrap();
        let nodes = g.nodes_of(crate::state::NodeKind::Clause);
        let all: Vec<&Feature> = pairs
            .iter()
            .map(|(_, f)| f)
            .chain([&own, &shared])
            .collect();
        let frame = frame(&g, &all);
        // counted directly: the forms each clause holds a use of
        let form = |t: &NodeId| g.token_form(*t, FORM).unwrap();
        let forms = |c: &Clause| {
            c.tokens
                .iter()
                .filter_map(form)
                .collect::<BTreeSet<NodeId>>()
        };
        let held: Vec<BTreeSet<NodeId>> = found.clauses.iter().map(forms).collect();
        for (i, clause) in found.clauses.iter().enumerate() {
            // the node of this clause is the one that holds its first Token
            let holds = |&&n: &&NodeId| g.edges(n, member).iter().any(|e| e.dst == clause.start());
            let node = *nodes.iter().find(holds).unwrap();
            let subject = Subject {
                node: Some(node),
                ..Subject::default()
            };
            let value = |feature: &Feature| match frame.value(feature, &subject).unwrap() {
                Outcome::Value(got) => got,
                Outcome::Absent => panic!("{ids:?} clause {i}: absent"),
            };
            assert_eq!(
                value(&own),
                clause.tokens.len() as f64,
                "{ids:?} clause {i}"
            );
            for (k, (evidence, feature)) in pairs.iter().enumerate() {
                assert_eq!(
                    value(feature).to_bits(),
                    found.values[i][k].to_bits(),
                    "{ids:?} clause {i} {evidence:?}"
                );
            }
            let both = held
                .iter()
                .filter(|other| !other.is_disjoint(&held[i]))
                .count();
            assert_eq!(value(&shared), both as f64, "{ids:?} clause {i}");
            sharing += usize::from(both > 1);
            clauses += 1;
        }
        several += usize::from(found.clauses.len() > 2);
        documents_read += 1;
    }
    // the population exercises what it claims to
    assert!(
        documents_read > 100 && clauses > 300 && several > 30 && sharing > 30,
        "{documents_read} {clauses} {several} {sharing}"
    );
}

#[test]
fn a_path_from_a_subject_needs_one_and_reaches_nothing_from_a_node_that_holds_nothing() {
    let d = document(&FACTS);
    let r = read(&[(Evidence::LastClause, 1.0)], 1.0);
    r.write_selection(&mut d.graph_mut()).unwrap();
    let g = d.graph();
    let last = at_latest(other_holders(Step::out(PRECEDES)), is(0));
    let frame = frame(&g, &[&last]);
    // the pending position is no node
    assert!(frame.value(&last, &Subject::default()).is_err());
    // a node that holds nothing has no latest Token: absent, not zero
    let first = g.token_sequence().unwrap()[0];
    let form = Subject {
        node: g.token_form(first, FORM).unwrap(),
        ..Subject::default()
    };
    assert_eq!(frame.value(&last, &form).unwrap(), Outcome::Absent);
    // it starts from a subject, so it is not a gate's
    assert!(last.reads_candidate());
}
