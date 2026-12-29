//! Two of the clause read's shared-word types as declared sums whose subject is a Clause node, against the read's
//! own arithmetic: the count of words no other clause holds bit for bit, and the sum of reciprocals within the
//! last bits (a path reaches nodes in node order; the read adds in the order the sentence first uses the words).
//! Every word links here: which words link is model data that no path can read yet. The declarations are
//! supplied; the clause read does not use them.
use super::*;
use crate::declared::{
    Feature, Frame, Origin, Outcome, Path, Quantity, Reach, Shape, Step, Subject, When,
};
use crate::lexical::FORM;
use crate::state::sequence::IN_SENTENCE;

pub(super) const MOST: usize = 16;
/// The largest relative difference allowed between the two orders of summation.
pub(super) const ORDER: f64 = 4.0 * f64::EPSILON;

/// The forms the Clause node holds a use of that the open sentence also uses.
fn shared_forms() -> Path {
    let sentence = Path::new(Origin::Open, vec![Step::back(IN_SENTENCE)]);
    Path::new(Origin::Subject, vec![Step::out(MEMBER), Step::out(FORM)]).keeping(
        vec![Step::back(FORM)],
        When::Meets,
        sentence,
    )
}

/// From a form: how many Clause nodes hold a use of it.
pub(super) fn holders(shape: Shape) -> Feature {
    let path = Path::new(Origin::Subject, vec![Step::back(FORM), Step::back(MEMBER)]);
    Feature::new(Quantity::Count(Reach::Path(path)), shape)
}

fn over_shared(of: Feature) -> Feature {
    let (over, of) = (shared_forms(), Box::new(of));
    Feature::new(Quantity::Sum { over, of }, Shape::Identity)
}

fn rarity() -> Feature {
    over_shared(holders(Shape::Reciprocal))
}

fn once() -> Feature {
    over_shared(holders(Shape::Within { lo: 1, hi: Some(1) }))
}

/// The read with every word a linking word.
fn linking(types: &[(Evidence, f64)]) -> ClauseRead {
    let mut r = read(types, 1.0);
    r.data = Data {
        links: vec![true; WIDTH - 1],
        common: r.data.common.clone(),
    }
    .into();
    r
}

/// [`document`] with its sentences written as a session writes them.
pub(super) fn in_sentences(ids: &[u32], edges: usize) -> Document {
    within(ids, 64, edges)
}

/// The same with room for `nodes` written nodes.
pub(super) fn within(ids: &[u32], nodes: usize, edges: usize) -> Document {
    let mut d = Document::new(StateBudgets {
        max_nodes: nodes,
        max_edges: edges,
        max_dense_values: 0,
    });
    d.begin_sentence().unwrap();
    for &t in ids {
        d.push(t).unwrap();
        if t == END {
            d.begin_sentence().unwrap();
        }
        if t != UNKNOWN_ID {
            let mut g = d.graph_mut();
            let token = g.current().unwrap();
            let limits = FormLimits::for_document(ids.len(), 16);
            let identity = if t == END {
                LexicalIdentity::end()
            } else {
                LexicalIdentity::word(&t.to_string())
            };
            write_occurrence(&mut g, token, &identity, limits).unwrap();
        }
    }
    d
}

fn documents(n: usize) -> Vec<Vec<u32>> {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = |bound: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % bound
    };
    (0..n)
        .map(|_| {
            let length = next(15) as usize;
            // few words, so that the sentence shares several with the clauses
            (0..length)
                .map(|_| [ANN, BEN, CUP, HAS, AND, END, UNKNOWN_ID, HAT][next(8) as usize])
                .collect()
        })
        .collect()
}

pub(super) fn clause_nodes(g: &Graph, clauses: &[Clause]) -> Vec<NodeId> {
    let member = g.types.get(MEMBER).unwrap();
    let nodes = g.nodes_of(crate::state::NodeKind::Clause);
    let of = |c: &Clause| {
        let holds = |&&n: &&NodeId| g.edges(n, member).iter().any(|e| e.dst == c.start());
        *nodes.iter().find(holds).unwrap()
    };
    clauses.iter().map(of).collect()
}

pub(super) fn at(node: NodeId) -> Subject {
    Subject {
        node: Some(node),
        ..Subject::default()
    }
}

#[test]
fn two_shared_word_types_are_sums_over_a_path_from_the_clause_node() {
    let pairs = [
        (Evidence::SharedRarity, rarity()),
        (Evidence::SharedOnce, once()),
    ];
    let types: Vec<_> = pairs.iter().map(|(e, _)| (*e, 1.0)).collect();
    let r = linking(&types);
    let (mut read_documents, mut clauses, mut shared, mut fractions, mut inexact) = (0, 0, 0, 0, 0);
    let mut largest = 0.0_f64;
    for ids in documents(600) {
        let d = in_sentences(&ids, 20);
        let found = r.read(&d.graph()).unwrap();
        if found.clauses.is_empty() {
            continue;
        }
        r.write_selection(&mut d.graph_mut()).unwrap();
        let g = d.graph();
        let features: Vec<&Feature> = pairs.iter().map(|(_, f)| f).collect();
        let paths: Vec<&Path> = features.iter().flat_map(|f| f.paths()).collect();
        let frame = Frame::read(&g, &[FORM], &paths, WIDTH, MOST, None).unwrap();
        for (i, node) in clause_nodes(&g, &found.clauses).into_iter().enumerate() {
            let value = |f: &Feature| match frame.value(f, &at(node)).unwrap() {
                Outcome::Value(x) => x,
                Outcome::Absent => panic!("{ids:?} clause {i}: absent"),
            };
            let (summed, expected) = (value(&pairs[0].1), found.values[i][0]);
            let apart = (summed - expected).abs();
            assert!(
                apart <= ORDER * expected.abs(),
                "{ids:?} clause {i}: {summed} {expected}"
            );
            if expected != 0.0 {
                largest = largest.max(apart / expected.abs());
            }
            inexact += usize::from(summed.to_bits() != expected.to_bits());
            // whole numbers add exactly in any order
            assert_eq!(
                value(&pairs[1].1).to_bits(),
                found.values[i][1].to_bits(),
                "{ids:?} clause {i}"
            );
            shared += usize::from(expected > 0.0);
            fractions += usize::from(expected.fract() != 0.0);
            clauses += 1;
        }
        read_documents += 1;
    }
    // the population exercises what it claims to: clauses that share words, and words several clauses hold
    assert!(
        read_documents > 150 && clauses > 400 && shared > 150 && fractions > 40,
        "{read_documents} {clauses} {shared} {fractions}"
    );
    println!("largest relative difference {largest:e}; {inexact} of {clauses} differ in a bit");
}

/// "ann has cup | and ben has hat . END" and an open "ben has": the first clause shares "has" (held by both), the
/// second "ben" (its own) and "has".
#[test]
fn the_sum_follows_its_edges_and_an_empty_reach_is_zero() {
    let r = linking(&[(Evidence::SharedRarity, 1.0)]);
    let d = in_sentences(&FACTS, 20);
    r.write_selection(&mut d.graph_mut()).unwrap();
    let value = |d: &Document, f: &Feature, clause: usize| {
        let g = d.graph();
        let found = r.read(&g).unwrap();
        let node = clause_nodes(&g, &found.clauses)[clause];
        let paths: Vec<&Path> = f.paths().collect();
        Frame::read(&g, &[FORM], &paths, WIDTH, MOST, None)
            .and_then(|frame| frame.value(f, &at(node)))
    };
    let both = |d: &Document, f: &Feature| [0, 1].map(|c| value(d, f, c).unwrap());
    assert_eq!(
        both(&d, &rarity()),
        [Outcome::Value(0.5), Outcome::Value(1.5)]
    );
    assert_eq!(
        both(&d, &once()),
        [Outcome::Value(0.0), Outcome::Value(1.0)]
    );

    // nothing reached is zero, not absent: a third sentence that shares no word with the clauses
    let apart = [ANN, HAS, CUP, END, HAT];
    let alone = in_sentences(&apart, 20);
    r.write_selection(&mut alone.graph_mut()).unwrap();
    assert_eq!(value(&alone, &rarity(), 0), Ok(Outcome::Value(0.0)));
    // and a relation nothing wrote is refused, not read as nothing
    let unwritten = over_shared(Feature::new(
        Quantity::Count(Reach::Path(Path::new(
            Origin::Subject,
            vec![Step::out("test.unwritten")],
        ))),
        Shape::Identity,
    ));
    assert_eq!(
        value(&alone, &unwritten, 0),
        Err("a declared relation is not on the graph".into())
    );
    // a term that is absent makes the sum absent: one over the nodes a relation with no edge here reaches
    {
        let mut g = d.graph_mut();
        g.types.id("test.other");
    }
    let nothing = Path::new(Origin::Subject, vec![Step::out("test.other")]);
    let absent = over_shared(Feature::new(
        Quantity::Count(Reach::Path(nothing)),
        Shape::Reciprocal,
    ));
    assert_eq!(value(&d, &absent, 1), Ok(Outcome::Absent));

    // the relationship carries it: take the first "has" out of its clause and the second clause alone holds it
    let order = d.graph().token_sequence().unwrap();
    let clause_0 = clause_nodes(&d.graph(), &r.read(&d.graph()).unwrap().clauses)[0];
    let member = d.graph().types.get(MEMBER).unwrap();
    let kept: Vec<_> = (d.graph().edges(clause_0, member).into_iter())
        .filter(|e| e.dst != order[1])
        .collect();
    {
        let mut g = d.graph_mut();
        g.remove_edges(clause_0, member).unwrap();
        for e in &kept {
            g.add_edge(clause_0, member, e.dst, e.weight).unwrap();
        }
        // an edge of another relation between the same nodes is no part of the sum
        let other = g.types.id("test.other");
        g.add_edge(clause_0, other, order[1], 1.0).unwrap();
    }
    let node = |c: usize| {
        let g = d.graph();
        let nodes = g.nodes_of(crate::state::NodeKind::Clause);
        if c == 0 {
            clause_0
        } else {
            *nodes.iter().find(|&&n| n != clause_0).unwrap()
        }
    };
    let moved = |f: &Feature, c: usize| {
        let g = d.graph();
        let paths: Vec<&Path> = f.paths().collect();
        let frame = Frame::read(&g, &[FORM], &paths, WIDTH, MOST, None).unwrap();
        frame.value(f, &at(node(c))).unwrap()
    };
    assert_eq!(
        [0, 1].map(|c| moved(&rarity(), c)),
        [Outcome::Value(0.0), Outcome::Value(2.0)]
    );
    assert_eq!(
        [0, 1].map(|c| moved(&once(), c)),
        [Outcome::Value(0.0), Outcome::Value(2.0)]
    );
}

/// Every walk of a sum spends one bound: exactly enough for all of them passes, and one edge more is refused
/// though each walk alone is within what a path of its own may follow.
#[test]
fn a_sum_spends_one_bound_for_all_its_walks() {
    const PART: &str = "test.part";
    let d = in_sentences(&FACTS, 20);
    let order = d.graph().token_sequence().unwrap();
    let limit = order.len();
    // the first Token has two parts, and each of those has ten: 2 + 20 edges, and two steps may follow 22
    {
        let mut g = d.graph_mut();
        let part = g.types.id(PART);
        for whole in [order[1], order[2]] {
            g.add_edge(order[0], part, whole, 1.0).unwrap();
            for &piece in &order[..10] {
                g.add_edge(whole, part, piece, 1.0).unwrap();
            }
        }
    }
    let parts = || Path::new(Origin::Subject, vec![Step::out(PART)]);
    let count = Feature::new(Quantity::Count(Reach::Path(parts())), Shape::Identity);
    let (over, of) = (parts(), Box::new(count));
    let f = Feature::new(Quantity::Sum { over, of }, Shape::Identity);
    let value = |d: &Document| {
        let g = d.graph();
        let paths: Vec<&Path> = f.paths().collect();
        let frame = Frame::read(&g, &[FORM], &paths, WIDTH, limit, None)?;
        frame.value(&f, &at(order[0]))
    };
    assert_eq!((limit, f.paths().map(Path::size).sum::<usize>()), (11, 2));
    assert_eq!(value(&d), Ok(Outcome::Value(20.0)));
    // an eleventh part of one of them: that walk alone follows 11 edges, which a path of one step may
    {
        let mut g = d.graph_mut();
        let part = g.types.get(PART).unwrap();
        g.add_edge(order[2], part, order[10], 1.0).unwrap();
    }
    let over = crate::state::StateError::Budget("path links");
    assert_eq!(value(&d), Err(ReadError::Graph(over)));
}
