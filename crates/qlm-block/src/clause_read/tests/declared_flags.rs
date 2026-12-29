//! The read's two word tables on the graph, and the shared-word types that need them as declarations: with the
//! sets written as edges from the Form nodes, a path asks whether a Form links or is common, and the equality
//! with the read's own arithmetic no longer needs every word to link. The declarations are supplied; the clause
//! read does not use them, and still reads its tables itself.
use super::declared_shared::{at, clause_nodes, holders, in_sentences, within, MOST, ORDER};
use super::*;
use crate::declared::{Feature, Frame, Origin, Outcome, Path, Quantity, Reach, Shape, Step, When};
use crate::lexical::FORM;
use crate::sections::clauses::{COMMON as COMMON_ARRAY, LINKS as LINKS_ARRAY};
use crate::state::sequence::IN_SENTENCE;
use crate::state::{Mode, NodeKind};
use std::collections::BTreeSet;

fn in_set(relation: &str) -> Vec<Step> {
    vec![Step::out(relation)]
}

/// The linking forms the Clause node holds a use of that the open sentence also uses.
fn shared_links() -> Path {
    let sentence = Path::new(Origin::Open, vec![Step::back(IN_SENTENCE)]);
    Path::new(Origin::Subject, vec![Step::out(MEMBER), Step::out(FORM)])
        .keeping(vec![Step::back(FORM)], When::Meets, sentence)
        .keeping_where(in_set(LINKS), When::Meets)
}

/// The linking forms of the open sentence that some clause holds a use of.
fn sentence_links() -> Path {
    Path::new(Origin::Open, vec![Step::back(IN_SENTENCE), Step::out(FORM)])
        .keeping_where(in_set(LINKS), When::Meets)
        .keeping_where(vec![Step::back(FORM), Step::back(MEMBER)], When::Meets)
}

fn sum(over: Path, of: Feature) -> Feature {
    let of = Box::new(of);
    Feature::new(Quantity::Sum { over, of }, Shape::Identity)
}

fn count(path: Path, shape: Shape) -> Feature {
    Feature::new(Quantity::Count(Reach::Path(path)), shape)
}

/// Each type and its declaration, in the order of [`TYPES`].
fn declared() -> [Feature; 4] {
    let uncommon = shared_links().keeping_where(in_set(COMMON), When::Misses);
    let share = Quantity::Product(
        Box::new(count(shared_links(), Shape::Identity)),
        Box::new(count(sentence_links(), Shape::Reciprocal)),
    );
    [
        sum(shared_links(), holders(Shape::Reciprocal)),
        sum(
            shared_links(),
            holders(Shape::Within { lo: 1, hi: Some(1) }),
        ),
        sum(uncommon, holders(Shape::Reciprocal)),
        Feature::new(share, Shape::Identity),
    ]
}

const TYPES: [Evidence; 4] = [
    Evidence::SharedRarity,
    Evidence::SharedOnce,
    Evidence::SharedUncommon,
    Evidence::SharedShare,
];

fn reader() -> ClauseRead {
    let types: Vec<_> = TYPES.iter().map(|e| (*e, 1.0)).collect();
    read(&types, 1.0)
}

/// Documents over every word of the vocabulary: the full stop links nothing and "has" is common.
fn documents(n: usize) -> Vec<Vec<u32>> {
    let mut state = 0x853c_49e6_748f_ea9b_u64;
    let mut next = |bound: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % bound
    };
    let words = [ANN, BEN, CUP, HAS, AND, END, STOP, HAT, HAS, STOP];
    (0..n)
        .map(|_| {
            let length = next(15) as usize;
            (0..length)
                .map(|_| words[next(words.len() as u64) as usize])
                .collect()
        })
        .collect()
}

fn frame<'g>(g: &'g Graph, features: &[Feature]) -> Result<Frame<'g>, ReadError> {
    let paths: Vec<&Path> = features.iter().flat_map(|f| f.paths()).collect();
    Frame::read(g, &[FORM], &paths, WIDTH, MOST, None)
}

/// The Forms with an edge to the word set of `array`, by their word.
fn listed(g: &Graph, r: &ClauseRead, relation: &str, array: &str) -> BTreeSet<u32> {
    let set = word_set(g, array).unwrap();
    let rel = g.types.get(relation).unwrap();
    let forms = g.incoming(set, rel);
    forms.iter().map(|&f| r.rows.row(g, f).unwrap()).collect()
}

#[test]
fn each_word_table_is_one_supplied_node_with_an_edge_from_every_form_in_it() {
    let r = reader();
    let d = in_sentences(&FACTS, 20);
    assert!(d.graph().nodes_of(NodeKind::Collection).is_empty());
    r.write_selection(&mut d.graph_mut()).unwrap();
    {
        let g = d.graph();
        // two nodes, each saying which checkpoint array it is
        let sets = g.nodes_of(NodeKind::Collection);
        assert_eq!(sets.len(), 2);
        for (set, array) in sets.iter().zip([LINKS_ARRAY, COMMON_ARRAY]) {
            let p = g.provenance(*set).unwrap();
            assert_eq!((p.mode, p.op.as_str()), (Mode::Supplied, array));
            assert_eq!(word_set(&g, array), Some(*set));
        }
        // the full stop links nothing; "has" alone is common
        let links = [ANN, BEN, CUP, HAT, HAS, AND];
        assert_eq!(listed(&g, &r, LINKS, LINKS_ARRAY), BTreeSet::from(links));
        assert_eq!(listed(&g, &r, COMMON, COMMON_ARRAY), BTreeSet::from([HAS]));
        // derived: a replay writes them again
        for name in [LINKS, COMMON] {
            assert!(crate::cycle::Operator::derived_types(&r).contains(&name.to_string()));
        }
    }
    // a word the document did not have yet is in no set until the read after it; nothing is written twice
    let (nodes, edges) = (d.graph().len(), |g: &Graph| {
        let set = word_set(g, LINKS_ARRAY).unwrap();
        g.incoming(set, g.types.get(LINKS).unwrap()).len()
    });
    assert_eq!(edges(&d.graph()), 6);
    let mut d = d;
    d.push(ANN).unwrap();
    r.write_selection(&mut d.graph_mut()).unwrap();
    assert_eq!(edges(&d.graph()), 6);
    assert_eq!(d.graph().nodes_of(NodeKind::Collection).len(), 2);
    assert!(d.graph().len() > nodes);
}

#[test]
fn the_shared_word_types_are_declarations_over_the_word_sets() {
    let (r, features) = (reader(), declared());
    let (mut clauses, mut unlinked, mut common, mut no_link, mut shares) = (0, 0, 0, 0, 0);
    let mut largest = 0.0_f64;
    for ids in documents(700) {
        let d = in_sentences(&ids, 24);
        let found = r.read(&d.graph()).unwrap();
        if found.clauses.is_empty() {
            continue;
        }
        r.write_selection(&mut d.graph_mut()).unwrap();
        let g = d.graph();
        let frame = frame(&g, &features).unwrap();
        for (i, node) in clause_nodes(&g, &found.clauses).into_iter().enumerate() {
            let value = |k: usize| frame.value(&features[k], &at(node)).unwrap();
            let expected = &found.values[i];
            // whole numbers add exactly in any order
            assert_eq!(value(1), Outcome::Value(expected[1]), "{ids:?} clause {i}");
            for k in [0, 2] {
                let Outcome::Value(got) = value(k) else {
                    panic!("{ids:?} clause {i} {:?}: absent", TYPES[k]);
                };
                let apart = (got - expected[k]).abs();
                assert!(
                    apart <= ORDER * expected[k].abs(),
                    "{ids:?} clause {i} {:?}",
                    TYPES[k]
                );
                if expected[k] != 0.0 {
                    largest = largest.max(apart / expected[k].abs());
                }
            }
            // the share: with no linking word shared at all the read divides by one and gives 0, and the
            // declaration, one over a count of zero, is absent. Otherwise n times 1/m against n/m
            match (value(3), found.shared.is_empty()) {
                (Outcome::Absent, true) => {
                    assert_eq!(expected[3], 0.0);
                    no_link += 1;
                }
                (Outcome::Value(got), false) => {
                    let apart = (got - expected[3]).abs();
                    assert!(
                        apart <= f64::EPSILON * expected[3].abs(),
                        "{ids:?} clause {i}"
                    );
                    shares += usize::from(expected[3] > 0.0);
                }
                other => panic!("{ids:?} clause {i}: {other:?}"),
            }
            common += usize::from(expected[2] != expected[0]);
            clauses += 1;
        }
        // the full stop is shared by the sentence and a clause, and counts for nothing
        let stops = |tokens: &[NodeId]| tokens.iter().any(|&t| g.token(t) == Some(i64::from(STOP)));
        let here: Vec<NodeId> = (g.token_sequence().unwrap().into_iter().rev())
            .take_while(|&t| g.token(t) != Some(i64::from(END)))
            .collect();
        unlinked += usize::from(stops(&here) && found.clauses.iter().any(|c| stops(&c.tokens)));
    }
    // the population exercises what it claims to
    assert!(
        clauses > 400 && unlinked > 30 && common > 40 && no_link > 60 && shares > 150,
        "{clauses} {unlinked} {common} {no_link} {shares}"
    );
    println!(
        "largest relative difference {largest:e} over {clauses} clauses; {no_link} absent shares"
    );
}

/// The declaration reads the edge and the read reads its table: taking one Form out of the linking set moves the
/// declared values and leaves the read's own where they were.
#[test]
fn removing_a_form_from_a_word_set_moves_the_declared_values_only() {
    let (r, features) = (reader(), declared());
    let d = in_sentences(&FACTS, 20);
    // before the read has written, the sets are not on the graph: refused, never read as empty
    let unread = frame(&d.graph(), &features).map(|_| ());
    assert_eq!(
        unread,
        Err("a declared relation is not on the graph".into())
    );
    r.write_selection(&mut d.graph_mut()).unwrap();
    let values = |d: &Document| {
        let g = d.graph();
        let found = r.read(&g).unwrap();
        let frame = frame(&g, &features).unwrap();
        let nodes = clause_nodes(&g, &found.clauses);
        let one = |n: &NodeId| {
            features
                .each_ref()
                .map(|f| frame.value(f, &at(*n)).unwrap())
        };
        (nodes.iter().map(one).collect::<Vec<_>>(), found.values)
    };
    let v = Outcome::Value;
    // "ann has cup | and ben has hat ." and an open "ben has": "has" is common and both clauses hold it
    let (before, read_before) = values(&d);
    assert_eq!(before[0], [v(0.5), v(0.0), v(0.0), v(0.5)]);
    assert_eq!(before[1], [v(1.5), v(1.0), v(1.0), v(1.0)]);
    assert_eq!(
        read_before,
        [vec![0.5, 0.0, 0.0, 0.5], vec![1.5, 1.0, 1.0, 1.0]]
    );
    // "ben" no longer links
    let ben = d.graph().token_sequence().unwrap()[4];
    let form = d.graph().token_form(ben, FORM).unwrap().unwrap();
    {
        let mut g = d.graph_mut();
        let links = g.types.get(LINKS).unwrap();
        g.remove_edges(form, links).unwrap();
        // an edge of another relation to the same set is no part of any declaration
        let (other, set) = (g.types.id("test.other"), word_set(&g, LINKS_ARRAY).unwrap());
        g.add_edge(form, other, set, 1.0).unwrap();
    }
    let (after, read_after) = values(&d);
    assert_eq!(after[0], [v(0.5), v(0.0), v(0.0), v(1.0)]);
    assert_eq!(after[1], [v(0.5), v(0.0), v(0.0), v(1.0)]);
    assert_eq!(read_after, read_before);
    // and it is common now: nothing uncommon is left, and the rest stays
    {
        let mut g = d.graph_mut();
        let (links, common) = (g.types.get(LINKS).unwrap(), g.types.get(COMMON).unwrap());
        let (to_links, to_common) = (
            word_set(&g, LINKS_ARRAY).unwrap(),
            word_set(&g, COMMON_ARRAY).unwrap(),
        );
        g.add_edge(form, links, to_links, 1.0).unwrap();
        g.add_edge(form, common, to_common, 1.0).unwrap();
    }
    let (again, _) = values(&d);
    assert_eq!(again[1], [v(1.5), v(1.0), v(0.0), v(1.0)]);
}

/// The word sets are two nodes for a session however many reads it makes, and for each Form at most one edge to
/// each. They are written with the clauses in one list, so a read that is refused writes none of it.
#[test]
fn the_word_sets_are_two_nodes_and_an_edge_a_form_or_nothing() {
    let r = reader();
    // a read at every word start of a document that uses every word
    let ids = [
        ANN, HAS, CUP, STOP, END, AND, BEN, HAS, HAT, STOP, END, BEN, HAS, CUP,
    ];
    let mut d = in_sentences(&[], 20);
    for (i, t) in ids.into_iter().enumerate() {
        d.push(t).unwrap();
        {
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
        if t == END {
            d.begin_sentence().unwrap();
        }
        r.write_selection(&mut d.graph_mut()).unwrap();
        let g = d.graph();
        assert_eq!(g.nodes_of(NodeKind::Collection).len(), 2, "after Token {i}");
        for relation in [LINKS, COMMON] {
            let rel = g.types.get(relation).unwrap();
            let forms = g.nodes_of(NodeKind::Form);
            assert!(forms.iter().all(|&f| g.edges(f, rel).len() <= 1));
        }
    }
    assert_eq!(listed(&d.graph(), &r, LINKS, LINKS_ARRAY).len(), 6);
    // a refused read: the clause weights underflow after the sets' writes were listed
    let refused = in_sentences(&FACTS, 20);
    let writer = read(&[(Evidence::SharedOnce, 2000.)], 0.5);
    let before = refused.graph().mutation_revision();
    assert_eq!(
        writer.write_selection(&mut refused.graph_mut()),
        Err(ReadError::InvalidSelectionWeight)
    );
    assert_eq!(refused.graph().mutation_revision(), before);
    assert!(refused.graph().nodes_of(NodeKind::Collection).is_empty());
    assert!(refused.graph().types.get(LINKS).is_none());
}

/// The two set nodes are charged to the graph's node allowance with the Clause nodes, and their edges to its edge
/// allowance: a read one short of either is refused and writes nothing.
#[test]
fn a_read_one_node_or_one_edge_short_writes_nothing() {
    let r = reader();
    // the document's own nodes take 10; the read adds two Clause nodes and the two sets
    const NODES: usize = 14;
    // the second clause holds five Tokens
    const EDGES: usize = 5;
    let exact = within(&FACTS, NODES, EDGES);
    assert_eq!(r.write_selection(&mut exact.graph_mut()), Ok(true));
    assert_eq!(exact.graph().nodes_of(NodeKind::Collection).len(), 2);
    for (short, budget) in [
        (within(&FACTS, NODES - 1, EDGES), "max_nodes"),
        // room for the clauses alone is not room for the read
        (within(&FACTS, NODES - 2, EDGES), "max_nodes"),
        (within(&FACTS, NODES, EDGES - 1), "max_edges"),
    ] {
        let before = short.graph().mutation_revision();
        let refused = r.write_selection(&mut short.graph_mut());
        let Err(ReadError::Write(refusal)) = refused else {
            panic!("{budget}: {refused:?}");
        };
        assert!(format!("{refusal:?}").contains(budget), "{refusal:?}");
        let g = short.graph();
        assert_eq!(g.mutation_revision(), before);
        assert!(g.nodes_of(NodeKind::Collection).is_empty());
        assert!(g.nodes_of(NodeKind::Clause).is_empty());
        assert!(g.types.get(LINKS).is_none() && g.types.get(LISTED).is_none());
    }
}

/// A Form is looked up in the tables once, when the read first sees it, and marked. An edit of its edges is
/// not written over by a later read, whether the word comes again or not; and a read looks only at the Tokens
/// since the one before it, so the sets cost what is new and not the length of the document.
#[test]
fn a_form_is_listed_once_and_an_edit_of_its_edges_stays() {
    let r = reader();
    let mut d = in_sentences(&FACTS, 20);
    // the first read looks at every Token
    assert_eq!(r.unlisted(&d.graph()).unwrap().len(), FACTS.len());
    r.write_selection(&mut d.graph_mut()).unwrap();
    let token = d.graph().token_sequence().unwrap()[4];
    let ben = d.graph().token_form(token, FORM).unwrap().unwrap();
    {
        let g = d.graph();
        let mark = g.types.get(LISTED).unwrap();
        let forms = g.nodes_of(NodeKind::Form);
        assert!(forms.iter().all(|&f| g.attr(f, mark).is_some()));
    }
    // "ben" is taken out of the linking set and "cup" is put in the common one
    let cup = d.graph().token_sequence().unwrap()[2];
    let cup = d.graph().token_form(cup, FORM).unwrap().unwrap();
    {
        let mut g = d.graph_mut();
        let (links, common) = (g.types.get(LINKS).unwrap(), g.types.get(COMMON).unwrap());
        g.remove_edges(ben, links).unwrap();
        let set = word_set(&g, COMMON_ARRAY).unwrap();
        g.add_edge(cup, common, set, 1.0).unwrap();
    }
    let mut looked = 0;
    for t in [CUP, STOP, END, BEN, HAS] {
        d.push(t).unwrap();
        {
            let mut g = d.graph_mut();
            let token = g.current().unwrap();
            let limits = FormLimits::for_document(FACTS.len() + 5, 16);
            let identity = match t {
                END => LexicalIdentity::end(),
                _ => LexicalIdentity::word(&t.to_string()),
            };
            write_occurrence(&mut g, token, &identity, limits).unwrap();
        }
        if t == END {
            d.begin_sentence().unwrap();
        }
        looked += r.unlisted(&d.graph()).unwrap().len();
        assert_eq!(r.write_selection(&mut d.graph_mut()), Ok(true));
    }
    // one Token a read, not the document
    assert_eq!(looked, 5);
    let g = d.graph();
    assert!(g.edges(ben, g.types.get(LINKS).unwrap()).is_empty());
    assert_eq!(g.edges(cup, g.types.get(COMMON).unwrap()).len(), 1);
    assert_eq!(listed(&g, &r, LINKS, LINKS_ARRAY).len(), 5);
    assert_eq!(
        listed(&g, &r, COMMON, COMMON_ARRAY),
        BTreeSet::from([CUP, HAS])
    );
}

/// A Form edit makes the pending read stale, and may have made a Form at any Token: the stale read looks at every
/// Token again, so a Form made at an early Token is listed. (A read that looked only at the Tokens since the read
/// before it would never see that Form unless its word came again.)
#[test]
fn a_stale_read_lists_a_form_an_edit_made_at_an_early_token() {
    let r = reader();
    // no "hat" yet
    let ids = [ANN, HAS, CUP, AND, BEN, HAS, CUP, STOP, END, BEN, HAS];
    let d = in_sentences(&ids, 20);
    r.write_selection(&mut d.graph_mut()).unwrap();
    let early = d.graph().token_sequence().unwrap()[6];
    {
        let mut g = d.graph_mut();
        link_form(&mut g, early, false).unwrap();
        let limits = FormLimits::for_document(ids.len(), 16);
        write_occurrence(
            &mut g,
            early,
            &LexicalIdentity::word(&HAT.to_string()),
            limits,
        )
        .unwrap();
    }
    assert_eq!(r.unlisted(&d.graph()).unwrap().len(), ids.len());
    assert_eq!(r.write_selection(&mut d.graph_mut()), Ok(true));
    let g = d.graph();
    let hat = g.token_form(early, FORM).unwrap().unwrap();
    assert!(g.attr(hat, g.types.get(LISTED).unwrap()).is_some());
    assert_eq!(g.edges(hat, g.types.get(LINKS).unwrap()).len(), 1);
    assert!(listed(&g, &r, LINKS, LINKS_ARRAY).contains(&HAT));
}

/// The read names its relations after a write it cannot undo, so it asks for room first: with no type id left
/// it is refused before anything is written, and does not fail after the write.
#[test]
fn a_read_with_no_type_id_left_is_refused_before_it_writes() {
    let r = reader();
    let d = in_sentences(&FACTS, 20);
    {
        let mut g = d.graph_mut();
        let mut i = 0;
        while g.types.try_id(&format!("test.filler.{i}")).is_some() {
            i += 1;
        }
    }
    let before = d.graph().mutation_revision();
    let refused = r.write_selection(&mut d.graph_mut());
    assert_eq!(
        refused,
        Err(ReadError::Graph(StateError::Budget("type names")))
    );
    let g = d.graph();
    assert_eq!(g.mutation_revision(), before);
    assert!(g.nodes_of(NodeKind::Collection).is_empty());
    assert!(g.nodes_of(NodeKind::Clause).is_empty());
}
