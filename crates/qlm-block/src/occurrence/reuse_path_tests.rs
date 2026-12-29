//! Declared features that follow paths: relations in order, each named by the declaration with the way it is
//! followed, read from the graph by one walker. Every declaration and weight here is supplied by hand; nothing is
//! fitted or acquired.
use super::tests::{base, bits, document, gated, WIDTH};
use super::*;
use crate::declared::{
    Declarations, Measure, Origin, Pick, Quantity, Reach, Shape, Step, Undeclarable, When,
};
use crate::lexical::FORM;
use crate::state::sequence::PRECEDES;

type Walk = crate::declared::Path;

/// A relation the engine has no name for, and one no feature names.
const PART: &str = "test.part";
const OTHER: &str = "test.other";
/// The document: three words, six Tokens.
const WORDS: [u32; 6] = [1, 0, 2, 1, 0, 1];
/// In a layout, a Token that belongs to nothing.
const NONE: usize = 3;
/// A path that follows more edges than it may.
const OVER: crate::state::StateError = crate::state::StateError::Budget("path links");

fn part() -> Vec<Step> {
    vec![Step::out(PART)]
}

/// A candidate's uses, and what they belong to.
fn uses() -> Walk {
    Walk::new(Origin::Subject, vec![Step::back(FORM)])
}

fn parts_of_uses() -> Walk {
    Walk::new(Origin::Subject, vec![Step::back(FORM), Step::out(PART)])
}

/// A candidate's uses that belong to something the latest Token belongs to.
fn together() -> Walk {
    uses().keeping(part(), When::Meets, Walk::new(Origin::Latest, part()))
}

/// From an occurrence: what the Tokens after it belong to, apart from what it belongs to itself.
fn parts_after() -> Walk {
    let later = vec![Step::out(PRECEDES).any(), Step::out(PART)];
    Walk::new(Origin::Picked, later).keeping(
        vec![],
        When::Misses,
        Walk::new(Origin::Picked, part()),
    )
}

/// The Tokens that belong to what the latest Token belongs to.
fn with_latest() -> Walk {
    Walk::new(Origin::Latest, vec![Step::out(PART), Step::back(PART)])
}

fn count(path: Walk) -> Quantity {
    Quantity::Count(Reach::Path(path))
}

fn at_latest_use(path: Walk) -> Quantity {
    Quantity::Measure {
        reach: Reach::Uses {
            relation: FORM.into(),
        },
        pick: Pick::Latest,
        measure: Measure::Reached { path },
    }
}

/// The four features, in the order their values are checked.
fn features() -> Vec<(&'static str, Quantity)> {
    vec![
        ("together", count(together())),
        ("parts", count(parts_of_uses())),
        ("parts_after", at_latest_use(parts_after())),
        ("with_latest", count(with_latest())),
    ]
}

fn declaring() -> Reuse {
    let mut r = gated(&[(Input::NativeOdds, 1.0)], &[(Path::Uses2, 0.5)]);
    r.version = VERSION_DECLARED;
    let one = |(name, of): (&str, Quantity)| Weighted {
        evidence: Named {
            name: name.into(),
            feature: Feature::new(of, Shape::Identity),
        },
        scale: 1.0,
        weight: 0.25,
    };
    r.declared = Some(Declarations {
        gate: vec![],
        paths: features().into_iter().map(one).collect(),
    });
    r.check(WIDTH).unwrap();
    r
}

/// The document with each Token made a part of the node its place names in `parts` (three nodes, chosen among the
/// document's forms: the target of such an edge is any node; [`NONE`] or no entry: of nothing), and `extra`
/// edges written from a place to such a node.
fn grouped(parts: &[usize], extra: &[(&str, usize, usize)]) -> crate::compose::Document {
    let d = document(&WORDS);
    let found = gated(&[(Input::NativeOdds, 1.0)], &[(Path::Uses2, 0.5)]);
    let found = found.read(&d.graph(), &base()).unwrap();
    let nodes: Vec<NodeId> = found.candidates.iter().map(|c| c.form).collect();
    {
        let mut g = d.graph_mut();
        let tokens = g.token_nodes().to_vec();
        let (part, _) = (g.types.id(PART), g.types.id(OTHER));
        // each edge weighs something else: a path reaches nodes whatever the edges weigh
        for (place, (&token, &p)) in tokens.iter().zip(parts).enumerate() {
            if let Some(&node) = nodes.get(p) {
                g.add_edge(token, part, node, 0.5 + place as f64).unwrap();
            }
        }
        for &(name, place, p) in extra {
            let rel = g.types.id(name);
            g.add_edge(tokens[place], rel, nodes[p], 1.0).unwrap();
        }
    }
    d
}

/// Each candidate's four declared values, by word.
fn values(r: &Reuse, d: &crate::compose::Document) -> Vec<(u32, Vec<f64>)> {
    let found = r.read(&d.graph(), &base()).unwrap();
    let own = |c: &Candidate| (c.word, c.values[r.paths.len()..].to_vec());
    found.candidates.iter().map(own).collect()
}

#[test]
fn a_path_is_read_by_its_relations_in_order() {
    let r = declaring();
    // places 0 to 2 are parts of one node and 3 to 5 of another: the latest Token's is the second
    let d = grouped(&[0, 0, 0, 1, 1, 1], &[]);
    assert_eq!(
        values(&r, &d),
        vec![
            // word 0 at places 1 and 4: one use with the latest Token, two nodes, none after its latest use
            (0, vec![1.0, 2.0, 0.0, 3.0]),
            // word 1 at places 0, 3 and 5
            (1, vec![2.0, 2.0, 0.0, 3.0]),
            // word 2 at place 2 only: not with the latest Token, and one other node follows it
            (2, vec![0.0, 1.0, 1.0, 3.0]),
        ]
    );
    // a Token that is part of nothing reaches nothing: absence, not an error
    let d = grouped(&[0, 0, 0, 1, 1], &[]);
    let alone = values(&r, &d);
    assert_eq!(alone[1], (1, vec![0.0, 2.0, 0.0, 0.0]));
    assert_eq!(alone[0], (0, vec![0.0, 2.0, 0.0, 0.0]));
}

/// The four paths against the same quantities counted directly from the layout, with no graph and no walker, for
/// every way of making each Token a part of one of two nodes or of nothing.
#[test]
fn the_paths_equal_a_direct_count_on_every_layout() {
    let r = declaring();
    let choices = [0, 1, NONE];
    for layout in 0..choices.len().pow(WORDS.len() as u32) {
        let parts: Vec<usize> = (0..WORDS.len())
            .map(|i| choices[layout / choices.len().pow(i as u32) % choices.len()])
            .collect();
        let of = |i: usize| Some(parts[i]).filter(|&p| p != NONE);
        let latest = of(WORDS.len() - 1);
        let with = |i: &usize| latest.is_some() && of(*i) == latest;
        let direct = |word: u32| {
            let used: Vec<usize> = (0..WORDS.len()).filter(|&i| WORDS[i] == word).collect();
            let distinct = |places: &mut dyn Iterator<Item = usize>| {
                let mut nodes: Vec<usize> = places.filter_map(of).collect();
                nodes.sort_unstable();
                nodes.dedup();
                nodes
            };
            let last = *used.last().unwrap();
            let after = distinct(&mut (last + 1..WORDS.len()));
            vec![
                used.iter().filter(|i| with(i)).count() as f64,
                distinct(&mut used.iter().copied()).len() as f64,
                after.iter().filter(|&&n| Some(n) != of(last)).count() as f64,
                (0..WORDS.len()).filter(with).count() as f64,
            ]
        };
        let expected: Vec<_> = (0..3).map(|w| (w, direct(w))).collect();
        assert_eq!(values(&r, &grouped(&parts, &[])), expected, "{parts:?}");
    }
}

/// The relationship carries it: the same Tokens, with one edge pointed elsewhere.
#[test]
fn moving_one_edge_moves_the_features_and_an_unrelated_edge_does_not() {
    let r = declaring();
    let before = grouped(&[0, 0, 0, 1, 1, 1], &[]);
    // the latest Token is now part of a third node: nothing else is
    let after = grouped(&[0, 0, 0, 1, 1, 2], &[]);
    assert_eq!(
        values(&r, &after),
        vec![
            (0, vec![0.0, 2.0, 1.0, 1.0]),
            (1, vec![1.0, 3.0, 0.0, 1.0]),
            (2, vec![0.0, 1.0, 2.0, 1.0]),
        ]
    );
    let row = |d: &crate::compose::Document| r.predict(&d.graph(), &base()).unwrap();
    assert_ne!(bits(&row(&before)), bits(&row(&after)));
    // an edge of a relation no feature names changes no bit
    let control = grouped(&[0, 0, 0, 1, 1, 1], &[(OTHER, 5, 2), (OTHER, 0, 1)]);
    assert_eq!(bits(&row(&before)), bits(&row(&control)));
    // and the policy without the declarations does not see the edges at all
    let mut plain = r.clone();
    (plain.version, plain.declared) = (VERSION, None);
    let plain_row = |d: &crate::compose::Document| plain.predict(&d.graph(), &base()).unwrap();
    assert_eq!(bits(&plain_row(&before)), bits(&plain_row(&after)));
}

/// The same relations in another order, or one of them followed the other way, are other facts.
#[test]
fn the_order_and_the_way_of_the_steps_are_part_of_the_declaration() {
    let mut r = declaring();
    let d = grouped(&[0, 0, 0, 1, 1, 1], &[]);
    let declared = r.declared.as_mut().unwrap();
    let set = |w: &mut Weighted<Named>, path: Walk| w.evidence.feature.of = count(path);
    // the candidate's own parts (no Form is a part of anything here) and what the candidate is a use of
    let swapped = Walk::new(Origin::Subject, vec![Step::out(PART), Step::back(FORM)]);
    set(&mut declared.paths[0], swapped);
    let outward = Walk::new(Origin::Subject, vec![Step::out(FORM)]);
    set(&mut declared.paths[1], outward);
    // every Token before the latest, and none after it
    let earlier = Walk::new(Origin::Latest, vec![Step::back(PRECEDES).any()]);
    set(&mut declared.paths[2], earlier);
    let later = Walk::new(Origin::Latest, vec![Step::out(PRECEDES).any()]);
    set(&mut declared.paths[3], later);
    r.check(WIDTH).unwrap();
    for (_, found) in values(&r, &d) {
        assert_eq!(found, vec![0.0, 0.0, 5.0, 0.0]);
    }
}

/// A test is part of what a path is, and its steps are walked back from what the other path reaches in their own
/// order reversed.
#[test]
fn a_test_is_part_of_the_path_and_its_steps_are_in_order() {
    let mut r = declaring();
    let d = grouped(&[0, 0, 0, 1, 1, 1], &[]);
    let declared = r.declared.as_mut().unwrap();
    let set = |w: &mut Weighted<Named>, path: Walk| w.evidence.feature.of = count(path);
    // two paths that are the same for every candidate and differ only in their test: the three Tokens with the
    // latest one, and those of them that are uses of what it is a use of (places 3 and 5)
    let same_form = Walk::new(Origin::Latest, vec![Step::out(FORM)]);
    set(&mut declared.paths[0], with_latest());
    let tested = with_latest().keeping(vec![Step::out(FORM)], When::Meets, same_form.clone());
    set(&mut declared.paths[1], tested);
    set(
        &mut declared.paths[2],
        with_latest().keeping(vec![Step::out(FORM)], When::Misses, same_form),
    );
    // a test of two steps: a candidate's uses whose next Token is with the latest one (places 2, 3 and 4)
    let next_part = vec![Step::out(PRECEDES), Step::out(PART)];
    set(
        &mut declared.paths[3],
        uses().keeping(next_part, When::Meets, Walk::new(Origin::Latest, part())),
    );
    r.check(WIDTH).unwrap();
    for (_, found) in values(&r, &d) {
        assert_eq!(found, vec![3.0, 2.0, 1.0, 1.0]);
    }
}

#[test]
fn a_path_that_cannot_be_read_is_refused() {
    let r = declaring();
    // the relation was never written
    let unwritten = document(&WORDS);
    assert_eq!(
        r.predict(&unwritten.graph(), &base()),
        Err("a declared relation is not on the graph".into())
    );
    // before any Token there is nothing a name could link, so the same policy reads an empty document
    let empty = document(&[]);
    assert!(r.predict(&empty.graph(), &base()).is_ok());
    // a Token with two targets is a part of both (rule 3): the one use of word 2 now reaches two nodes
    let twice = grouped(&[0, 0, 0, 1, 1, 1], &[(PART, 2, 2)]);
    assert_eq!(values(&r, &twice)[2], (2, vec![0.0, 2.0, 1.0, 3.0]));
    // a path may follow one edge for each Token at each of its steps, and no more: with every Token a part of
    // two nodes, the way back from the latest Token's two nodes is twelve edges after the two that reached them
    let mut tight = r.clone();
    tight.max_tokens = WORDS.len();
    let all: Vec<_> = (0..WORDS.len()).map(|i| (PART, i, 1)).collect();
    let doubled = grouped(&[0; 6], &all);
    assert_eq!(
        tight.predict(&doubled.graph(), &base()),
        Err(ReadError::Graph(OVER))
    );
    assert!(r.predict(&doubled.graph(), &base()).is_ok());
    // an occurrence is picked among Tokens of the document only
    let mut picking = r.clone();
    picking.declared.as_mut().unwrap().paths[0]
        .evidence
        .feature
        .of = Quantity::Measure {
        reach: Reach::Path(parts_of_uses()),
        pick: Pick::Latest,
        measure: Measure::Steps,
    };
    assert_eq!(
        picking.predict(&grouped(&[0, 0, 0, 1, 1, 1], &[]).graph(), &base()),
        Err("an occurrence is picked among nodes that are not Tokens of the document".into())
    );
}

/// A path and its test spend one bound: the path within it alone, the two together over it.
#[test]
fn a_path_and_its_test_spend_one_bound() {
    let d = document(&WORDS);
    {
        // every Token is a part of the first five Tokens
        let mut g = d.graph_mut();
        let tokens = g.token_nodes().to_vec();
        let (part, _) = (g.types.id(PART), g.types.id(OTHER));
        for &token in &tokens {
            for &whole in &tokens[..5] {
                g.add_edge(token, part, whole, 1.0).unwrap();
            }
        }
    }
    let reading = |other: &str| {
        let later = vec![Step::out(PRECEDES).any(), Step::out(PART)];
        let own = Walk::new(Origin::Picked, vec![Step::out(other)]);
        let path = Walk::new(Origin::Picked, later).keeping(vec![], When::Misses, own);
        let mut r = declaring();
        let declared = r.declared.as_mut().unwrap();
        declared.paths.truncate(1);
        declared.paths[0].evidence.feature.of = at_latest_use(path);
        r.max_tokens = WORDS.len();
        r.check(WIDTH).unwrap();
        r.read(&d.graph(), &base()).map(|found| {
            let word_2 = found.candidates.iter().find(|c| c.word == 2).unwrap();
            word_2.values[r.paths.len()]
        })
    };
    // three steps in all, so 18 edges for six Tokens. From word 2's one use the path follows three edges to the
    // later Tokens and five from each of them: 18. A test whose other path follows no edge leaves that exact
    assert_eq!(reading(OTHER), Ok(5.0));
    // and one that follows the use's own five parts does not
    assert_eq!(reading(PART), Err(ReadError::Graph(OVER)));
}

/// A reached node must pass every test of its path: all of them, whichever comes first. A test with no other
/// path asks whether its steps reach anything.
#[test]
fn every_test_of_a_path_must_pass() {
    let mut r = declaring();
    // every Token is with the latest one; places 3 and 4 have an edge of another relation
    let d = grouped(&[0; 6], &[(OTHER, 3, 0), (OTHER, 4, 1)]);
    let same_form = || Walk::new(Origin::Latest, vec![Step::out(FORM)]);
    // the uses of what the latest Token is a use of: places 0, 3 and 5
    let of_form = |path: Walk| path.keeping(vec![Step::out(FORM)], When::Meets, same_form());
    let other = |path: Walk, when| path.keeping_where(vec![Step::out(OTHER)], when);
    let declared = r.declared.as_mut().unwrap();
    let paths = [
        other(of_form(with_latest()), When::Meets),
        of_form(other(with_latest(), When::Meets)),
        other(with_latest(), When::Misses),
        other(of_form(with_latest()), When::Misses),
    ];
    for (slot, path) in declared.paths.iter_mut().zip(paths) {
        slot.evidence.feature.of = count(path);
    }
    r.check(WIDTH).unwrap();
    // place 3 alone passes both; four places have no such edge, and two of those are uses of the form
    for (_, found) in values(&r, &d) {
        assert_eq!(found, vec![1.0, 1.0, 4.0, 2.0]);
    }
    // a relation nothing wrote is refused, never read as reaching nothing
    let declared = r.declared.as_mut().unwrap();
    let unwritten = with_latest().keeping_where(vec![Step::out("test.unwritten")], When::Misses);
    declared.paths[0].evidence.feature.of = count(unwritten);
    assert_eq!(
        r.predict(&d.graph(), &base()),
        Err("a declared relation is not on the graph".into())
    );
}

/// A path's tests are charged with it: two tests cost their steps, and all of it is one bound.
#[test]
fn the_tests_of_a_path_spend_its_bound() {
    const OWN: &str = "test.own";
    let d = document(&WORDS);
    {
        // every Token is a part of the first five Tokens, and each of those has one edge of another relation
        let mut g = d.graph_mut();
        let tokens = g.token_nodes().to_vec();
        let (part, other, own) = (g.types.id(PART), g.types.id(OTHER), g.types.id(OWN));
        for &token in &tokens {
            for &whole in &tokens[..5] {
                g.add_edge(token, part, whole, 1.0).unwrap();
            }
        }
        for &whole in &tokens[..5] {
            g.add_edge(whole, other, tokens[5], 1.0).unwrap();
        }
        // word 2's one use, at place 2, has one edge of its own
        g.add_edge(tokens[2], own, tokens[0], 1.0).unwrap();
    }
    let later = vec![Step::out(PRECEDES).any(), Step::out(PART)];
    let path = Walk::new(Origin::Picked, later)
        .keeping_where(vec![Step::out(OTHER)], When::Meets)
        .keeping(
            vec![],
            When::Misses,
            Walk::new(Origin::Picked, vec![Step::out(OWN)]),
        );
    assert_eq!(path.size(), 4);
    let mut r = declaring();
    let declared = r.declared.as_mut().unwrap();
    declared.paths.truncate(1);
    declared.paths[0].evidence.feature.of = at_latest_use(path);
    r.max_tokens = WORDS.len();
    r.check(WIDTH).unwrap();
    let reading = |d: &crate::compose::Document| {
        r.read(&d.graph(), &base()).map(|found| {
            let word_2 = found.candidates.iter().find(|c| c.word == 2).unwrap();
            word_2.values[r.paths.len()]
        })
    };
    // from place 2: three later Tokens and their fifteen parts, one edge from each of the five nodes reached,
    // and the use's own one: 24, which four steps over six Tokens may follow. Four of the five are kept
    assert_eq!(reading(&d), Ok(4.0));
    {
        let mut g = d.graph_mut();
        let tokens = g.token_nodes().to_vec();
        let other = g.types.get(OTHER).unwrap();
        g.add_edge(tokens[0], other, tokens[4], 1.0).unwrap();
    }
    assert_eq!(reading(&d), Err(ReadError::Graph(OVER)));
    // the read charges the two tests' steps as it charges the path's
    let mut bare = r.clone();
    let untested = Walk::new(
        Origin::Picked,
        vec![Step::out(PRECEDES).any(), Step::out(PART)],
    );
    bare.declared.as_mut().unwrap().paths[0].evidence.feature.of = at_latest_use(untested);
    let g = d.graph();
    let each = (r.max_tokens.min(WIDTH) * g.token_nodes().len()) as u64;
    assert_eq!(
        r.physical(&g).nodes_read,
        bare.physical(&g).nodes_read + 2 * each
    );
}

#[test]
fn a_path_declaration_is_checked_and_has_one_spelling() {
    let feature = |of| Feature::new(of, Shape::Identity);
    let checked = |of| feature(of).check();
    // a path follows something, and so does the path it is tested against, which has no test of its own
    let nowhere = Walk::new(Origin::Latest, vec![]);
    assert_eq!(checked(count(nowhere.clone())), Err(Undeclarable::Path));
    let against_nowhere = uses().keeping(part(), When::Meets, nowhere);
    assert_eq!(checked(count(against_nowhere)), Err(Undeclarable::Path));
    let nested = uses().keeping(part(), When::Meets, together());
    assert_eq!(checked(count(nested)), Err(Undeclarable::Path));
    // a test with no other path asks whether its steps reach anything, so it has steps; and no test is twice
    let asks_nothing = uses().keeping_where(vec![], When::Meets);
    assert_eq!(checked(count(asks_nothing)), Err(Undeclarable::Path));
    let twice = together().keeping(part(), When::Meets, Walk::new(Origin::Latest, part()));
    assert_eq!(checked(count(twice)), Err(Undeclarable::Test));
    let two = together().keeping_where(part(), When::Meets);
    assert_eq!(checked(count(two.clone())), Ok(()));
    // the order of the tests is part of the spelling
    let mut turned = two.clone();
    turned.keep.reverse();
    assert_ne!(turned, two);
    assert_eq!(checked(count(turned)), Ok(()));
    let nameless = Walk::new(Origin::Latest, vec![Step::out("")]);
    assert_eq!(checked(count(nameless)), Err(Undeclarable::Relation));
    // nothing is picked where a reach starts, and a measure is read at what was picked
    assert_eq!(checked(count(parts_after())), Err(Undeclarable::Origin));
    assert_eq!(
        checked(at_latest_use(with_latest())),
        Err(Undeclarable::Origin)
    );
    // what starts from a candidate is not a gate's; what starts from the latest Token is
    assert!(feature(count(together())).reads_candidate());
    assert!(!feature(count(with_latest())).reads_candidate());
    let mut gate = declaring();
    let moved = gate.declared.as_mut().unwrap();
    moved.gate = vec![moved.paths.remove(0)];
    assert!(gate.check(WIDTH).is_err());
    let mut gate = declaring();
    let moved = gate.declared.as_mut().unwrap();
    moved.gate = vec![moved.paths.remove(3)];
    gate.check(WIDTH).unwrap();

    let spelled = |of| serde_json::to_value(feature(of)).unwrap();
    let step = |relation: &str, way: &str, times: &str| json!({"relation": relation, "way": way, "times": times});
    assert_eq!(
        spelled(count(together())),
        json!({"of": {"count": {"path": {"from": "subject", "steps": [step(FORM, "in", "once")],
            "keep": [{"steps": [step(PART, "out", "once")], "when": "meets",
                "of": {"from": "latest", "steps": [step(PART, "out", "once")], "keep": []}}]}}},
            "shape": "identity"})
    );
    assert_eq!(
        spelled(at_latest_use(parts_after())),
        json!({"of": {"measure": {"reach": {"uses": {"relation": FORM}}, "pick": "latest",
            "measure": {"reached": {"path": {"from": "picked",
                "steps": [step(PRECEDES, "out", "any"), step(PART, "out", "once")],
                "keep": [{"steps": [], "when": "misses",
                    "of": {"from": "picked", "steps": [step(PART, "out", "once")], "keep": []}}]}}}}},
            "shape": "identity"})
    );
    assert_eq!(
        spelled(count(uses().keeping_where(part(), When::Misses))),
        json!({"of": {"count": {"path": {"from": "subject", "steps": [step(FORM, "in", "once")],
            "keep": [{"steps": [step(PART, "out", "once")], "when": "misses", "of": null}]}}},
            "shape": "identity"})
    );
    for (_, of) in features() {
        let back: Feature = serde_json::from_value(spelled(of.clone())).unwrap();
        assert_eq!(back, feature(of));
    }
}

#[test]
fn a_path_is_charged() {
    let r = declaring();
    let d = grouped(&[0, 0, 0, 1, 1, 1], &[]);
    let mut plain = r.clone();
    (plain.version, plain.declared) = (VERSION, None);
    let g = d.graph();
    let n = g.token_nodes().len() as u64;
    // a path may follow one edge for each Token at each step: three, two and three steps for each candidate there
    // can be (the Token limit, or the width), and two steps once for the path that is the same for all of them
    let each = r.max_tokens.min(WIDTH) as u64;
    let links = |tokens: u64| ((3 + 2 + 3) * each + 2) * tokens;
    assert_eq!(
        r.physical(&g).nodes_read,
        plain.physical(&g).nodes_read + links(n)
    );
    // held for each Token: one value for each of the four declared values, and one node for each path
    assert_eq!(r.physical(&g).held, plain.physical(&g).held + (4 + 4) * n);
    // one pass for each of the four values, and the paths' edges
    let most = r.max_tokens as u64;
    assert_eq!(r.work(), plain.work() + 4 * most + links(most));
}
