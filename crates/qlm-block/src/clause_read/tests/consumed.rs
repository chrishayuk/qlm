//! Another read consumes what this one wrote: a declared feature of the reuse read follows `clause.member`, the
//! edge the clause read writes from each Clause node to its Tokens. The declaration and its weight are supplied by
//! hand; nothing is fitted or acquired.
use super::*;
use crate::declared::{Declarations, Feature, Named, Origin, Quantity, Reach, Shape, Step};
use crate::lexical::FORM;
use crate::occurrence::gate::Input;
use crate::occurrence::reuse::{Path, Reuse, VERSION_DECLARED};

const HELD: &str = "clauses_holding";
const OTHER: &str = "test.other";
/// "ann has cup | and ben has cup ." and an open "ben has". One word of the vocabulary is unused, so the gate has
/// a new word to weigh the used ones against.
const TEXT: [u32; 11] = [ANN, HAS, CUP, AND, BEN, HAS, CUP, STOP, END, BEN, HAS];

/// From a candidate to its uses, then one step along the clause read's relation: how many nodes that reaches.
fn holding(to_clause: Step) -> Feature {
    let path = crate::declared::Path::new(Origin::Subject, vec![Step::back(FORM), to_clause]);
    Feature::new(Quantity::Count(Reach::Path(path)), Shape::Identity)
}

/// A reuse read with one declared value for a candidate: how many clauses hold a use of it.
fn reuse() -> Reuse {
    fn one<T>(evidence: T, weight: f64) -> Weighted<T> {
        Weighted {
            evidence,
            scale: 1.0,
            weight,
        }
    }
    let named = Named {
        name: HELD.into(),
        feature: holding(Step::back(MEMBER)),
    };
    let r = Reuse {
        version: VERSION_DECLARED,
        text: crate::spell::SENTENCES_1.into(),
        width: WIDTH,
        unknown: Some(UNKNOWN_ID),
        max_tokens: 16,
        rarity_floor: 0.01,
        gate: vec![one(Input::NativeOdds, 1.0)],
        fitted_words: 2,
        paths: vec![one(Path::Uses2, 0.5)],
        declared: Some(Declarations {
            gate: vec![],
            paths: vec![one(named, 0.75)],
        }),
        run_limit: None,
        rarity: vec![1.0; WIDTH],
        rows: crate::lexical::closed_rows((0..END).map(|t| t.to_string()).collect()),
    };
    r.check(WIDTH).unwrap();
    r
}

/// Each candidate's declared value, by word.
fn held(r: &Reuse, d: &Document) -> Vec<(u32, f64)> {
    let found = r.read(&d.graph(), &base()).unwrap();
    let own = |c: &crate::occurrence::reuse::Candidate| (c.word, c.values[r.paths.len()]);
    found.candidates.iter().map(own).collect()
}

#[test]
fn a_declared_feature_of_another_read_follows_the_clauses_this_read_wrote() {
    let r = reuse();
    let d = document(&TEXT);
    // before the clause read has written, its relation is not on the graph: refused, never read as no clauses
    assert_eq!(
        r.predict(&d.graph(), &base()),
        Err("a declared relation is not on the graph".into())
    );
    let writer = read(&[(Evidence::SharedOnce, 2.)], 0.5);
    writer.write_selection(&mut d.graph_mut()).unwrap();
    // the open sentence's "ben has" is in no clause yet
    let written = vec![
        (ANN, 1.0),
        (BEN, 1.0),
        (CUP, 2.0),
        (HAS, 2.0),
        (AND, 1.0),
        (STOP, 1.0),
    ];
    assert_eq!(held(&r, &d), written);
    let before = r.predict(&d.graph(), &base()).unwrap();

    // the relationship carries it: take the first "has" out of its clause, and only that word's value moves
    let order = d.graph().token_sequence().unwrap();
    let clauses = d.graph().nodes_of(qlm_wgraph::NodeKind::Clause);
    let member = d.graph().types.get(MEMBER).unwrap();
    let kept: Vec<_> = (d.graph().edges(clauses[0], member).into_iter())
        .filter(|e| e.dst != order[1])
        .collect();
    {
        let mut g = d.graph_mut();
        g.remove_edges(clauses[0], member).unwrap();
        for e in &kept {
            g.add_edge(clauses[0], member, e.dst, e.weight).unwrap();
        }
    }
    let moved: Vec<_> = (written.iter())
        .map(|&(w, v)| (w, if w == HAS { 1.0 } else { v }))
        .collect();
    assert_eq!(held(&r, &d), moved);
    let after = r.predict(&d.graph(), &base()).unwrap();
    assert_ne!(bits(&before), bits(&after));

    // an edge of a relation no feature names, between the same nodes, changes no bit
    {
        let mut g = d.graph_mut();
        let other = g.types.id(OTHER);
        g.add_edge(clauses[0], other, order[1], 1.0).unwrap();
    }
    assert_eq!(bits(&after), bits(&r.predict(&d.graph(), &base()).unwrap()));

    // the same name read the other way is another fact: no Token has an edge of its own to a clause
    let mut outward = r.clone();
    let declared = outward.declared.as_mut().unwrap();
    declared.paths[0].evidence.feature = holding(Step::out(MEMBER));
    assert!(held(&outward, &d).iter().all(|&(_, v)| v == 0.0));

    // a sum through the same read: over the clauses that hold a use of the candidate, how many Tokens each holds
    let mut summed = r.clone();
    let clauses_of =
        crate::declared::Path::new(Origin::Subject, vec![Step::back(FORM), Step::back(MEMBER)]);
    let held_by = crate::declared::Path::new(Origin::Subject, vec![Step::out(MEMBER)]);
    let size = Feature::new(Quantity::Count(Reach::Path(held_by)), Shape::Identity);
    let of = Quantity::Sum {
        over: clauses_of,
        of: Box::new(size),
    };
    let declared = summed.declared.as_mut().unwrap();
    declared.paths[0].evidence.feature = Feature::new(of, Shape::Identity);
    summed.check(WIDTH).unwrap();
    // the first clause now holds two Tokens and the second five
    let sizes = vec![
        (ANN, 2.0),
        (BEN, 5.0),
        (CUP, 7.0),
        (HAS, 5.0),
        (AND, 5.0),
        (STOP, 5.0),
    ];
    assert_eq!(held(&summed, &d), sizes);

    // one spelling
    let spelled = serde_json::to_value(&r.declared.as_ref().unwrap().paths[0].evidence).unwrap();
    assert_eq!(
        spelled,
        json!({"name": HELD, "feature": {"of": {"count": {"path": {"from": "subject", "steps": [
            {"relation": FORM, "way": "in", "times": "once"},
            {"relation": MEMBER, "way": "in", "times": "once"}], "keep": null}}}, "shape": "identity"}})
    );
    let back: Named = serde_json::from_value(spelled).unwrap();
    assert_eq!(back, r.declared.unwrap().paths[0].evidence);
}
