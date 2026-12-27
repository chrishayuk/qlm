//! Declared features that follow a membership relation: what a Token belongs to, read from the graph by the name
//! the declaration gives. Every declaration and weight here is supplied by hand; nothing is fitted or acquired.
use super::tests::{base, bits, document, gated, WIDTH};
use super::*;
use crate::declared::{Declarations, Measure, Member, Pick, Quantity, Reach, Shape, Undeclarable};
use crate::lexical::FORM;

/// A membership relation the engine has no name for, and one no feature names.
const PART: &str = "test.part";
const OTHER: &str = "test.other";
/// The document: three words, six Tokens.
const WORDS: [u32; 6] = [1, 0, 2, 1, 0, 1];

fn uses() -> Reach {
    Reach::Uses {
        relation: FORM.into(),
    }
}

fn together() -> Reach {
    Reach::Together {
        relation: FORM.into(),
        member: PART.into(),
    }
}

fn latest(reach: Reach, measure: Measure) -> Quantity {
    Quantity::Measure {
        reach,
        pick: Pick::Latest,
        measure,
    }
}

/// The four features, in the order their values are checked.
fn features() -> Vec<(&'static str, Quantity)> {
    let part = || Member::from(PART);
    let after = Measure::GroupsAfter { member: part() };
    vec![
        ("together", Quantity::Count(together())),
        (
            "groups",
            Quantity::Groups {
                reach: uses(),
                member: part(),
            },
        ),
        ("groups_after", latest(uses(), after)),
        (
            "group_size",
            Quantity::Count(Reach::Group { member: part() }),
        ),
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

/// The document with each Token made a member of the node its place names in `parts` (three nodes, chosen among the
/// document's forms: a membership's target is any node), and `extra` edges written from a place to such a node.
fn grouped(parts: &[usize], extra: &[(&str, usize, usize)]) -> crate::compose::Document {
    let d = document(&WORDS);
    let found = gated(&[(Input::NativeOdds, 1.0)], &[(Path::Uses2, 0.5)]);
    let found = found.read(&d.graph(), &base()).unwrap();
    let nodes: Vec<NodeId> = found.candidates.iter().map(|c| c.form).collect();
    {
        let mut g = d.graph_mut();
        let tokens = g.token_nodes().to_vec();
        let (part, _) = (g.types.id(PART), g.types.id(OTHER));
        for (&token, &p) in tokens.iter().zip(parts) {
            g.add_edge(token, part, nodes[p], 1.0).unwrap();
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
fn a_membership_is_read_by_its_name_and_gives_groups() {
    let r = declaring();
    // places 0 to 2 belong to one node and 3 to 5 to another: the latest Token's group is the second
    let d = grouped(&[0, 0, 0, 1, 1, 1], &[]);
    assert_eq!(
        values(&r, &d),
        vec![
            // word 0 at places 1 and 4: one use in the latest group, two groups, none after its latest use
            (0, vec![1.0, 2.0, 0.0, 3.0]),
            // word 1 at places 0, 3 and 5
            (1, vec![2.0, 2.0, 0.0, 3.0]),
            // word 2 at place 2 only: not in the latest group, and one other group follows it
            (2, vec![0.0, 1.0, 1.0, 3.0]),
        ]
    );
    // a Token that belongs to nothing is in no group: absence, not an error
    let d = grouped(&[0, 0, 0, 1, 1], &[]);
    let alone = values(&r, &d);
    assert_eq!(alone[1], (1, vec![0.0, 2.0, 0.0, 0.0]));
    assert_eq!(alone[0], (0, vec![0.0, 2.0, 0.0, 0.0]));
}

/// The relationship carries it: the same Tokens, with one membership edge pointed elsewhere.
#[test]
fn moving_one_membership_edge_moves_the_features_and_an_unrelated_edge_does_not() {
    let r = declaring();
    let before = grouped(&[0, 0, 0, 1, 1, 1], &[]);
    // the latest Token now belongs to a third node: nothing else shares its group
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
    // and the policy without the declarations does not see the memberships at all
    let mut plain = r.clone();
    (plain.version, plain.declared) = (VERSION, None);
    let plain_row = |d: &crate::compose::Document| plain.predict(&d.graph(), &base()).unwrap();
    assert_eq!(bits(&plain_row(&before)), bits(&plain_row(&after)));
}

#[test]
fn a_membership_that_cannot_be_read_is_refused() {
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
    // a Token with two targets has no one group
    let twice = grouped(&[0, 0, 0, 1, 1, 1], &[(PART, 2, 2)]);
    assert_eq!(
        r.predict(&twice.graph(), &base()),
        Err("a Token belongs to several nodes along one membership relation".into())
    );
}

#[test]
fn a_membership_declaration_is_checked_and_has_one_spelling() {
    let part = || Member::from(PART);
    let feature = |of| Feature::new(of, Shape::Identity);
    // a count of groups starts from a candidate
    for reach in [Reach::Segment, Reach::Group { member: part() }] {
        let groups = Quantity::Groups {
            reach,
            member: part(),
        };
        assert_eq!(feature(groups).check(), Err(Undeclarable::Groups));
    }
    let nameless = Quantity::Count(Reach::Group { member: "".into() });
    assert_eq!(feature(nameless).check(), Err(Undeclarable::Relation));
    // what starts from a candidate is not a gate's; the latest group's size is
    assert!(feature(Quantity::Count(together())).reads_candidate());
    assert!(!feature(Quantity::Count(Reach::Group { member: part() })).reads_candidate());
    let mut gate = declaring();
    let moved = gate.declared.as_mut().unwrap();
    moved.gate = vec![moved.paths.remove(0)];
    assert!(gate.check(WIDTH).is_err());
    let mut gate = declaring();
    let moved = gate.declared.as_mut().unwrap();
    moved.gate = vec![moved.paths.remove(3)];
    gate.check(WIDTH).unwrap();

    let spelled = |of| serde_json::to_value(feature(of)).unwrap();
    assert_eq!(
        spelled(Quantity::Count(together())),
        json!({"of": {"count": {"together": {"relation": FORM, "member": PART}}}, "shape": "identity"})
    );
    assert_eq!(
        spelled(Quantity::Groups {
            reach: uses(),
            member: part()
        }),
        json!({"of": {"groups": {"reach": {"uses": {"relation": FORM}}, "member": PART}}, "shape": "identity"})
    );
    let after = latest(uses(), Measure::GroupsAfter { member: part() });
    assert_eq!(
        spelled(after),
        json!({"of": {"measure": {"reach": {"uses": {"relation": FORM}}, "pick": "latest",
            "measure": {"groups_after": {"member": PART}}}}, "shape": "identity"})
    );
    assert_eq!(
        spelled(Quantity::Count(Reach::Group { member: part() })),
        json!({"of": {"count": {"group": {"member": PART}}}, "shape": "identity"})
    );
}

#[test]
fn a_membership_is_charged() {
    let r = declaring();
    let d = grouped(&[0, 0, 0, 1, 1, 1], &[]);
    let mut plain = r.clone();
    (plain.version, plain.declared) = (VERSION, None);
    let g = d.graph();
    let n = g.token_nodes().len() as u64;
    // one more edge read at every Token; four values held per Token for the membership and one per declared value
    assert_eq!(r.physical(&g).nodes_read, plain.physical(&g).nodes_read + n);
    assert_eq!(r.physical(&g).held, plain.physical(&g).held + (4 + 4) * n);
    // one pass for the membership and one for each of the four values
    assert_eq!(r.work(), plain.work() + 5 * r.max_tokens as u64);
}
