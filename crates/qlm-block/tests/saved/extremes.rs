//! A model that opens can answer. Whatever real number a revision says, however large or small, either it is refused when
//! the model is opened, or every distribution is one: finite, and adding up to one.
use super::{
    cold::{answers, calling, with_steps, Answers},
    common::evidence,
    composed::unsaved,
    small::model,
    steps::{copy_step, evidence_step},
    tools::{edited, open, revision, stored, with_property},
};
use knotrail::{
    ordered2::{Edit, Store, Value},
    Id, Pin,
};
use qlm_block::saved::{
    revision::Revision,
    schema::{name, role, MODEL_ID},
    Opened,
};
use std::{
    collections::BTreeSet,
    panic::{catch_unwind, AssertUnwindSafe},
};

const EXTREMES: [f64; 10] = [-1e300, -1e6, -1., 0., 5e-324, 1e-6, 0.5, 1., 1e6, 1e300];
/// What a table of real numbers says its element is.
const REAL: &str = "f64_le";
const NEAR_ONE: f64 = 1e-6;
/// A document can need more identity candidates than a policy allows, whatever the model says: that is a budget, and
/// the read that reaches it is refused.
const BUDGETS: [&str; 1] = ["introduced_beside"];

/// Where a revision holds a real number.
#[derive(Debug)]
enum Place {
    /// A property of a node.
    Property(Id, String),
    /// A block of a table, and how many of its bytes come before the number.
    Block(Id, usize),
}
impl Place {
    fn with(&self, s: &Revision<'_>, x: f64) -> Edit {
        match self {
            Place::Property(id, name) => with_property(s, *id, name, Value::Float(x)),
            Place::Block(id, start) => {
                let mut all = values(s, *id);
                all[*start..start + size_of::<f64>()].copy_from_slice(&x.to_le_bytes());
                with_property(s, *id, name::VALUES, Value::Bytes(&all))
            }
        }
    }
    fn is_budget(&self) -> bool {
        matches!(self, Place::Property(_, name) if BUDGETS.contains(&&**name))
    }
}
fn values(s: &Revision<'_>, block: Id) -> Vec<u8> {
    let node = s.graph.get(block).unwrap();
    let Some(Value::Bytes(all)) = node.record.get(name::VALUES) else {
        panic!("block {block} has no values")
    };
    all.to_vec()
}
/// The first, the middle and the last number of a table of real numbers.
fn of_table(s: &Revision<'_>, table: Id) -> Vec<Place> {
    let blocks = s.uses(table, role::BLOCK).unwrap().into_iter();
    let places: Vec<Place> = blocks
        .flat_map(|b| {
            (0..values(s, b).len())
                .step_by(size_of::<f64>())
                .map(move |i| (b, i))
        })
        .map(|(b, i)| Place::Block(b, i))
        .collect();
    let chosen = BTreeSet::from([0, places.len() / 2, places.len().saturating_sub(1)]);
    let kept = places.into_iter().enumerate();
    kept.filter_map(|(i, p)| chosen.contains(&i).then_some(p))
        .collect()
}
/// Every real number that a node of the revision has, and three of each table.
fn reals(store: &Store<'_>, at: Pin) -> Vec<Place> {
    let s = revision(store, at);
    let (mut seen, mut next, mut all) = (BTreeSet::from([MODEL_ID]), vec![MODEL_ID], vec![]);
    while let Some(id) = next.pop() {
        let node = s.graph.get(id).unwrap();
        let real = |(name, v): (&str, Value<'_>)| {
            matches!(v, Value::Float(_)).then(|| Place::Property(id, name.to_string()))
        };
        all.extend(node.record.properties().filter_map(real));
        if node.record.get(name::ELEMENT) == Some(Value::Text(REAL)) {
            all.extend(of_table(&s, id));
        }
        let row = s.graph.row(id).unwrap();
        next.extend(
            row.uses()
                .iter()
                .map(|u| u.target)
                .filter(|t| seen.insert(*t)),
        );
    }
    all
}
fn are_distributions(all: &Answers) -> bool {
    all.iter().all(|p| {
        let sum: f64 = p.iter().map(|b| f64::from_bits(*b).exp()).sum();
        (sum - 1.).abs() < NEAR_ONE
    })
}
fn answers_or_is_refused(ask: &str, was: Opened) {
    let (mut store, at) = stored(&was.model, &was.sections, &was.words);
    let (mut answered, mut in_tables, mut wrong) = (0, 0, vec![]);
    for place in reals(&store, at) {
        for x in EXTREMES {
            let edit = place.with(&revision(&store, at), x);
            let next = edited(&mut store, at, &[edit]);
            let Ok(opened) = open(&store, next) else {
                continue;
            };
            match catch_unwind(AssertUnwindSafe(|| answers(ask, opened))) {
                Ok(all) if are_distributions(&all) => {}
                Ok(_) => wrong.push(format!("{place:?} = {x:e}: no distribution")),
                Err(_) if place.is_budget() => {}
                Err(_) => wrong.push(format!("{place:?} = {x:e}: cannot answer")),
            }
            answered += 1;
            in_tables += usize::from(matches!(place, Place::Block(..)));
        }
    }
    assert!(answered > in_tables && in_tables > 0);
    assert!(wrong.is_empty(), "{ask}: {wrong:#?}");
}

#[test]
fn stages_with_an_extreme_number_answer_or_are_refused() {
    answers_or_is_refused("stages", unsaved());
}
#[test]
fn steps_with_an_extreme_number_answer_or_are_refused() {
    let evidence = evidence_step(evidence::read_params(&model(), false));
    for step in [copy_step(), evidence] {
        answers_or_is_refused("steps", with_steps(vec![step]));
    }
}
#[test]
fn graph_calls_with_an_extreme_number_answer_or_are_refused() {
    answers_or_is_refused("calls", calling());
}
