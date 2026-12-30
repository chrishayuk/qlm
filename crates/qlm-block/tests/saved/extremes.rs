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
    ordered2::{Store, Value},
    Id, Pin,
};
use qlm_block::saved::{schema::MODEL_ID, Opened};
use std::{
    collections::BTreeSet,
    panic::{catch_unwind, AssertUnwindSafe},
};

const EXTREMES: [f64; 10] = [-1e300, -1e6, -1., 0., 5e-324, 1e-6, 0.5, 1., 1e6, 1e300];
const NEAR_ONE: f64 = 1e-6;
/// A document can need more identity candidates than a policy allows, whatever the model says: that is a budget, and
/// the read that reaches it is refused.
const BUDGETS: [&str; 1] = ["introduced_beside"];

/// Every real number that a node of the revision has, by its name.
fn reals(store: &Store<'_>, at: Pin) -> Vec<(Id, String)> {
    let s = revision(store, at);
    let (mut seen, mut next, mut all) = (BTreeSet::from([MODEL_ID]), vec![MODEL_ID], vec![]);
    while let Some(id) = next.pop() {
        let node = s.graph.get(id).unwrap();
        let real = |(name, v): (&str, Value<'_>)| {
            matches!(v, Value::Float(_)).then(|| (id, name.to_string()))
        };
        all.extend(node.record.properties().filter_map(real));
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
    let mut answered = 0;
    for (id, name) in reals(&store, at) {
        for x in EXTREMES {
            let edit = with_property(&revision(&store, at), id, &name, Value::Float(x));
            let next = edited(&mut store, at, &[edit]);
            let Ok(opened) = open(&store, next) else {
                continue;
            };
            match catch_unwind(AssertUnwindSafe(|| answers(ask, opened))) {
                Ok(all) => assert!(are_distributions(&all), "{ask}: {name} = {x:e}"),
                Err(_) => assert!(
                    BUDGETS.contains(&&*name),
                    "{ask}: {name} = {x:e} cannot answer"
                ),
            }
            answered += 1;
        }
    }
    assert!(answered > 0);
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
