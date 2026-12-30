//! Every part of a saved model says all that its reader needs. Each property and each use of every kind of node is
//! taken away in turn, and the model without it does not open: no reader makes up what a model leaves out.
use super::{
    common::evidence::read_params,
    composed::unsaved,
    occurrences::{frozen, PROGRAM, RULES},
    programs::joined,
    small::{model, words},
    steps::{copy_step, evidence_step, stage},
    tools::{edited, open, revision, stored, Whole},
};
use knotrail::{
    ordered2::{Body, Edit, Value},
    Id,
};
use qlm_block::{
    saved::{
        revision::Revision,
        schema::{name, MODEL_ID, ORIGIN},
    },
    sections::StepSection,
    Sections,
};
use std::collections::BTreeMap;

const ONE_OF_SEVERAL: &str = " (one of several)";
/// Fewer would mean that the walk below missed the model.
const FEWEST_CUTS: usize = 50;

/// Every node that the model reaches, with the label and the role that lead to it first.
fn reached(s: &Revision<'_>) -> BTreeMap<Id, String> {
    let mut found = BTreeMap::new();
    let mut next = vec![(MODEL_ID, String::from("model"))];
    while let Some((id, way)) = next.pop() {
        if found.contains_key(&id) {
            continue;
        }
        let label = kind(s, id);
        for u in s.graph.row(id).unwrap().uses().iter() {
            next.push((u.target, format!("{label}.{}", u.record.label)));
        }
        found.insert(id, way);
    }
    found
}
fn kind(s: &Revision<'_>, id: Id) -> String {
    let node = s.graph.get(id).unwrap();
    match node.record.get(name::KIND) {
        Some(Value::Text(k)) => format!("{}({k})", node.record.label),
        _ => node.record.label.to_string(),
    }
}
/// One edit for each property and each role of each kind of node, on the first node that has it.
fn cuts(s: &Revision<'_>) -> BTreeMap<String, Edit> {
    let mut cuts = BTreeMap::new();
    for (id, way) in reached(s) {
        let node = s.graph.get(id).unwrap();
        let all: Vec<_> = node.record.properties().collect();
        let at = format!("{way} -> {}", kind(s, id));
        for (name, _) in &all {
            cuts.entry(format!("{at}: property {name}"))
                .or_insert_with(|| {
                    let left: Vec<_> = all.iter().filter(|(n, _)| n != name).copied().collect();
                    Edit::PutNode(id, Body::new(node.record.label, ORIGIN, &left).unwrap())
                });
        }
        let row = s.graph.row(id).unwrap();
        for u in row.uses().iter() {
            let many = row
                .uses()
                .iter()
                .filter(|o| o.record.label == u.record.label);
            let many = if many.count() > 1 { ONE_OF_SEVERAL } else { "" };
            let what = format!("{at}: use {}{many}", u.record.label);
            cuts.entry(what).or_insert(Edit::RemoveEdge(u.id));
        }
    }
    cuts
}

/// A part that a model may leave out: where it sits, and what the model then does. Every absence here is a choice that the
/// writer can make and that reads back as made. A new entry is a new default, so it needs its reason.
type Optional = (&'static str, &'static str);
/// Every record of where a part comes from.
const OF_RECORDS: [Optional; 2] = [
    (
        "Provenance.record -> Record: use source",
        "the record names no text it learned from",
    ),
    (
        "Record.detail -> Settings: property",
        "the record notes less; nothing computes with it",
    ),
];
const OF_COMPOSITION: [Optional; 9] = [
    (
        "NumericRead.settings -> Settings: property decimal_separator",
        "a number has no decimals",
    ),
    (
        "NumericRead.settings -> Settings: property group_separator",
        "the digits of a number are not grouped",
    ),
    (
        "NumericRead.settings -> Settings: property max_abs",
        "a derived value has no largest size",
    ),
    (
        "Settings.number_words -> Settings: property x",
        "one word fewer is a number; the properties are the words themselves",
    ),
    ("SlotRules: use label", "no word marks a label"),
    ("SlotRules: use question", "no word marks a question"),
    (
        "MaskTerm: use after",
        "the term is on from the first word, and waits for none",
    ),
    (
        "Stage(exact_memory): use stands_before",
        "the memory's history starts empty",
    ),
    (LIST, A_SHORTER_LIST),
];
const OF_PROGRAM: [Optional; 0] = [];
const OF_RULES: [Optional; 2] = [
    ("Rule: use when", "the rule asks for no feature"),
    ("Rule: use unless", "the rule excludes no feature"),
];
const OF_JOINED: [Optional; 1] = [(LIST, A_SHORTER_LIST)];
const OF_COPY: [Optional; 0] = [];
const OF_EVIDENCE: [Optional; 2] = [
    (
        "Step(evidence_read): use cleared",
        "no word loses its evidence",
    ),
    (
        "Step(evidence_read).settings -> Settings: property floor",
        "the scores that come in are not raised",
    ),
];
const LIST: &str = "-> List: property at_";
const A_SHORTER_LIST: &str = "the last member is gone; the others keep their places";

/// Cuts one part after another out of this model. What still opens has to be an option, and every option has to be met.
fn every_part_is_asked_for(was: &Whole, options: &[Optional]) {
    let (mut store, at) = stored(&was.model, &was.sections, &was.words);
    let cuts = cuts(&revision(&store, at));
    assert!(cuts.len() > FEWEST_CUTS, "{}", cuts.len());
    let options: Vec<_> = OF_RECORDS.iter().chain(options).collect();
    let mut met = vec![false; options.len()];
    let mut made_up = vec![];
    for (what, edit) in cuts {
        let next = edited(&mut store, at, &[edit]);
        if open(&store, next).is_err() {
            continue;
        }
        match options.iter().position(|(part, _)| what.contains(part)) {
            Some(i) => met[i] = true,
            // a role that repeats is a list too: one use fewer is another list
            None if what.ends_with(ONE_OF_SEVERAL) => {}
            None => made_up.push(what),
        }
    }
    assert!(made_up.is_empty(), "made up by a reader: {made_up:#?}");
    for ((part, _), met) in options.iter().zip(met) {
        assert!(met, "no longer an option: {part}");
    }
}
fn with(step: StepSection) -> Whole {
    let steps = vec![step];
    Whole {
        model: model(),
        sections: Sections { steps, ..stage() },
        words: words(),
    }
}
#[test]
fn every_part_of_a_composition_is_asked_for() {
    every_part_is_asked_for(&unsaved().into(), &OF_COMPOSITION);
}
#[test]
fn every_part_of_a_program_read_is_asked_for() {
    every_part_is_asked_for(&frozen(PROGRAM), &OF_PROGRAM);
}
#[test]
fn every_part_of_a_rules_read_is_asked_for() {
    every_part_is_asked_for(&frozen(RULES), &OF_RULES);
}
#[test]
fn every_part_of_joined_programs_is_asked_for() {
    every_part_is_asked_for(&joined(), &OF_JOINED);
}
#[test]
fn every_part_of_a_copy_step_is_asked_for() {
    every_part_is_asked_for(&with(copy_step()), &OF_COPY);
}
#[test]
fn every_part_of_an_evidence_step_is_asked_for() {
    every_part_is_asked_for(
        &with(evidence_step(read_params(&model(), true))),
        &OF_EVIDENCE,
    );
}
