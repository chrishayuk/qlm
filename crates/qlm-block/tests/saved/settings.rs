//! A saved model says all that its reader needs. Each property of every kind of node is taken away in turn, and so is
//! each part: a use with everything that only it leads to, as a writer that forgot the part would have left the model.
//! The model without it does not open, or its absence is one of the choices listed here.
//!
//! A listed part that a model had and lost is not noticed when the model opens, and the answers may be others. The store
//! verifies its contents, so only a writer can lose one.
use super::{
    common::evidence::read_params,
    composed::unsaved,
    forms,
    occurrences::{frozen, PROGRAM, RULES},
    programs::joined,
    sections::made,
    small::{model, some, words, D},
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
    Embeddings, Sections,
};
use std::collections::{BTreeMap, BTreeSet};

/// Fewer would mean that the walk below missed the model.
const FEWEST_CUTS: usize = 50;
/// The distance bands of an address.
const BANDS: usize = 4;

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
/// Takes the use `gone` away, and every node that only it leads to.
fn without(s: &Revision<'_>, gone: Id, all: &BTreeMap<Id, String>) -> Vec<Edit> {
    let uses = |id| -> Vec<(Id, Id)> {
        let row = s.graph.row(id).unwrap();
        row.uses().iter().map(|u| (u.id, u.target)).collect()
    };
    let mut kept = BTreeSet::new();
    let mut next = vec![MODEL_ID];
    while let Some(id) = next.pop() {
        if kept.insert(id) {
            next.extend(uses(id).into_iter().filter(|u| u.0 != gone).map(|u| u.1));
        }
    }
    let lost: Vec<_> = all
        .keys()
        .copied()
        .filter(|id| !kept.contains(id))
        .collect();
    let inner = lost.iter().flat_map(|&id| uses(id)).map(|u| u.0);
    let edges = [gone].into_iter().chain(inner).map(Edit::RemoveEdge);
    edges
        .chain(lost.iter().copied().map(Edit::RemoveNode))
        .collect()
}
/// One cut for each property and each role of each kind of node, on the first node that has it.
fn cuts(s: &Revision<'_>) -> BTreeMap<String, Vec<Edit>> {
    let mut cuts = BTreeMap::new();
    let nodes = reached(s);
    for (&id, way) in &nodes {
        let node = s.graph.get(id).unwrap();
        let all: Vec<_> = node.record.properties().collect();
        let at = format!("{way} -> {}", kind(s, id));
        for (name, _) in &all {
            cuts.entry(format!("{at}: property {name}"))
                .or_insert_with(|| {
                    let left: Vec<_> = all.iter().filter(|(n, _)| n != name).copied().collect();
                    vec![Edit::PutNode(
                        id,
                        Body::new(node.record.label, ORIGIN, &left).unwrap(),
                    )]
                });
        }
        for u in s.graph.row(id).unwrap().uses().iter() {
            cuts.entry(format!("{at}: use {}", u.record.label))
                .or_insert_with(|| without(s, u.id, &nodes));
        }
    }
    cuts
}

/// A part that a model may leave out: where it sits, and what the model then does. Every absence here is a choice that the
/// writer can make and that reads back as made. A new entry is a new default, so it needs its reason.
type Optional = (&'static str, &'static str);
const A_SHORTER_LIST: &str = "the last member is gone; the others keep their places";
/// Every record of where a part comes from.
const RECORDS: [Optional; 2] = [
    (
        "-> Record: use source",
        "the record names one text fewer that it learned from",
    ),
    (
        "Record.detail -> Settings: property",
        "the record notes less; nothing computes with it",
    ),
];
const BASE: [Optional; 2] = [
    (
        "-> Model: use read_values",
        "a read hands over the embeddings, which are also its keys",
    ),
    (
        "-> Model: use query_bands",
        "a distance counts the same for every word that asks",
    ),
];
const NUMBERS: [Optional; 4] = [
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
        "Settings.number_words -> Settings: property",
        "one word fewer is a number; the properties are the words themselves",
    ),
];
const SLOTS: [Optional; 4] = [
    (
        "-> Slots: use rules",
        "the slots open, and no composition can use them: it refuses a slot stage without rules",
    ),
    ("-> SlotRules: use label", "no word marks a label"),
    ("-> SlotRules: use question", "no word marks a question"),
    ("-> SlotRules: use pronoun", "one word fewer is a pronoun"),
];
const MASKS: [Optional; 1] = [(
    "-> MaskTerm: use after",
    "the term is on from the first word, and waits for none",
)];
const HISTORY: [Optional; 1] = [(
    "-> Stage(exact_memory): use stands_before",
    "the memory's history starts empty",
)];
const LISTS: [Optional; 1] = [("-> List: property at_", A_SHORTER_LIST)];
const LISTS_OF_PARTS: [Optional; 1] = [("-> List: use at_", A_SHORTER_LIST)];
const RULE: [Optional; 2] = [
    ("-> Rule: use when", "the rule asks for no feature"),
    ("-> Rule: use unless", "the rule excludes no feature"),
];
const LIBRARY: [Optional; 1] = [(
    "-> Library: use program",
    "a program that nothing calls or reads is not in the library",
)];
const PROMOTED: [Optional; 1] = [(
    "-> Program: use promotion",
    "nothing says from which steps the program was made; it runs the same",
)];
const EVIDENCE: [Optional; 2] = [
    (
        "-> Step(evidence_read): use cleared",
        "no word loses its evidence",
    ),
    (
        "Step(evidence_read).settings -> Settings: property floor",
        "the scores that come in are not raised",
    ),
];
const COLUMNS: [Optional; 1] = [(
    "-> Settings: use columns",
    "the group is over every column of its row",
)];
/// What a read policy needs is for the policy to say when it is made. The one in these tests asks for nothing.
const POLICY: [Optional; 3] = [
    (
        "-> ReadPolicy(test/1): use parameter",
        "judged by the policy",
    ),
    (
        "ReadPolicy(test/1).description -> Settings: property",
        "judged by the policy",
    ),
    (
        "ReadPolicy(test/1).description -> Settings: use",
        "judged by the policy",
    ),
];
/// An answer that was never counted.
const ANSWERS: [Optional; 3] = [
    (
        "Settings.counts -> Settings: use",
        "no answer was seen in this case, so the read says nothing in it",
    ),
    (
        "Settings.match -> Settings: property",
        "this answer was not seen in this case",
    ),
    (
        "Settings.unknown -> Settings: property",
        "this answer was not seen in this case",
    ),
];
const MISMATCH: [Optional; 1] = [(
    "Settings.mismatch -> Settings: property",
    "this answer was not seen in this case",
)];
const UNITS: [Optional; 1] = [(
    "Settings.scale_after -> Map: use item",
    "one word fewer changes the size of a number",
)];

/// Cuts one part after another out of this model. What still opens has to be an option, and every option has to be met.
fn every_part_is_asked_for(was: &Whole, options: &[&[Optional]]) {
    let (mut store, at) = stored(&was.model, &was.sections, &was.words);
    let cuts = cuts(&revision(&store, at));
    assert!(cuts.len() > FEWEST_CUTS, "{}", cuts.len());
    let options: Vec<_> = RECORDS
        .iter()
        .chain(options.iter().copied().flatten())
        .collect();
    let mut met = vec![false; options.len()];
    let mut made_up = vec![];
    for (what, edits) in cuts {
        let next = edited(&mut store, at, &edits);
        if open(&store, next).is_err() {
            continue;
        }
        match options.iter().position(|(part, _)| what.contains(part)) {
            Some(i) => met[i] = true,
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
/// A base model with the two parts that few models have.
fn base() -> Whole {
    let mut model = model();
    let rows = some((words().len() + 2) * D);
    model.values = Some(Embeddings::dense(D, rows));
    model.relevance.qb = Some(some(BANDS * D));
    Whole {
        model,
        sections: Sections::default(),
        words: words(),
    }
}
fn all_sections() -> Whole {
    Whole {
        model: made::model(),
        sections: made::all(false),
        words: made::words(),
    }
}
/// A program knows its words by their place, and the rules of a read answer together. Whichever one is lost, the read is
/// refused, and the refusal says which use is missing.
#[test]
fn a_word_of_a_program_or_a_rule_that_is_lost_is_missed() {
    for (form, label, role) in [
        (PROGRAM, "ProgramRead", "symbol"),
        (RULES, "RulesRead", "rule"),
    ] {
        let was = frozen(form);
        let (mut store, at) = stored(&was.model, &was.sections, &was.words);
        let saved = revision(&store, at);
        let all = reached(&saved);
        let owner = all.keys().copied().find(|&id| kind(&saved, id) == label);
        let owner = owner.unwrap();
        let row = saved.graph.row(owner).unwrap();
        let named = row.uses().iter().filter(|u| u.record.label == role);
        let cuts: Vec<_> = named.map(|u| without(&saved, u.id, &all)).collect();
        assert!(cuts.len() > 1, "{label} needs more than one {role}");
        let missed = format!(
            "has {} of its {} uses as {role}",
            cuts.len() - 1,
            cuts.len()
        );
        for edits in cuts {
            let next = edited(&mut store, at, &edits);
            let refused = open(&store, next).err().unwrap().to_string();
            assert!(refused.contains(&missed), "{refused}");
        }
    }
}
macro_rules! asked_for {
    ($($test:ident: $model:expr, $($options:ident)*;)*) => {
        $(#[test]
        fn $test() {
            every_part_is_asked_for(&$model, &[$(&$options),*]);
        })*
    };
}
asked_for! {
    a_base_model: base(), BASE;
    a_key_value_memory: forms::memory(), ;
    a_reuse_read: forms::reuse(), ;
    a_clause_read: forms::clauses(), LISTS_OF_PARTS;
    a_program_read: frozen(PROGRAM), ;
    a_rules_read: frozen(RULES), RULE;
    joined_programs: joined(), LISTS LIBRARY;
    a_copy_step: with(copy_step()), ;
    an_evidence_step: with(evidence_step(read_params(&model(), true))), EVIDENCE COLUMNS;
    a_composition: unsaved().into(), NUMBERS SLOTS MASKS HISTORY LISTS;
    a_scored_composition: forms::scored().into(), NUMBERS SLOTS MASKS HISTORY LISTS LISTS_OF_PARTS POLICY ANSWERS MISMATCH;
    every_section: all_sections(), NUMBERS SLOTS MASKS HISTORY LISTS LISTS_OF_PARTS POLICY ANSWERS UNITS PROMOTED EVIDENCE;
}
