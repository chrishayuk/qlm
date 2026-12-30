//! What each meaning name stands for: the answers of a small model whose parts have those meanings. An operation that
//! changes gives other answers, and must get another name (`saved::meaning`, `sections::FEATURES`), or a revision
//! saved before the change would open and answer otherwise in silence. Pin an entry again only with its new name, or
//! when the small model itself was changed.
use super::{
    composed::said,
    forms,
    occurrences::{self, frozen, PROGRAM, QUESTION, RULES},
    programs::{joined, last, TEXTS},
    small::{model, words},
    steps::{copy_step, evidence_step, stage, TEXT},
    tools::{open, run, stored, Whole},
};
use qlm_block::{
    evidence_read::EvidenceParams,
    saved::{self, meaning, name_of},
    sections::CompositionStage as Stage,
    Policy, Sections,
};
use std::collections::BTreeSet;

/// Fine enough to see any change of an operation, and coarse enough for another machine's last bit.
const PLACES: usize = 9;

fn digest(answers: &[Vec<u64>]) -> String {
    let one = |p: &u64| format!("{:.PLACES$}\n", f64::from_bits(*p));
    let all: String = answers.iter().flatten().map(one).collect();
    name_of(&knotrail::pin(all.as_bytes()))[..16].into()
}
/// Every meaning that the parts of this model have.
fn meanings(s: &Sections) -> BTreeSet<String> {
    let parts = saved::parts(s);
    let names = parts.iter().map(|p| meaning::now(&[p]).unwrap());
    names.chain([meaning::BASE.to_string()]).collect()
}
fn with_step(step: qlm_block::sections::StepSection) -> Whole {
    Whole {
        model: model(),
        sections: Sections {
            steps: vec![step],
            ..stage()
        },
        words: words(),
    }
}
/// Each small model by name, what its parts mean, and the digest of its answers.
fn all() -> Vec<(&'static str, BTreeSet<String>, String)> {
    let mut all = vec![];
    let mut add = |name, s: &Sections, answers: Vec<Vec<u64>>| {
        all.push((name, meanings(s), digest(&answers)));
    };
    let alone = Whole {
        model: model(),
        sections: Sections::default(),
        words: words(),
    };
    let text = TEXT.map(|w| w as usize);
    let answers = alone.model.run(&text, &Policy::Threshold).logp;
    let answers = answers.iter().map(|x| x.to_bits()).collect();
    add("base", &alone.sections, vec![answers]);
    let evidence: EvidenceParams = super::common::evidence::read_params(&model(), true);
    for (name, step) in [("evidence", evidence_step(evidence)), ("copy", copy_step())] {
        let w = with_step(step);
        add(name, &w.sections.clone(), run(w, &TEXT));
    }
    for (name, w) in [
        ("reuse", forms::reuse()),
        ("clauses", forms::clauses()),
        ("memory", forms::memory()),
    ] {
        // opening it looks up the outcome that each word names
        let (store, at) = stored(&w.model, &w.sections, &w.words);
        let opened = open(&store, at).unwrap().into();
        add(name, &w.sections, run(opened, &forms::FACTS));
    }
    let o = super::composed::unsaved();
    add("composed", &o.sections.clone(), said(o));
    let o = forms::scored();
    let s = o.sections.clone();
    add(
        "scored",
        &s,
        super::composed::said_with(o, None, forms::asks()),
    );
    let rules = frozen(RULES);
    let texts = ["Ben ate cake. After", "Lily gave Max an"];
    add(
        "rules",
        &rules.sections,
        occurrences::said(&rules, &texts).concat(),
    );
    let program = frozen(PROGRAM);
    let answers = occurrences::said(&program, &[QUESTION]).concat();
    add("program", &program.sections, answers);
    let w = joined();
    add(
        "calls",
        &w.sections.clone(),
        vec![last(w, TEXTS[0].0).unwrap()],
    );
    all
}
const PINNED: [(&str, &str, &str); 11] = [("base", "base/1", "3a6c6bc584e8042e"), ("evidence", "base/1 composition/1 mixture/1 steps/1", "9edcd7d40aa032c0"), ("copy", "base/1 composition/1 mixture/1 steps/1", "7590bbb2ec17e11c"), ("reuse", "base/1 composition/1 occurrence-read/1", "060ef59143867f11"), ("clauses", "base/1 clause-read/1 composition/1 selected-read/1", "65ec5dd2b915229d"), ("memory", "base/1 composition/1 exact-memory/1 mixture/1", "3d3f84024ac5fe2e"), ("composed", "base/1 composition/1 exact-memory/1 mixture/1 numeric-read/2 slots/1 spell/1", "dd7340b74aca7cb1"), ("scored", "base/1 composition/1 exact-memory/1 mixture/1 numeric-read/2 read-policy/1 read-templates/1 slots/1 spell/1", "43160298a2d526d7"), ("rules", "base/1 composition/1 occurrence-read/1", "a3b581bbd7dc967a"), ("program", "base/1 capabilities/1 composition/1 occurrence-read/1", "57cc0968cabe3836"), ("calls", "base/1 capabilities/1 graph-calls/1", "8e20126871920f14")];

#[test]
fn an_operation_that_changes_needs_another_name() {
    let now = all();
    let shown: Vec<_> = (now.iter())
        .map(|(n, m, d)| {
            (
                *n,
                m.iter().cloned().collect::<Vec<_>>().join(" "),
                d.as_str(),
            )
        })
        .collect();
    let pinned: Vec<_> = PINNED.map(|(n, m, d)| (n, m.to_string(), d)).into();
    assert_eq!(shown, pinned);
}
/// The two that no answer here depends on: they say how a program was qualified and which one a request would name.
const NOT_IN_AN_ANSWER: [&str; 2] = ["capability_address", "execution_contracts"];
#[test]
fn every_meaning_is_pinned_by_some_answer() {
    let pinned: BTreeSet<_> = PINNED.iter().flat_map(|(_, m, _)| m.split(' ')).collect();
    let stages = [
        Stage::Occurrences,
        Stage::Clauses,
        Stage::Selected,
        Stage::ExactMemory,
        Stage::MaskTerms,
        Stage::Slots,
        Stage::Spell,
        Stage::NumericRead,
    ];
    let above = [
        meaning::PROGRAMS,
        meaning::GRAPH_CALLS,
        meaning::STEP,
        meaning::STAGES,
    ];
    for part in (stages.map(meaning::of_stage).iter().chain(&above)).flat_map(|p| p.iter()) {
        let name = meaning::now(&[part]).unwrap();
        let has = pinned.contains(name.as_str());
        assert_eq!(has, !NOT_IN_AN_ANSWER.contains(part), "{name}");
    }
    assert!(pinned.contains(meaning::BASE));
}
