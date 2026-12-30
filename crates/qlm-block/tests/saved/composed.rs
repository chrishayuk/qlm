//! A composition of every delivered kind of stage, through a file: slots, open vocabulary and the numeric read answer
//! alike after reopening, and one edit of what each has learned changes what the model says.
use super::{
    common::{
        composed::{config, data, model, vocab, Flat},
        described::sections_of,
    },
    tools::{edited, open, provenance, revision, with_property, Dir},
};
use knotrail::{ordered2::Value, Id};
use qlm_block::{
    compose::{Composition, ReadPolicy},
    saved::{
        self,
        revision::Revision,
        schema::{name, role, MODEL_ID},
        Opened, Parts,
    },
    sections::CompositionStage,
    Policy, Sections,
};
use std::sync::Arc;

const TEXT_LAYER: &str = "sentences/1";
const MOST_WORDS: usize = 200;
/// What a stage does, and the parts of that.
const CONTENT: &str = "content";

fn sections() -> Sections {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    sections_of(&c, TEXT_LAYER)
}
/// A text with a question about two numbers, then a word that is spelt, a pronoun and another question,
/// and the same word spelt again.
fn text() -> Vec<u32> {
    let m = model();
    let (end, spell) = (m.end() as u32, m.v1() as u32);
    let letter = spell + 2;
    let question = [20, 5, 7, 22, 9, end, 10, 11, 12, 13, 14, end, 11];
    let spelt = [spell, letter + 1, letter + 2, spell + 1];
    let after = [21, 5, end, 24, 9, 14];
    [&question[..], &spelt, &after, &spelt].concat()
}
/// The answers of a model whose outermost stage is spelling, to a text that spells one word three times. What the letters
/// counted do not favour is copied from the word's earlier spelling.
pub fn spelt(o: Opened) -> Vec<Vec<u64>> {
    let spell = model().v1() as u32;
    let letter = |digit| spell + 2 + digit;
    let word = [spell, letter(5), letter(4), spell + 1];
    said_with(o, None, [[5].as_slice(), &word, &word, &word].concat())
}
/// The composition without the numeric read, which would stand above spelling.
pub fn spelling() -> Opened {
    let mut o = unsaved();
    o.sections.numeric = None;
    (o.sections.composition).retain(|s| *s != CompositionStage::NumericRead);
    o.provenance = provenance(&o.sections);
    o
}
/// The bits of every probability after each word of the text.
pub fn said(o: Opened) -> Vec<Vec<u64>> {
    said_with(o, Some(Box::new(Flat)), text())
}
/// The same with a caller's scores for the derivations, or with the model's own.
pub fn said_with(o: Opened, policy: Option<Box<dyn ReadPolicy>>, text: Vec<u32>) -> Vec<Vec<u64>> {
    let c = Composition::from_sections(o.sections, &o.words).unwrap();
    let mut s = c
        .session_with(Arc::new(o.model), Policy::Threshold, MOST_WORDS, policy)
        .unwrap();
    let one = |word| {
        let p = s.next_log_probs().unwrap();
        s.push(word).unwrap();
        p.into_iter().map(f64::to_bits).collect()
    };
    text.into_iter().map(one).collect()
}
pub fn unsaved() -> Opened {
    let sections = sections();
    Opened {
        model: (*model()).clone(),
        words: vocab(&model()),
        provenance: provenance(&sections),
        sections,
    }
}
pub fn stage(s: &Revision<'_>, kind: &str) -> Id {
    let is = |id: &Id| {
        let node = s.graph.get(*id).unwrap();
        matches!(node.record.get(name::KIND), Some(Value::Text(t)) if t == kind)
    };
    let mut stages = s.uses(MODEL_ID, role::STAGE).unwrap().into_iter();
    stages.find(is).unwrap()
}

#[test]
fn every_stage_answers_alike_after_reopening_and_follows_an_edit_of_what_it_learned() {
    let was = unsaved();
    let dir = Dir::new("composed");
    let parts = Parts {
        model: &was.model,
        sections: &was.sections,
        words: &was.words,
        provenance: &was.provenance,
    };
    let pin = saved::save(parts, &dir.file()).unwrap();
    let now = saved::open(&dir.file(), pin).unwrap();
    assert!(now.sections == was.sections);
    assert_eq!(now.provenance, was.provenance);
    let before = said(was);
    assert_eq!(said(now), before);

    // one number of what each stage learned or was given, by the way from its node
    let edits: [(&str, &[&str], &str, Value<'_>); 3] = [
        ("slots", &[CONTENT, "read"], "b", Value::Float(1.0)),
        ("spell", &[CONTENT], "copy", Value::Float(0.2)),
        (
            "numeric_read",
            &[CONTENT, "value_gate"],
            "b",
            Value::Float(30.0),
        ),
    ];
    let mut store = saved::revision::look(&dir.file()).unwrap();
    for (kind, path, property, value) in edits {
        let edit = {
            let s = revision(&store, pin);
            let node = path
                .iter()
                .fold(stage(&s, kind), |id, role| s.one(id, role).unwrap());
            with_property(&s, node, property, value)
        };
        let next = edited(&mut store, pin, &[edit]);
        assert_ne!(said(open(&store, next).unwrap()), before, "{kind} acts");
    }
    assert_eq!(said(open(&store, pin).unwrap()), before);
}
