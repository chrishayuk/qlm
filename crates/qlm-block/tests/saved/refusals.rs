//! What a reader of a saved model refuses. Each test changes one thing in the graph of a small model.
use super::{
    small::{model, words, WORDS},
    tools::{edited, open, provenance, revision, stored, with_property},
};
use knotrail::ordered2::{Body, EdgeDecl, Edit, Value};
use qlm_block::{
    saved::{
        self,
        revision::Revision,
        schema::{label, name, role, MODEL_ID, ORIGIN},
        Parts,
    },
    Model, Sections,
};

fn refused(m: &Model) -> bool {
    let sections = Sections::default();
    let parts = Parts {
        model: m,
        sections: &sections,
        words: &words(),
        provenance: &provenance(&sections),
    };
    saved::commit(parts).is_err()
}
/// What opening says after these edits.
fn after(edits: impl Fn(&Revision<'_>) -> Vec<Edit>) -> String {
    let (mut store, at) = stored(&model(), &Sections::default(), &words());
    let edits = edits(&revision(&store, at));
    let next = edited(&mut store, at, &edits);
    assert!(open(&store, at).is_ok(), "the first revision still opens");
    match open(&store, next) {
        Ok(_) => "opened".into(),
        Err(e) => e.to_string(),
    }
}
#[test]
fn two_words_that_change_places_are_refused() {
    let said = after(|s| {
        let vocabulary = s.one(MODEL_ID, role::VOCABULARY).unwrap();
        let ids = s.uses(vocabulary, role::WORD).unwrap();
        let text = |t| Body::new(label::WORD, ORIGIN, &[(name::TEXT, Value::Text(t))]).unwrap();
        vec![
            Edit::PutNode(ids[0], text(WORDS[1])),
            Edit::PutNode(ids[1], text(WORDS[0])),
        ]
    });
    assert!(
        said.contains("follow other words, or another order"),
        "{said}"
    );
}
#[test]
fn a_changed_word_is_refused() {
    let said = after(|s| {
        let vocabulary = s.one(MODEL_ID, role::VOCABULARY).unwrap();
        let id = s.uses(vocabulary, role::WORD).unwrap()[1];
        vec![Edit::PutNode(
            id,
            Body::new(label::WORD, ORIGIN, &[(name::TEXT, Value::Text("dog"))]).unwrap(),
        )]
    });
    assert!(
        said.contains("follow other words, or another order"),
        "{said}"
    );
}
#[test]
fn a_word_that_the_vocabulary_has_twice_is_refused_when_saving_and_when_opening() {
    let mut twice = words();
    twice[1] = WORDS[0].into();
    let sections = Sections::default();
    let parts = Parts {
        model: &model(),
        sections: &sections,
        words: &twice,
        provenance: &provenance(&sections),
    };
    let saving = saved::commit(parts).err().unwrap().to_string();
    let opening = after(|s| {
        let vocabulary = s.one(MODEL_ID, role::VOCABULARY).unwrap();
        let second = s.uses(vocabulary, role::WORD).unwrap()[1];
        vec![with_property(s, second, name::TEXT, Value::Text(WORDS[0]))]
    });
    for said in [saving, opening] {
        assert!(said.contains("twice"), "{said}");
    }
}
#[test]
fn a_missing_block_is_refused() {
    let said = after(|s| {
        let table = s.one(MODEL_ID, role::READOUT).unwrap();
        let row = s.graph.row(table).unwrap();
        vec![Edit::RemoveEdge(
            row.uses()
                .iter()
                .find(|u| u.record.label == role::BLOCK)
                .unwrap()
                .id,
        )]
    });
    assert!(said.contains("has 0 numbers"), "{said}");
}
#[test]
fn a_property_nobody_reads_is_refused() {
    let said = after(|s| {
        let id = s
            .uses(s.one(MODEL_ID, role::VOCABULARY).unwrap(), role::WORD)
            .unwrap()[0];
        let more = [
            (name::TEXT, Value::Text(WORDS[0])),
            ("weight", Value::Float(1.)),
        ];
        vec![Edit::PutNode(
            id,
            Body::new(label::WORD, ORIGIN, &more).unwrap(),
        )]
    });
    assert!(
        said.contains("the property weight, which nobody reads"),
        "{said}"
    );
}
/// An edge the model did not have, to a new node of this label.
fn with(use_as: &str, label: &str, fields: &[(&str, Value<'_>)]) -> String {
    const NEW: u64 = 1 << 40;
    after(|_| {
        let body = Body::new(use_as, ORIGIN, &[]).unwrap();
        let edge = EdgeDecl {
            id: NEW,
            target: NEW,
            port: 0,
            weight: 1.,
            body,
        };
        vec![
            Edit::PutNode(NEW, Body::new(label, ORIGIN, fields).unwrap()),
            Edit::InsertEdge(MODEL_ID, 0, edge),
        ]
    })
}
#[test]
fn a_use_nobody_reads_is_refused() {
    let said = with("teacher", label::SETTINGS, &[]);
    assert!(
        said.contains("a use as teacher, which nobody reads"),
        "{said}"
    );
}
#[test]
fn an_unknown_stage_is_refused() {
    let was = super::forms::memory();
    let (mut store, at) = stored(&was.model, &was.sections, &was.words);
    let edit = {
        let s = revision(&store, at);
        let stage = s.one(MODEL_ID, role::STAGE).unwrap();
        with_property(&s, stage, name::KIND, Value::Text("oracle"))
    };
    let next = edited(&mut store, at, &[edit]);
    let said = open(&store, next).err().unwrap().to_string();
    assert!(said.contains("oracle"), "{said}");
}
#[test]
fn a_number_that_is_not_finite_cannot_be_a_property() {
    let mut m = model();
    m.relevance.bb[0] = f64::NAN;
    assert!(refused(&m));
}
#[test]
fn a_number_that_is_not_finite_is_refused_in_a_table() {
    let mut m = model();
    m.readout.w[3] = f64::INFINITY;
    assert!(refused(&m));
}
/// The model's node with its meaning left out: an engine that recorded none, or a file that lost it.
#[test]
fn a_model_that_does_not_say_what_it_means_is_refused() {
    let said = after(|s| {
        let node = s.graph.get(MODEL_ID).unwrap();
        let rest: Vec<_> = node
            .record
            .properties()
            .filter(|(n, _)| *n != name::MEANING)
            .collect();
        vec![Edit::PutNode(
            MODEL_ID,
            Body::new(node.record.label, ORIGIN, &rest).unwrap(),
        )]
    });
    assert!(said.contains("was saved as nothing"), "{said}");
}

/// Every kind of part says what it means, and one that means something else is refused before it is read.
#[test]
fn a_model_with_another_meaning_is_refused_by_name() {
    let said = after(|s| {
        let node = s.graph.get(MODEL_ID).unwrap();
        let later = |(n, v)| {
            (
                n,
                if n == name::MEANING {
                    Value::Text("base/9")
                } else {
                    v
                },
            )
        };
        let all: Vec<_> = node.record.properties().map(later).collect();
        vec![Edit::PutNode(
            MODEL_ID,
            Body::new(node.record.label, ORIGIN, &all).unwrap(),
        )]
    });
    assert!(
        said.contains("Model was saved as base/9, and this engine runs base/1"),
        "{said}"
    );
}
