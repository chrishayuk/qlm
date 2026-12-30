//! A model that does not say what each of its parts learned from is neither saved nor opened.
use super::{
    small::{model, parts},
    tools::{edited, open, provenance, revision, stored},
};
use knotrail::ordered2::Edit;
use qlm_block::{
    saved::{
        self,
        provenance::{Provenance, Record, BASE},
        schema::{label, role, MODEL_ID},
        Refusal,
    },
    Sections,
};
use serde_json::json;

fn refused(p: &Provenance) -> String {
    match saved::commit(parts(p, &model())) {
        Err(Refusal::Provenance(why)) => why,
        other => panic!("{:?}", other.err()),
    }
}

#[test]
fn it_comes_back_whole_and_a_text_that_two_parts_read_is_one_node() {
    let was = super::composed::unsaved();
    let mut p = was.provenance.clone();
    p.label = Some("a label".into());
    p.earlier = vec![json!({"from": "another model", "changed": null})];
    let commit = saved::commit(saved::Parts {
        model: &was.model,
        sections: &was.sections,
        words: &was.words,
        provenance: &p,
    });
    let mut store = knotrail::ordered2::Store::new();
    let at = commit.unwrap().admit(&mut store).unwrap();
    assert_eq!(open(&store, at).unwrap().provenance, p);
    let s = revision(&store, at);
    let sources = s
        .graph
        .nodes()
        .unwrap()
        .into_iter()
        .filter(|n| n.record.label == label::SOURCE);
    assert_eq!(sources.count(), 2, "of {} records", p.records.len());
}

#[test]
fn a_part_without_a_record_and_a_record_without_its_part_are_refused() {
    let whole = provenance(&Sections::default());
    let mut without = whole.clone();
    let base = without.records.remove(BASE).unwrap();
    assert!(refused(&without).contains("nothing says what model learned from"));
    let mut more = whole;
    more.records.insert("slots".into(), base);
    assert!(refused(&more).contains("a record of slots, which the model does not have"));
}

#[test]
fn a_record_says_its_writer_and_names_each_source_by_content() {
    let ok = json!({"writer": "a fit", "sources": [{"path": "a", "sha256": "ab".repeat(32)}], "lines": 4});
    let r = Record::of(&ok).unwrap();
    assert_eq!((r.sources.len(), r.detail.len()), (1, 1));
    for bad in [
        json!({"sources": []}),
        json!({"writer": "a fit"}),
        json!({"writer": "a fit", "sources": [{"path": "a"}]}),
        json!({"writer": "a fit", "sources": [{"path": "a", "sha256": "0"}]}),
        json!({"writer": "a fit", "sources": [{"path": "a", "sha256": "AB".repeat(32)}]}),
    ] {
        assert!(Record::of(&bad).is_err(), "{bad}");
    }
}

#[test]
fn a_saved_model_that_lost_its_provenance_is_refused() {
    let (mut store, at) = stored(&model(), &Sections::default(), &super::small::words());
    let edit = {
        let row = revision(&store, at).graph.row(MODEL_ID).unwrap();
        let mut uses = row.uses().iter();
        let said = uses.find(|u| u.record.label == role::PROVENANCE).unwrap();
        Edit::RemoveEdge(said.id)
    };
    let next = edited(&mut store, at, &[edit]);
    let said = open(&store, next).unwrap_err();
    assert!(matches!(said, Refusal::Provenance(_)), "{said}");
}
