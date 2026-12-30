//! What nobody reads. It would be part of the model and change nothing, so no revision that has it opens.
use super::{
    composed::{stage, unsaved},
    occurrences::{frozen, the_read, PROGRAM, RULES},
    programs::joined,
    small::{model, words},
    tools::{edited, open, plus, repoint, revision, stored, way, Whole},
};
use knotrail::{
    ordered2::{Body, EdgeDecl, Edit, Value},
    Id,
};
use qlm_block::{
    saved::{
        revision::Revision,
        schema::{label, role, MODEL_ID, ORIGIN, PORT, WEIGHT},
    },
    Sections,
};

const CONTENT: &str = "content";
const NEW: Id = 1 << 40;

fn alone() -> Whole {
    Whole {
        model: model(),
        sections: Sections::default(),
        words: words(),
    }
}
/// Refuses the model after these edits, and says this.
fn refused(was: &Whole, says: &str, edits: impl Fn(&Revision<'_>) -> Vec<Edit>) {
    let (mut store, at) = stored(&was.model, &was.sections, &was.words);
    let edits = edits(&revision(&store, at));
    let next = edited(&mut store, at, &edits);
    match open(&store, next) {
        Ok(_) => panic!("opened, and should say {says:?}"),
        Err(e) => assert!(e.to_string().contains(says), "{e}, and not {says:?}"),
    }
}
/// The model's readout, used otherwise.
fn readout(
    port: u32,
    weight: f64,
    origin: Id,
    says: &[(&str, Value<'_>)],
) -> impl Fn(&Revision<'_>) -> Vec<Edit> {
    let body = Body::new(role::READOUT, origin, says).unwrap();
    move |s| {
        let row = s.graph.row(MODEL_ID).unwrap();
        let mut uses = row.uses().iter();
        let u = uses.find(|u| u.record.label == role::READOUT).unwrap();
        vec![Edit::ReplaceEdge(EdgeDecl {
            id: u.id,
            target: u.target,
            port,
            weight,
            body: body.clone(),
        })]
    }
}
#[test]
fn a_use_says_only_what_its_reader_asks_for() {
    let was = alone();
    let scale = [("scale", Value::Float(9.))];
    refused(
        &was,
        "the property scale",
        readout(PORT, WEIGHT, ORIGIN, &scale),
    );
    let says = "a port, a weight or an origin";
    refused(&was, says, readout(PORT, 5., ORIGIN, &[]));
    refused(&was, says, readout(3, WEIGHT, ORIGIN, &[]));
    refused(&was, says, readout(PORT, WEIGHT, ORIGIN + 1, &[]));
}
#[test]
fn a_node_that_nothing_uses_is_refused() {
    refused(&alone(), "nothing in the model reads Settings", |_| {
        let body = Body::new(label::SETTINGS, ORIGIN, &[]).unwrap();
        vec![Edit::PutNode(NEW, body)]
    });
}
#[test]
fn a_node_of_another_writer_is_refused() {
    refused(&alone(), "not from the writer of models", |s| {
        let node = s.graph.get(MODEL_ID).unwrap();
        let all: Vec<_> = node.record.properties().collect();
        let body = Body::new(node.record.label, ORIGIN + 6, &all).unwrap();
        vec![Edit::PutNode(MODEL_ID, body)]
    });
}
#[test]
fn a_setting_that_the_attention_does_not_know_is_refused() {
    refused(&alone(), "settings that say more", |s| {
        let settings = s.one(MODEL_ID, role::SETTINGS).unwrap();
        vec![plus(s, settings, "teacher", Value::Uint(3))]
    });
}
#[test]
fn a_part_of_the_numeric_read_without_what_reads_it_is_refused() {
    let was: Whole = unsaved().into();
    let read = |s: &Revision<'_>| s.one(stage(s, "numeric_read"), CONTENT).unwrap();
    refused(&was, "the property tau", |s| {
        vec![plus(s, read(s), "tau", Value::Float(0.5))]
    });
    for role in [
        "similarity",
        "answers",
        "content_words",
        "template_parameters",
    ] {
        refused(&was, &format!("a use as {role}"), |s| {
            let edge = EdgeDecl {
                id: NEW,
                target: NEW,
                port: PORT,
                weight: WEIGHT,
                body: Body::new(role, ORIGIN, &[]).unwrap(),
            };
            let node = Body::new(label::SETTINGS, ORIGIN, &[]).unwrap();
            vec![Edit::PutNode(NEW, node), Edit::InsertEdge(read(s), 0, edge)]
        });
    }
}
/// How many versions a slot keeps, and how a mention finds its entity, are the model's to say: a reader supplies neither.
#[test]
fn slot_rules_that_leave_out_the_versions_or_the_identity_are_refused() {
    let was: Whole = unsaved().into();
    let rules = |s: &Revision<'_>| way(s, stage(s, "slots"), &[CONTENT, "rules"]);
    refused(&was, "max_versions", |s| {
        let id = rules(s);
        let node = s.graph.get(id).unwrap();
        let mut left: Vec<_> = node.record.properties().collect();
        let all = left.len();
        left.retain(|(name, _)| *name != "max_versions");
        assert_eq!(left.len() + 1, all);
        let body = Body::new(node.record.label, ORIGIN, &left).unwrap();
        vec![Edit::PutNode(id, body)]
    });
    refused(&was, "identity", |s| {
        let row = s.graph.row(rules(s)).unwrap();
        let mut uses = row.uses().iter();
        let policy = uses.find(|u| u.record.label == "identity").unwrap();
        vec![Edit::RemoveEdge(policy.id)]
    });
}
#[test]
fn a_program_says_once_what_it_calls_and_nothing_unknown() {
    let was = frozen(PROGRAM);
    let body = |s: &Revision<'_>| {
        let library = s.one(MODEL_ID, role::CAPABILITIES).unwrap();
        s.one(s.uses(library, "program").unwrap()[0], "body")
            .unwrap()
    };
    for (name, says) in [("dependencies", "in two places"), ("teacher", "teacher")] {
        refused(&was, says, |s| {
            vec![plus(s, body(s), name, Value::Text("a stale list"))]
        });
    }
}
#[test]
fn a_graph_call_says_nothing_unknown() {
    let was = joined();
    let payload = |s: &Revision<'_>| way(s, MODEL_ID, &[role::GRAPH_CALLS, role::SETTINGS]);
    let wiring = |s: &Revision<'_>| way(s, payload(s), &["wiring"]);
    let call = |s: &Revision<'_>| way(s, wiring(s), &["calls", "at_000000"]);
    for place in [&payload as &dyn Fn(&Revision<'_>) -> Id, &wiring, &call] {
        refused(&was, "teacher", |s| {
            vec![plus(s, place(s), "teacher", Value::Uint(3))]
        });
    }
}

/// The settings of an occurrence read.
fn settings(s: &Revision<'_>) -> Id {
    s.one(the_read(s), role::SETTINGS).unwrap()
}
#[test]
fn rules_over_another_text_with_other_weights_or_another_veto_are_refused() {
    let was = frozen(RULES);
    refused(&was, "", |s| {
        vec![plus(s, settings(s), "text", Value::Text("words/9"))]
    });
    refused(&was, "", |s| {
        let weights = way(s, settings(s), &["weights"]);
        vec![plus(s, weights, "at_000000", Value::Float(-1.))]
    });
    refused(&was, "", |s| {
        let weights = way(s, settings(s), &["weights"]);
        vec![plus(s, weights, "at_000004", Value::Float(1.))]
    });
    refused(&was, "", |s| {
        vec![plus(s, settings(s), "version", Value::Uint(99))]
    });
    // a word that stops a rule, and is no word of the model
    let vetoed = |s: &Revision<'_>| {
        let rules = s.uses(the_read(s), "rule").unwrap().into_iter();
        let mut with = rules.filter(|r| s.maybe_noted(*r, "unless", "back").unwrap().is_some());
        with.next().unwrap()
    };
    refused(&was, "is no word of this vocabulary", |s| {
        vec![repoint(s, vetoed(s), "unless", 0, settings(s))]
    });
}
#[test]
fn a_program_read_of_another_version_is_refused_by_name() {
    refused(&frozen(PROGRAM), "ProgramRead was saved as 5", |s| {
        vec![plus(s, settings(s), "version", Value::Uint(5))]
    });
}
#[test]
fn stages_that_follow_one_another_in_another_sense_are_refused() {
    refused(&unsaved().into(), "Model was saved as composition/9", |s| {
        vec![plus(
            s,
            MODEL_ID,
            "stages_mean",
            Value::Text("composition/9"),
        )]
    });
    // and a model without stages has nothing to say about them
    refused(&alone(), "the property stages_mean", |s| {
        vec![plus(
            s,
            MODEL_ID,
            "stages_mean",
            Value::Text("composition/1"),
        )]
    });
}
