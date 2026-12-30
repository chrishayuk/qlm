//! What a declaration may be wired over, and what saving it keeps.
use super::*;
use qlm_block::{invoke::scoped::language::compose, saved};

#[test]
fn late_reference_reads_cannot_hide_a_comparison_behind_identical_exits() {
    use qlm_program::capability::json::{capabilities, capabilities_json, operation_from_json};
    for step in [1, 2] {
        for compare in [0, 1, 2] {
            let (mut graph, programs) = (declared(), data()["library"].clone());
            let mut library = capabilities(&programs).unwrap();
            let call = &mut graph["wiring"]["calls"][step]["op"];
            let mut read = programs["capabilities"][call.as_str().unwrap()].clone();
            read.as_object_mut().unwrap().remove("dependencies");
            read["operations"] = json!([]);
            read["nodes"][0][5] = json!(compare);
            let id = library
                .insert(&operation_from_json(&read).unwrap())
                .unwrap();
            *call = json!(id.to_string());
            let mut wider = programs;
            wider["capabilities"] = capabilities_json(&library).unwrap();
            match calling(&wider, &graph) {
                Ok(_) => assert_eq!(compare, 0),
                Err(e) => assert!(
                    compare != 0 && e.to_string().contains("unbound node read"),
                    "{e}"
                ),
            }
        }
    }
}

#[test]
fn another_composition_keeps_the_model_and_replaces_only_declared_dependencies() {
    let parent = frozen();
    let dir = std::env::temp_dir().join(format!("graph-write-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let out = dir.join("child");
    let mut graph = variant("serial-control");
    let mut invalid = graph.clone();
    invalid["wiring"]["output"] = json!(999);
    assert!(compose(&parent, &invalid).is_err());
    graph = reversed(graph);
    let id = compose(&parent, &graph).unwrap().save(&out, MAKER).unwrap();
    let child = saved::open(&out, id).unwrap();
    assert_ne!(child.model.id, parent.model.id);
    assert_eq!(child.model.id, saved::name_of(&id));
    assert_eq!(child.model.readout.w, parent.model.readout.w);
    assert_eq!(child.words, parent.words);
    assert_eq!(child.sections.capabilities, parent.sections.capabilities);
    let earlier = child.provenance.earlier.last().unwrap();
    assert_eq!(earlier["model"], parent.model.id);
    let (mut session, text) = opening(&child, 24);
    append(&mut session, &text, "D F B G F A G C");
    scores(&mut session, 1);
    let (mut alone, text) = opening(&reissue(graph), 24);
    append(&mut alone, &text, "D F B G F A G C");
    let named = |s: &Session| {
        let mut all = receipts(s);
        (all["model"].take(), all["calls"].take())
    };
    let (of, calls) = named(&session);
    assert_eq!(of, child.model.id);
    assert_eq!(calls, named(&alone).1);
    std::fs::remove_dir_all(dir).unwrap();
}

/// The registers of an exit do not matter, so programs that differ in them alone are one program, under one name.
#[test]
fn a_library_written_otherwise_is_saved_in_its_one_form() {
    let graph = declared();
    let id = graph["wiring"]["calls"][1]["op"].as_str().unwrap();
    for register in 0..3 {
        let mut library = data()["library"].clone();
        for i in [4, 5] {
            library["capabilities"][id]["nodes"][0][i] = json!(register);
        }
        let made = calling(&library, &graph).unwrap().unsaved(MAKER).unwrap();
        assert_eq!(made.model.id, frozen().model.id, "register {register}");
        let (session, _) = opening(&made, 24);
        assert!(!waits(&session).demands.is_empty());
    }
}
