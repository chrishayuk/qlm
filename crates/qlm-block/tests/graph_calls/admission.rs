//! Reissue manifests using Rust and exercise both writing and cold loading.
use super::*;
#[test]
fn late_reference_reads_cannot_hide_a_comparison_behind_identical_exits() {
    use qlm_program::capability::json::{capabilities, capabilities_json, operation_from_json};
    let base = frozen();
    for step in [1, 2] {
        for compare in [0, 1, 2] {
            let mut cfg = base.manifest["config"].clone();
            let mut library = capabilities(&cfg["capabilities"]).unwrap();
            let id = cfg["graph_calls"]["wiring"]["calls"][step]["op"]
                .as_str()
                .unwrap();
            let mut read = cfg["capabilities"]["capabilities"][id].clone();
            read.as_object_mut().unwrap().remove("dependencies");
            read["operations"] = json!([]);
            read["nodes"][0][5] = json!(compare);
            let op = operation_from_json(&read).unwrap();
            let id = library.insert(&op).unwrap();
            cfg["capabilities"]["capabilities"] = capabilities_json(&library).unwrap();
            cfg["graph_calls"]["wiring"]["calls"][step]["op"] = json!(id.to_string());
            let ck = issue_config(&base, cfg);
            let sections = Sections::from_checkpoint(&ck).unwrap();
            let validated = Composition::from_sections(sections, &ck.vocab);
            if compare == 0 {
                assert!(validated.is_ok());
            } else {
                assert!(matches!(validated, Err(e) if e.contains("unbound node read")));
            }
        }
    }
}

#[test]
fn composition_writer_keeps_the_model_and_replaces_only_declared_dependencies() {
    use qlm_block::invoke::scoped::language::write_composition;
    let parent = frozen();
    let dir = std::env::temp_dir().join(format!("graph-write-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let out = dir.join("child");
    let created = "2026-12-25T12:40:00Z";
    let mut graph = variant("serial-control");
    let mut invalid = graph.clone();
    invalid["wiring"]["output"] = json!(999);
    assert!(write_composition(&parent.path, &invalid, &out, created).is_err());
    assert!(!out.exists());
    graph = reversed(graph);
    let id = write_composition(&parent.path, &graph, &out, created).unwrap();
    let child = Checkpoint::open(&out).unwrap();
    assert_ne!(id, parent.id);
    assert_eq!(id, child.id);
    assert_eq!(child.manifest["arrays"], parent.manifest["arrays"]);
    assert_eq!(child.vocab, parent.vocab);
    assert_eq!(child.config("capabilities"), parent.config("capabilities"));
    assert_eq!(child.provenance()["sections_base"], parent.id);
    assert_eq!(child.config("graph_calls"), Some(&graph));
    assert_eq!(
        child.requires().unwrap(),
        ["capabilities/1", "graph-calls/1"]
    );
    let (mut session, text) = opening(&child, 24);
    append(&mut session, &text, "D F B G F A G C");
    scores(&mut session, 1);
    assert_eq!(frozen().id, parent.id);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_noncanonical_library_cannot_publish_an_unloadable_graph() {
    use qlm_block::invoke::scoped::language::write_composition;
    let base = frozen();
    let graph = base.config("graph_calls").unwrap();
    let id = graph["wiring"]["calls"][1]["op"].as_str().unwrap();
    let root = std::env::temp_dir().join(format!("graph-library-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    for register in 0..3 {
        let mut cfg = base.manifest["config"].clone();
        cfg.as_object_mut().unwrap().remove("graph_calls");
        cfg["requires"] = json!(["capabilities/1"]);
        for i in [4, 5] {
            cfg["capabilities"]["capabilities"][id]["nodes"][0][i] = json!(register);
        }
        let parent = root.join(format!("source-{register}"));
        let child = root.join(format!("graph-{register}"));
        let created = "2026-12-25T13:05:00Z";
        qlm_format::write(
            &parent,
            &base.arrays,
            &base.vocab,
            cfg,
            json!({}),
            json!({}),
            created,
        )
        .unwrap();
        let ck = Checkpoint::open(&parent).unwrap();
        assert!(Sections::from_checkpoint(&ck).is_ok());
        let saved = write_composition(&parent, graph, &child, created);
        if register == 0 {
            let id = saved.unwrap();
            let new = Checkpoint::open(&child).unwrap();
            assert_eq!(id, new.id);
            let (session, _) = opening(&new, 24);
            assert!(!waits(&session).demands.is_empty());
        } else {
            assert!(saved
                .unwrap_err()
                .to_string()
                .contains("graph library differs"));
            assert!(!child.exists());
        }
    }
    std::fs::remove_dir_all(root).unwrap();
}
