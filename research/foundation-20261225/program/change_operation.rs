//! Research fixtures only. Keep each program graph and every observation fixed.
use qlm_format::Checkpoint;
use serde_json::json;
use std::path::PathBuf;

#[test]
fn one_changed_operation_reference() {
    let src = PathBuf::from(std::env::var_os("SUPPLIED").unwrap());
    let out = PathBuf::from(std::env::var_os("VARIANTS").unwrap());
    std::fs::create_dir(&out).unwrap();
    for name in ["serial", "reverse", "inverse", "one", "join", "branch"] {
        let source = Checkpoint::open(src.join(name)).unwrap();
        let original = &source.manifest["config"];
        let mut edit = original.clone();
        let calls = edit["wiring"]["calls"].as_array_mut().unwrap();
        let wire = calls
            .iter()
            .position(|c| c["operands"][0]["input"] == 0)
            .unwrap();
        let next = calls
            .iter()
            .position(|c| c["operands"][0]["step"] == wire)
            .unwrap();
        let root = calls[wire]["op"].clone();
        let successor = calls[next]["op"].clone();
        assert_eq!(
            root,
            "f4e358e43651b4058b717e393f6d3bd979ee05192a1e2230a4cc02474e36994c"
        );
        assert_eq!(
            successor,
            "3c724a92725d01ffd8da92534830d73fa6cfb50316a980609ff41b9d13db5399"
        );
        calls[wire]["op"] = successor;
        for variant in ["control", "single", "restore", "strict", "first-strict"] {
            let mut cfg = match variant {
                "control" | "strict" => original.clone(),
                "restore" => {
                    let swapped = Checkpoint::open(out.join(format!("{name}-single"))).unwrap();
                    let mut restored = swapped.manifest["config"].clone();
                    assert_eq!(restored, edit);
                    restored["wiring"]["calls"][wire]["op"] = root.clone();
                    assert_eq!(restored, *original);
                    restored
                }
                _ => edit.clone(),
            };
            if variant.ends_with("strict") {
                cfg["ordinal"]["absent"] = json!("refuse");
            }
            let dir = out.join(format!("{name}-{variant}"));
            qlm_format::write(
                &dir, &Default::default(), &[], cfg.clone(), json!({}),
                json!({"source":"curriculum001-library","wiring":"supplied-research","source_checkpoint":source.id.to_string(),
                "engine_revision":std::env::var("WRITER_BASE").unwrap(),
                "experiment":"operation-reference/1",
                "fixture_sha256":std::env::var("FIXTURE_SHA").unwrap()}),
                "2026-12-25",
            ).unwrap();
            let check = Checkpoint::open(&dir).unwrap();
            assert_eq!(check.manifest["config"], cfg);
            assert_eq!(
                check.manifest["config"]["capabilities"],
                original["capabilities"]
            );
            assert_ne!(source.id, check.id);
            let baseline = Checkpoint::open(out.join(format!("{name}-control"))).unwrap();
            assert_eq!(
                baseline.id == check.id,
                matches!(variant, "control" | "restore")
            );
            if variant == "restore" {
                assert_eq!(baseline.manifest, check.manifest);
            }
            println!("BINDING|{name}|{variant}|{wire}|{}", check.id);
        }
    }
}
