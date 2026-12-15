//! `qlm info`: the checkpoint's arrays and which part reads each, recorded by the loaders.
mod common;
use common::*;
use qlm_format::{Array, Checkpoint};
use serde_json::Value;

fn info(path: &std::path::Path) -> Value {
    let out = qlm(&["info", path.to_str().unwrap(), "--json"]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn every_array_of_a_base_checkpoint_is_read_by_the_base_model() {
    let (_t, base, _, _) = base("info-base", &[]);
    let r = info(&base);
    assert_eq!(r["schema"], "qlm.introspect/1");
    assert_eq!(r["source"], "checkpoint");
    let ck = Checkpoint::open(&base).unwrap();
    assert_eq!(r["checkpoint_id"], ck.id.as_str());
    assert_eq!(r["arrays"], ck.arrays.len());
    let bytes: u64 = ck.arrays.values().map(|a| 8 * a.data.len() as u64).sum();
    assert_eq!(r["bytes"], bytes);
    assert_eq!(r["unread"]["arrays"], 0);
    for a in r["array_detail"].as_array().unwrap() {
        assert_eq!(a["read_by"], serde_json::json!(["base"]), "{a}");
    }
    assert_eq!(r["components"][0]["name"], "base");
    assert_eq!(r["components"][0]["bytes"], bytes);
}

#[test]
fn an_array_no_part_reads_is_listed_as_unread_and_the_summary_names_it() {
    let (t, base, _, _) = base("info-unread", &[]);
    let ck = Checkpoint::open(&base).unwrap();
    let mut arrays = ck.arrays.clone();
    arrays.insert("stray".into(), Array::new(vec![3, 2], vec![0.5; 6]));
    let with = t.0.join("with-stray");
    qlm_format::write(
        &with,
        &arrays,
        &ck.vocab,
        ck.manifest["config"].clone(),
        serde_json::json!({}),
        serde_json::json!({}),
        "then",
    )
    .unwrap();
    let r = info(&with);
    assert_eq!(r["unread"]["arrays"], 1);
    assert_eq!(r["unread"]["bytes"], 48);
    assert_eq!(r["unread"]["list"][0]["name"], "stray");
    assert_eq!(r["unread"]["list"][0]["shape"], serde_json::json!([3, 2]));
    let out = qlm(&["info", with.to_str().unwrap()]);
    assert!(out.status.success());
    let s = text(&out.stdout);
    assert!(s.contains("unread     0.0 MB in 1 arrays"), "{s}");
    assert!(s.contains("stray"), "{s}");
}

#[test]
fn a_missing_checkpoint_or_extra_argument_is_refused() {
    let out = qlm(&["info", "/nonexistent/qlm-info-ck"]);
    assert!(!out.status.success());
    let out = qlm(&["info"]);
    assert!(!out.status.success());
    assert!(text(&out.stderr).contains("qlm info CKPT"));
}

#[test]
fn the_registered_name_comes_from_the_registry_matched_by_checkpoint_id() {
    let (t, base, _, _) = base("info-registry", &[]);
    let id = Checkpoint::open(&base).unwrap().id;
    let reg = t.0.join("registry");
    std::fs::create_dir_all(reg.join("models")).unwrap();
    let entry =
        format!("[model]\nstate = \"research\"\n[checkpoint]\nid = \"{id}\"\npath = \"x\"\n");
    std::fs::write(reg.join("models/MY-MODEL.toml"), &entry).unwrap();
    std::fs::write(
        reg.join("models/OTHER.toml"),
        "[checkpoint]\nid = \"0123\"\n",
    )
    .unwrap();
    std::fs::write(reg.join("models/notes.txt"), "not an entry").unwrap();
    let out = qlm(&[
        "info",
        base.to_str().unwrap(),
        "--registry",
        reg.to_str().unwrap(),
        "--json",
    ]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    let r: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(r["model"]["name"], "MY-MODEL");
    assert_eq!(r["model"]["name_source"], "registry");
    assert_eq!(r["registry"]["source"], "registry");
    assert_eq!(r["registry"]["entries"].as_array().unwrap().len(), 1);
    assert_eq!(r["registry"]["entries"][0]["file"], "models/MY-MODEL.toml");
    assert_eq!(
        r["registry"]["entries"][0]["entry"]["model"]["state"],
        "research"
    );
    assert_eq!(
        r["registry"]["entries"][0]["entry"]["checkpoint"]["id"],
        id.as_str()
    );
    let s = text(
        &qlm(&[
            "info",
            base.to_str().unwrap(),
            "--registry",
            reg.to_str().unwrap(),
        ])
        .stdout,
    );
    assert!(s.starts_with("model      MY-MODEL  (registry)"), "{s}");
    // without a registry: no name, and nothing from a registry
    let r = info(&base);
    assert!(r["model"]["name"].is_null());
    assert!(r.get("registry").is_none());
    // a registry entry that cannot be read is refused, not skipped
    std::fs::write(reg.join("models/BROKEN.toml"), "[checkpoint\nid = ").unwrap();
    let out = qlm(&[
        "info",
        base.to_str().unwrap(),
        "--registry",
        reg.to_str().unwrap(),
    ]);
    assert!(!out.status.success());
    assert!(
        text(&out.stderr).contains("BROKEN.toml"),
        "{}",
        text(&out.stderr)
    );
    // a folder that is not a registry is refused
    let out = qlm(&[
        "info",
        base.to_str().unwrap(),
        "--registry",
        t.0.to_str().unwrap(),
    ]);
    assert!(!out.status.success());
}
