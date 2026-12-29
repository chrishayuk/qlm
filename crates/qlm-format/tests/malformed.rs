//! Malformed checkpoints and array files are refused with an error, never a panic or a silently
//! different model. Each case starts from a valid checkpoint and breaks one thing; manifest edits
//! re-hash the id so that the check under test (not the id check) is the one that refuses.

mod common;
use common::write;
use qlm_format::native::{config_hash, HASHES, HASH_CONFIG};
use qlm_format::{canonical, npy_bytes, npy_parse, sha256_hex, Array, Checkpoint, ENGINE_REVISION};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

struct Tmp(PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = make_writable(&self.0);
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_writable(p: &Path) -> std::io::Result<()> {
    for e in fs::read_dir(p)? {
        let e = e?.path();
        if e.is_dir() {
            make_writable(&e)?;
        }
        let mut perm = fs::metadata(&e)?.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perm.set_readonly(false);
        fs::set_permissions(&e, perm)?;
    }
    Ok(())
}

/// A valid checkpoint in a fresh directory (made writable so cases can edit it).
fn valid(tag: &str) -> (Tmp, PathBuf) {
    let dir = std::env::temp_dir().join(format!("qlm-format-bad-{tag}-{}", std::process::id()));
    let _ = make_writable(&dir);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let out = dir.join("ck");
    let mut arrays = BTreeMap::new();
    arrays.insert(
        "w".to_string(),
        Array::new(vec![2, 3], vec![1.0, -2.0, 3.5, 0.0, 0.25, 9.0]),
    );
    arrays.insert("b".to_string(), Array::new(vec![3], vec![0.5, 0.0, -1.0]));
    write(
        &out,
        &arrays,
        &BTreeMap::new(),
        &["a".to_string(), "b".to_string()],
        json!({"d": 2}),
        json!({"train": "x"}),
        json!({"producer": "test"}),
        "now",
    )
    .unwrap();
    make_writable(&out).unwrap();
    (Tmp(dir), out)
}

fn manifest(ck: &Path) -> Value {
    serde_json::from_slice(&fs::read(ck.join("manifest.json")).unwrap()).unwrap()
}

/// Rewrite the manifest after `edit`, with a recomputed (valid) checkpoint id.
fn edit_manifest(ck: &Path, edit: impl FnOnce(&mut serde_json::Map<String, Value>)) {
    let mut m = manifest(ck);
    let obj = m.as_object_mut().unwrap();
    edit(obj);
    if let (Some(c), Some(h)) = (
        obj.get("config").cloned(),
        obj["provenance"].get_mut(HASHES),
    ) {
        h[HASH_CONFIG] = config_hash(&c).unwrap().into();
    }
    let body: serde_json::Map<String, Value> = obj
        .iter()
        .filter(|(k, _)| k.as_str() != "checkpoint_id" && k.as_str() != "created")
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let id = sha256_hex(canonical(&Value::Object(body)).unwrap().as_bytes());
    obj.insert("checkpoint_id".into(), id.into());
    fs::write(ck.join("manifest.json"), serde_json::to_vec(&m).unwrap()).unwrap();
}

/// Replace an array file's bytes and its manifest hash (so only the content check remains).
fn replace_array(ck: &Path, name: &str, bytes: &[u8]) {
    fs::write(ck.join(format!("arrays/{name}.npy")), bytes).unwrap();
    let h = sha256_hex(bytes);
    edit_manifest(ck, |m| {
        m["arrays"][name]["sha256"] = h.into();
    });
}

fn refused(ck: &Path, want: &str) {
    match Checkpoint::open(ck) {
        Ok(_) => panic!("opened a malformed checkpoint (expected: {want})"),
        Err(e) => assert!(
            e.to_string().contains(want),
            "error {e:?} does not mention {want:?}"
        ),
    }
}

#[test]
fn the_valid_checkpoint_opens_and_records_the_engine_revision() {
    let (_t, ck) = valid("ok");
    let c = Checkpoint::open(&ck).unwrap();
    assert_eq!(c.provenance()["producer"], "test");
    assert_eq!(c.provenance()["engine_revision"], ENGINE_REVISION);
    assert!(!ENGINE_REVISION.is_empty());
    assert_eq!(c.requires().unwrap(), Vec::<String>::new());
    c.check_requires(&[]).unwrap();
}

#[test]
fn a_given_engine_revision_is_kept() {
    let dir = std::env::temp_dir().join(format!("qlm-format-rev-{}", std::process::id()));
    let _ = make_writable(&dir);
    let _ = fs::remove_dir_all(&dir);
    let _t = Tmp(dir.clone());
    let out = dir.join("ck");
    write(
        &out,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &[],
        json!({}),
        json!({}),
        json!({"engine_revision": "given"}),
        "now",
    )
    .unwrap();
    assert_eq!(
        Checkpoint::open(&out).unwrap().provenance()["engine_revision"],
        "given"
    );
}

#[test]
fn manifest_errors() {
    let cases: Vec<(&str, Box<dyn Fn(&mut serde_json::Map<String, Value>)>, &str)> = vec![
        (
            "format",
            Box::new(|m| {
                m.insert("format".into(), "other".into());
            }),
            "not a qlm-fblock-checkpoint v3",
        ),
        (
            "version",
            Box::new(|m| {
                m.insert("format_version".into(), 4.into());
            }),
            "not a qlm-fblock-checkpoint v3",
        ),
        (
            "novocab",
            Box::new(|m| {
                m.remove("vocab");
            }),
            "lacks vocab",
        ),
        (
            "vocabsize",
            Box::new(|m| {
                m["vocab"]["size"] = 5.into();
            }),
            "shorter than its stated size",
        ),
        (
            "noarrays",
            Box::new(|m| {
                m.remove("arrays");
            }),
            "lacks arrays",
        ),
        (
            "nofile",
            Box::new(|m| {
                m["arrays"]["w"].as_object_mut().unwrap().remove("file");
            }),
            "w: no file",
        ),
        (
            "nosha",
            Box::new(|m| {
                m["arrays"]["w"].as_object_mut().unwrap().remove("sha256");
            }),
            "w: no sha256",
        ),
        (
            "missingfile",
            Box::new(|m| {
                m["arrays"]["w"]["file"] = "arrays/none.npy".into();
            }),
            "none.npy",
        ),
        (
            "escape",
            Box::new(|m| {
                m["arrays"]["w"]["file"] = "../ck/arrays/w.npy".into();
            }),
            "not a relative path inside the checkpoint",
        ),
        (
            "absolute",
            Box::new(|m| {
                m["arrays"]["w"]["file"] = "/etc/hosts".into();
            }),
            "not a relative path inside the checkpoint",
        ),
        (
            "vocabescape",
            Box::new(|m| {
                m["vocab"]["file"] = "../vocab.txt".into();
            }),
            "not a relative path inside the checkpoint",
        ),
        (
            "noshape",
            Box::new(|m| {
                m["arrays"]["w"].as_object_mut().unwrap().remove("shape");
            }),
            "gives no shape",
        ),
        (
            "badshape",
            Box::new(|m| {
                m["arrays"]["w"]["shape"] = json!([2, "3"]);
            }),
            "gives no shape",
        ),
        (
            "shape",
            Box::new(|m| {
                m["arrays"]["w"]["shape"] = json!([3, 2]);
            }),
            "differs from the manifest's",
        ),
        (
            "dtype",
            Box::new(|m| {
                m["arrays"]["w"]["dtype"] = "<f4".into();
            }),
            "dtype",
        ),
    ];
    for (tag, edit, want) in cases {
        let (_t, ck) = valid(tag);
        edit_manifest(&ck, edit);
        refused(&ck, want);
    }
}

#[test]
fn identity_and_content_errors() {
    // id mismatch: edit the manifest without re-hashing
    let (_t, ck) = valid("id");
    let mut m = manifest(&ck);
    m["data"]["train"] = "y".into();
    fs::write(ck.join("manifest.json"), serde_json::to_vec(&m).unwrap()).unwrap();
    refused(&ck, "does not match its checkpoint id");

    let (_t, ck) = valid("noid");
    let mut m = manifest(&ck);
    m.as_object_mut().unwrap().remove("checkpoint_id");
    fs::write(ck.join("manifest.json"), serde_json::to_vec(&m).unwrap()).unwrap();
    refused(&ck, "lacks checkpoint_id");

    let (_t, ck) = valid("json");
    fs::write(ck.join("manifest.json"), b"{not json").unwrap();
    refused(&ck, "manifest.json");

    let (_t, ck) = valid("notobj");
    fs::write(ck.join("manifest.json"), b"[1, 2]").unwrap();
    refused(&ck, "not an object");

    // a changed vocabulary file
    let (_t, ck) = valid("vocab");
    fs::write(ck.join("vocab.txt"), b"a\nc\n").unwrap();
    refused(&ck, "vocab");

    // floats in hashed content
    let (_t, ck) = valid("float");
    let mut m = manifest(&ck);
    m["data"]["t"] = json!(0.5);
    fs::write(ck.join("manifest.json"), serde_json::to_vec(&m).unwrap()).unwrap();
    refused(&ck, "floats are not allowed");

    // no manifest at all
    let (_t, ck) = valid("gone");
    fs::remove_file(ck.join("manifest.json")).unwrap();
    assert!(Checkpoint::open(&ck).is_err());
}

#[test]
fn array_file_errors() {
    let good = npy_bytes(&Array::new(vec![2, 3], vec![0.0; 6]));
    let header_end = 10 + u16::from_le_bytes([good[8], good[9]]) as usize;
    let with_header = |h: &str| {
        let mut h = h.to_string();
        let pad = 64 - (10 + h.len() + 1) % 64;
        h.push_str(&" ".repeat(pad % 64));
        h.push('\n');
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend_from_slice(&(h.len() as u16).to_le_bytes());
        b.extend_from_slice(h.as_bytes());
        b.extend_from_slice(&[0u8; 48]);
        b
    };
    let mut v4 = good.clone();
    v4[6] = 4;
    let cases: Vec<(&str, Vec<u8>, &str)> = vec![
        ("magic", b"NOTNUMPYxxxx".to_vec(), "not a .npy file"),
        ("short", good[..8].to_vec(), "not a .npy file"),
        ("version", v4, "version 4"),
        (
            "header",
            good[..header_end - 5].to_vec(),
            "truncated .npy header",
        ),
        (
            "body",
            good[..good.len() - 8].to_vec(),
            "body holds 40 bytes, shape needs 48",
        ),
        (
            "bigendian",
            with_header("{'descr': '>f8', 'fortran_order': False, 'shape': (2, 3), }"),
            "dtype",
        ),
        (
            "f4",
            with_header("{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }"),
            "dtype",
        ),
        (
            "fortran",
            with_header("{'descr': '<f8', 'fortran_order': True, 'shape': (2, 3), }"),
            "Fortran",
        ),
        (
            "shapetext",
            with_header("{'descr': '<f8', 'fortran_order': False, 'shape': (2, x), }"),
            "shape",
        ),
        (
            "shapeclosed",
            with_header("{'descr': '<f8', 'fortran_order': False, 'shape': ), }"),
            "shape",
        ),
        (
            "shapenonascii",
            with_header("{'descr': '<f8', 'fortran_order': False, 'shape': é2, 3), }"),
            "shape",
        ),
        (
            "overflow",
            with_header(
                "{'descr': '<f8', 'fortran_order': False, 'shape': (4294967296, 4294967296), }",
            ),
            "overflows",
        ),
        (
            "nodescr",
            with_header("{'fortran_order': False, 'shape': (2, 3), }"),
            "lacks descr",
        ),
    ];
    for (tag, bytes, want) in cases {
        let e = npy_parse(&bytes).expect_err(tag);
        assert!(e.to_string().contains(want), "{tag}: {e}");
        let (_t, ck) = valid(&format!("npy-{tag}"));
        replace_array(&ck, "w", &bytes);
        refused(&ck, want);
    }
}

#[test]
fn requires_is_checked() {
    let (_t, ck) = valid("req");
    edit_manifest(&ck, |m| {
        m["config"]["requires"] = json!(["story/1"]);
    });
    let c = Checkpoint::open(&ck).unwrap();
    assert_eq!(c.requires().unwrap(), vec!["story/1".to_string()]);
    let e = c.check_requires(&[]).unwrap_err().to_string();
    assert!(
        e.contains("story/1") && e.contains("does not implement"),
        "{e}"
    );
    c.check_requires(&["story/1"]).unwrap();

    for bad in [json!("story/1"), json!([1]), json!({"a": 1})] {
        let (_t, ck) = valid("reqbad");
        edit_manifest(&ck, |m| {
            m["config"]["requires"] = bad.clone();
        });
        let c = Checkpoint::open(&ck).unwrap();
        assert!(c.requires().is_err());
        assert!(c.check_requires(&["story/1"]).is_err());
    }
}

/// Rewrite the vocabulary file and its manifest hash.
fn replace_vocab(ck: &Path, text: &str) {
    fs::write(ck.join("vocab.txt"), text).unwrap();
    let h = sha256_hex(text.as_bytes());
    edit_manifest(ck, |m| m["vocab"]["sha256"] = h.into());
}

#[test]
fn a_vocabulary_holds_one_word_per_line_and_no_more() {
    for text in ["a\nb\n", "a\nb"] {
        let (_t, ck) = valid("vocab-ok");
        replace_vocab(&ck, text);
        assert_eq!(Checkpoint::open(&ck).unwrap().vocab, ["a", "b"]);
    }
    // an empty vocabulary, as the writer writes it
    let (t, _) = valid("vocab-empty");
    let a = BTreeMap::from([("w".to_string(), Array::new(vec![1], vec![1.0]))]);
    write(
        t.0.join("none"),
        &a,
        &BTreeMap::new(),
        &[],
        json!({}),
        json!({}),
        json!({}),
        "now",
    )
    .unwrap();
    let none = Checkpoint::open(t.0.join("none")).unwrap();
    assert!(none.vocab.is_empty());
    // a word split over two lines shifts every later id: refused, not read as other words
    for text in ["a\nx\nb\n", "a\nb\nc", "a\nb\n\n"] {
        let (_t, ck) = valid("vocab-long");
        replace_vocab(&ck, text);
        refused(&ck, "longer than its stated size");
    }
    for text in ["a", "a\n", ""] {
        let (_t, ck) = valid("vocab-short");
        replace_vocab(&ck, text);
        refused(&ck, "shorter than its stated size");
    }
    // a last word that is empty is a line of its own
    let (_t, ck) = valid("vocab-empty-word");
    replace_vocab(&ck, "a\n\n");
    assert_eq!(Checkpoint::open(&ck).unwrap().vocab, ["a", ""]);
}

fn write_to(out: &Path, array: &str, word: &str, config: Value) -> Result<String, String> {
    let a = Array::new(vec![1], vec![1.0]);
    write(
        out,
        &BTreeMap::from([(array.to_string(), a)]),
        &BTreeMap::new(),
        &["a".to_string(), word.to_string()],
        config,
        json!({}),
        json!({}),
        "now",
    )
    .map_err(|e| e.to_string())
}

fn names(dir: &Path) -> Vec<String> {
    let mut n: Vec<String> = (fs::read_dir(dir).unwrap())
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    n.sort();
    n
}

#[test]
fn a_refused_or_failed_write_leaves_nothing_behind() {
    let (t, _) = valid("writer");
    let before = names(&t.0);
    for (array, word, config, want) in [
        ("../../escaped", "b", json!({}), "not a file name"),
        ("sub/w", "b", json!({}), "not a file name"),
        ("", "b", json!({}), "not a file name"),
        ("w", "b\nc", json!({}), "line end"),
        ("w", "b\r", json!({}), "line end"),
        // refused only once the arrays are written
        ("w", "b", json!({"d": 0.5}), "floats are not allowed"),
    ] {
        let e = write_to(&t.0.join("new"), array, word, config).unwrap_err();
        assert!(e.contains(want), "{e}");
        assert_eq!(names(&t.0), before, "{want}");
    }
    write_to(&t.0.join("new"), "w", "b", json!({})).unwrap();
    Checkpoint::open(t.0.join("new")).unwrap();
}

/// Outputs that differ only after a dot have their own partial directories, also in one process.
#[test]
fn concurrent_writes_do_not_share_a_directory() {
    let (t, _) = valid("concurrent");
    std::thread::scope(|s| {
        for i in 0..8 {
            let out = t.0.join(format!("model.v{i}"));
            s.spawn(move || {
                let w = format!("w{i}");
                let id = write_to(&out, &w, &w, json!({"d": i})).unwrap();
                let ck = Checkpoint::open(&out).unwrap();
                assert_eq!((&ck.id, ck.vocab[1].as_str()), (&id, w.as_str()));
                assert!(ck.array(&w).is_ok());
            });
        }
    });
    assert_eq!(names(&t.0).len(), 9, "no partial directory is left");
}

#[test]
fn array_names_that_one_file_could_hold_are_refused() {
    let (t, _) = valid("case");
    let a = |x| Array::new(vec![1], vec![x]);
    let two = BTreeMap::from([("W".to_string(), a(1.0)), ("w".to_string(), a(2.0))]);
    let e = write(
        t.0.join("two"),
        &two,
        &BTreeMap::new(),
        &["a".to_string()],
        json!({}),
        json!({}),
        json!({}),
        "now",
    );
    assert!(e.unwrap_err().to_string().contains("only in case"));
}

/// A partial directory left by a killed process whose id this one now has is neither used nor
/// removed, and does not stop the write.
#[test]
fn a_leftover_partial_directory_does_not_block_a_write() {
    let (t, _) = valid("leftover");
    let pid = std::process::id();
    let left: Vec<PathBuf> = (0..64)
        .map(|n| t.0.join(format!("new.partial-{pid}-{n}")))
        .collect();
    for d in &left {
        fs::create_dir(d).unwrap();
        fs::write(d.join("theirs"), "x").unwrap();
    }
    write_to(&t.0.join("new"), "w", "b", json!({})).unwrap();
    Checkpoint::open(t.0.join("new")).unwrap();
    assert!(left.iter().all(|d| d.join("theirs").exists()));
    assert_eq!(names(&t.0).len(), 64 + 2, "its own directory is gone");
}

#[test]
fn duplicate_vocabulary_refused_before_write() {
    let (tmp, _) = valid("duplicate-write");
    let out = tmp.0.join("duplicate");
    let error = write(
        &out,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &["a".into(), "a".into()],
        json!({}),
        json!({}),
        json!({}),
        "now",
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("duplicate vocabulary"),
        "{error}"
    );
    assert!(!out.exists());
}

#[test]
fn duplicate_vocabulary_refused_on_open_even_with_valid_hashes() {
    let (_tmp, ck) = valid("duplicate-open");
    let bytes = b"a\na\n";
    fs::write(ck.join("vocab.txt"), bytes).unwrap();
    edit_manifest(&ck, |m| m["vocab"]["sha256"] = sha256_hex(bytes).into());
    refused(&ck, "duplicate vocabulary");
}
