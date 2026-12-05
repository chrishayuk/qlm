//! Story checkpoints for tests: a small sentence model with a story section, written after an edit.

use qlm_block::*;
use qlm_format::{write, Array, Checkpoint};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

pub fn tmp(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("qlm-story-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Write a sentence model with `mem` as its story section, after `edit`.
pub fn checkpoint(
    dir: &std::path::Path,
    m: &Model,
    mem: &StoryMemory,
    edit: impl FnOnce(&mut Value, &mut BTreeMap<String, Array>),
) -> std::path::PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let Embeddings::Dense { data, .. } = &m.embed else {
        unreachable!()
    };
    let d = m.d();
    let mut ar = BTreeMap::new();
    ar.insert("ein".into(), Array::new(vec![m.v + 2, d], data.clone()));
    ar.insert(
        "eq1".into(),
        Array::new(vec![m.v + 2, m.address.q1], m.address.eq1.clone()),
    );
    ar.insert(
        "m".into(),
        Array::new(vec![m.address.q1, m.address.q1], m.relevance.m.clone()),
    );
    ar.insert("bb".into(), Array::new(vec![4], m.relevance.bb.to_vec()));
    ar.insert(
        "w".into(),
        Array::new(vec![m.width() + 1, m.v1()], m.readout.w.clone()),
    );
    let mut cfg = json!({"arm": "F1", "d": d, "dq": m.address.q1 - 1, "top": 4, "bands": [1, 3, 7], "use_att": true, "use_memory": false, "requires": ["story/1"]});
    let (sec, arrays) = mem.to_checkpoint();
    cfg["story"] = sec;
    ar.extend(arrays);
    edit(&mut cfg, &mut ar);
    let vocab: Vec<String> = (0..m.v).map(|i| format!("w{i}")).collect();
    let out = dir.join(format!("ck-{}", N.fetch_add(1, Ordering::SeqCst)));
    write(&out, &ar, &vocab, cfg, json!({}), json!({}), "test").unwrap();
    out
}

pub fn load(p: std::path::PathBuf) -> qlm_format::Result<Model> {
    Model::from_checkpoint(&Checkpoint::open(p).unwrap())
}
