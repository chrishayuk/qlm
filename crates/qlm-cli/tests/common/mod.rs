//! What the command-line tests share: a synthetic checkpoint in a temporary folder.
use qlm_block::bench_data::{self, Sizes};
use qlm_block::*;
use qlm_format::Array;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::{Command, Output};

pub struct Tmp(pub PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A synthetic base model checkpoint (`base` in the folder): the folder, its path, and the sizes V
/// and V + 1.
pub fn base(tag: &str, first_words: &[&str]) -> (Tmp, PathBuf, usize, usize) {
    let t = Tmp(std::env::temp_dir().join(format!("qlm-cli-{tag}-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&t.0);
    std::fs::create_dir_all(&t.0).unwrap();
    let m = bench_data::model(Sizes::SMALL, false, 3);
    let Embeddings::Dense { data, .. } = &m.embed else {
        unreachable!()
    };
    let (v, d, q1, v1) = (m.v, m.d(), m.address.q1, m.v1());
    let arrays = BTreeMap::from([
        ("ein".to_string(), Array::new(vec![v + 2, d], data.clone())),
        (
            "eq1".to_string(),
            Array::new(vec![v + 2, q1], m.address.eq1.clone()),
        ),
        (
            "m".to_string(),
            Array::new(vec![q1, q1], m.relevance.m.clone()),
        ),
        (
            "bb".to_string(),
            Array::new(vec![4], m.relevance.bb.to_vec()),
        ),
        (
            "w".to_string(),
            Array::new(vec![m.width() + 1, v1], m.readout.w.clone()),
        ),
    ]);
    let b = m.address.bands;
    let cfg = json!({"arm": "F1", "d": d, "dq": q1 - 1, "top": m.top, "bands": [b[0], b[1], b[2]],
        "use_att": true, "use_memory": false, "requires": []});
    // words the CLI's tokeniser keeps whole (runs of letters)
    let mut vocab: Vec<String> = (0..v)
        .map(|i| format!("w{}", char::from(b'a' + (i % 26) as u8)).repeat(1 + i / 26))
        .collect();
    for (w, given) in vocab.iter_mut().zip(first_words) {
        *w = given.to_string();
    }
    let base = t.0.join("base");
    qlm_format::write(&base, &arrays, &vocab, cfg, json!({}), json!({}), "then").unwrap();
    (t, base, v, v1)
}

pub fn qlm(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_qlm"))
        .args(args)
        .output()
        .unwrap()
}

pub fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}
