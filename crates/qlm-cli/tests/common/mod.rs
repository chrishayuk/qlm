//! What the command-line tests share: a synthetic model saved in a temporary folder.
use qlm_block::{
    bench_data::{self, Sizes},
    saved::{self, name_of, provenance::BASE, EntryPoint, Made, Maker},
    Sections,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const LETTERS: usize = 26;

pub struct Tmp(pub PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn record(more: &Value) -> Value {
    let mut record =
        json!({"writer": "test", "sources": [{"path": "none", "sha256": name_of(&[0; 32])}]});
    let more = more.as_object().unwrap().clone();
    record.as_object_mut().unwrap().extend(more);
    record
}

/// A synthetic base model. Its words are ones that the command line's tokeniser keeps whole: runs of letters.
pub fn model(first_words: &[&str]) -> Made {
    let model = bench_data::model(Sizes::SMALL, false, 3);
    let word =
        |i: usize| format!("w{}", char::from(b'a' + (i % LETTERS) as u8)).repeat(1 + i / LETTERS);
    let mut words: Vec<String> = (0..model.v).map(word).collect();
    for (word, given) in words.iter_mut().zip(first_words) {
        *word = given.to_string();
    }
    let mut made = Made {
        model,
        sections: Sections::default(),
        words,
        records: Default::default(),
        population: [1; 32],
        label: None,
        earlier: vec![],
    };
    made.learned(BASE, &record(&json!({}))).unwrap();
    made
}

/// The same model with these parts, whose records also say `more`.
#[allow(dead_code)] // each test program compiles its own copy, and not all of them compose
pub fn with(mut made: Made, sections: Sections, more: &Value) -> Made {
    for part in saved::parts(&sections) {
        made.learned(part, &record(more)).unwrap();
    }
    made.sections = sections;
    made
}

/// Saves it, and names its revision.
pub fn save(made: &Made, to: &Path) -> String {
    let by = Maker {
        by: EntryPoint::PythonBinding,
        engine: [2; 32],
        created: "then",
    };
    name_of(&made.save(to, by).unwrap())
}

pub fn folder(tag: &str) -> Tmp {
    let t = Tmp(std::env::temp_dir().join(format!("qlm-cli-{tag}-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&t.0);
    std::fs::create_dir_all(&t.0).unwrap();
    t
}

/// The synthetic base model saved as `base` in a folder of its own.
#[allow(dead_code)]
pub fn base(tag: &str, first_words: &[&str]) -> (Tmp, PathBuf) {
    let t = folder(tag);
    let path = t.0.join("base");
    save(&model(first_words), &path);
    (t, path)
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
