//! A model saved in a folder of its own and opened from there: what any reader of a saved model gets.
use qlm_block::{
    saved::{
        self,
        provenance::{Provenance, Record, Source, BASE},
        Opened, Parts,
    },
    Model, Sections,
};
use serde_json::json;
use std::{
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

pub const NOBODY: &str = "a test";

/// An empty folder that is removed with its content at the end.
pub struct Dir(pub PathBuf);
impl Dir {
    pub fn new(name: &str) -> Self {
        static MADE: AtomicUsize = AtomicUsize::new(0);
        let one = MADE.fetch_add(1, Ordering::Relaxed);
        let name = format!("qlm-saved-{name}-{}-{one}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        Dir(dir)
    }
    pub fn file(&self) -> PathBuf {
        self.0.join("model.kt")
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A record for every part. They all read one text, and the base model another one too.
pub fn provenance(sections: &Sections) -> Provenance {
    let source = |path: &str, byte| Source {
        path: path.into(),
        sha256: [byte; 32],
    };
    let record = |sources| Record {
        writer: NOBODY.into(),
        sources,
        detail: json!({"lines": 3, "share": 0.5})
            .as_object()
            .unwrap()
            .clone(),
    };
    let all = source("all.txt", 1);
    let above = saved::parts(sections).into_iter();
    let mut records: std::collections::BTreeMap<_, _> = above
        .map(|part| (part.to_string(), record(vec![all.clone()])))
        .collect();
    records.insert(BASE.into(), record(vec![source("base.txt", 2), all]));
    Provenance {
        engine_revision: "a test".into(),
        engine: [3; 32],
        entry_point: "test".into(),
        created: "2026-12-30T00:00:00Z".into(),
        population: [4; 32],
        label: None,
        records,
        earlier: vec![],
    }
}

/// The model after saving and opening it.
pub fn reopened(model: &Model, sections: &Sections, words: &[String]) -> saved::Result<Opened> {
    let dir = Dir::new("reopened");
    let provenance = &provenance(sections);
    let parts = Parts {
        model,
        sections,
        words,
        provenance,
    };
    let pin = saved::save(parts, &dir.file())?;
    saved::open(&dir.file(), pin)
}
