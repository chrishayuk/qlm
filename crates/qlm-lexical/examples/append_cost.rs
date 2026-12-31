//! Measure a single append on the frozen, previously exposed training prefix.
use knotrail::ordered2::{Durability, Repository, Verify};
use qlm_lexical::{Model, Result};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

fn err(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}
fn bytes(dir: &Path) -> std::io::Result<u64> {
    let mut total = 0;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        total += if entry.file_type()?.is_dir() {
            bytes(&entry.path())?
        } else {
            entry.metadata()?.len()
        };
    }
    Ok(total)
}
fn main() -> Result<()> {
    let file = std::env::args()
        .nth(1)
        .ok_or("expected the training stream")?;
    if fs::metadata(&file).map_err(err)?.len() != 88_550_836 {
        return Err("unexpected size".into());
    }
    let raw = fs::read(file).map_err(err)?;
    assert_eq!(
        format!("{:x}", Sha256::digest(&raw)),
        "ca0e7287b59920c4fae29509782b7e4c757c23dc48b36b5ed6c431cd2881061a"
    );
    let docs: Vec<_> = std::str::from_utf8(&raw)
        .map_err(err)?
        .split('\0')
        .take(1001)
        .map(str::to_owned)
        .collect();
    drop(raw);
    let start = Instant::now();
    let cancel = || start.elapsed() > Duration::from_secs(180);
    let dir = tempfile::tempdir().map_err(err)?;
    let db = dir.path().join("model.db");
    let old = Model::build_with(&db, &docs[..1000], &cancel)?;
    let before = bytes(dir.path()).map_err(err)?;
    let t = Instant::now();
    let new = Model::append_with(&db, &old, &docs[1000..], &cancel)?;
    let ms = t.elapsed().as_millis();
    let after = bytes(dir.path()).map_err(err)?;
    let model = Model::open_with(&db, &new, &cancel)?;
    assert_eq!(model.stories(), docs);
    let repo = Repository::open(&db, Durability::Device).map_err(err)?;
    let store = repo.load(Verify::Now).map_err(err)?;
    let a = knotrail_learn::replay::reopen(&store, &old).map_err(err)?;
    let b = knotrail_learn::replay::reopen(&store, &new).map_err(err)?;
    let mut changed = 0;
    for node in b.nodes().map_err(err)? {
        if a.occurrence(node.id).map_err(err)? != Some(node) {
            changed += 1;
        }
    }
    let state = b
        .state()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    println!(
        "{}",
        serde_json::json!({"parent":old,"child":new,"state":state,"nodes":b.counts().map_err(err)?.0,"changed_nodes":changed,"before_bytes":before,"growth_bytes":after-before,"append_ms":ms,"inventory":model.inventory()})
    );
    Ok(())
}
