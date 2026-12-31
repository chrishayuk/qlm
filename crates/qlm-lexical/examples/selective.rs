//! Exact single-check-story invalidation test. Both full fits are independent controls.
use qlm_lexical::{Model, Result};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};
fn main() -> Result<()> {
    let mut docs = include_str!("../fixtures/teaching.txt")
        .lines()
        .cycle()
        .take(100)
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let tmp = tempfile::tempdir().map_err(|e| e.to_string())?;
    let build = |name: &str, observations: &[String]| -> Result<Model> {
        let path = tmp.path().join(name);
        let pin = Model::build(&path, observations)?;
        Model::open(&path, &pin)
    };
    let before = build("before", &docs)?;
    let old = docs[99].clone();
    docs[99] = "Ada took the boat and went home.".to_string();
    let after = build("after", &docs)?;
    let mut keys = BTreeSet::new();
    for (i, doc) in docs[..80].iter().enumerate() {
        for end in 1..=doc.len() {
            for e in after.spans_at(i, end)? {
                keys.insert(e.key);
            }
        }
    }
    assert_eq!(before.inventory().0, keys.len());
    assert_eq!(after.inventory().0, keys.len());
    let mut incumbent = BTreeMap::new();
    for key in &keys {
        incumbent.insert(key.clone(), before.evidence(key).ok_or("old key")?);
    }
    let start = Instant::now();
    let mut changed = BTreeSet::new();
    for raw in [&old, &docs[99]] {
        for len in 1..=16 {
            for window in raw.as_bytes().windows(len) {
                if keys.contains(window) {
                    changed.insert(window);
                }
            }
        }
    }
    let mut gains = 0;
    let mut losses = 0;
    for key in &changed {
        let e = after.audit(key, 65536)?.evidence;
        let was = incumbent.get_mut(*key).unwrap();
        gains += usize::from(!was.passes_screen && e.passes_screen);
        losses += usize::from(was.passes_screen && !e.passes_screen);
        *was = e;
    }
    let selective_us = start.elapsed().as_micros();
    let start = Instant::now();
    for key in &keys {
        let a = after.audit(key, 65536)?;
        assert_eq!(a.evidence, incumbent[key]);
    }
    println!(
        "{}",
        serde_json::json!({"before":before.pin(),"after":after.pin(),"candidates":keys.len(),"reconsidered":changed.len(),"avoided":keys.len()-changed.len(),"gains":gains,"losses":losses,"selective_audit_us":selective_us,"full_audit_us":start.elapsed().as_micros()})
    );
    Ok(())
}
