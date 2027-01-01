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
    let mut touched = BTreeSet::new();
    for raw in [&old, &docs[99]] {
        for len in 1..=16 {
            for window in raw.as_bytes().windows(len) {
                if keys.contains(window) {
                    touched.insert(window);
                }
            }
        }
    }
    // A key is compared with the shorter suffixes that passed. When one of
    // those decisions flips, every recorded extension is measured again.
    let mut order: Vec<_> = keys.iter().collect();
    order.sort_by_key(|k| k.len());
    let mut flipped = BTreeSet::new();
    let (mut gains, mut losses, mut reconsidered, mut inherited) = (0, 0, 0, 0);
    for key in order {
        let extends = (1..key.len()).any(|i| flipped.contains(&key[i..]));
        if !touched.contains(key.as_slice()) && !extends {
            continue;
        }
        reconsidered += 1;
        inherited += usize::from(!touched.contains(key.as_slice()));
        let e = after.audit(key, 65536)?.evidence;
        let was = incumbent.get_mut(key).unwrap();
        gains += usize::from(!was.passes_screen && e.passes_screen);
        losses += usize::from(was.passes_screen && !e.passes_screen);
        if was.passes_screen != e.passes_screen {
            flipped.insert(key.as_slice());
        }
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
        serde_json::json!({"before":before.pin(),"after":after.pin(),"candidates":keys.len(),"reconsidered":reconsidered,"through_shorter_suffix":inherited,"avoided":keys.len()-reconsidered,"gains":gains,"losses":losses,"selective_audit_us":selective_us,"full_audit_us":start.elapsed().as_micros()})
    );
    Ok(())
}
