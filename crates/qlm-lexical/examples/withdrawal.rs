//! Audit, withdraw and restore one contributing suffix.
use qlm_lexical::{Model, Result};
fn main() -> Result<()> {
    let temp = tempfile::tempdir().map_err(|e| e.to_string())?;
    let db = temp.path().join("lexical.db");
    let docs = include_str!("../fixtures/teaching.txt")
        .lines()
        .cycle()
        .take(100)
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let pin = Model::build(&db, &docs)?;
    let m = Model::open(&db, &pin)?;
    let key = (1..=docs[0].len())
        .flat_map(|i| m.spans_at(0, i).unwrap())
        .find(|e| e.contributes)
        .ok_or("no contributing span")?
        .key;
    let proof = m.audit(&key, 65536)?;
    let off = Model::set_span(&db, &pin, &key, false)?;
    let cut = Model::open(&db, &off)?;
    let next = Model::set_span(&db, &off, &key, true)?;
    let restored = Model::open(&db, &next)?;
    let mut changed = 0;
    for doc in docs.iter().take(10) {
        for i in 0..=doc.len() {
            let p = &doc.as_bytes()[..i];
            let row = m.predict(p)?;
            assert_eq!(row, restored.predict(p)?);
            if row != cut.predict(p)? {
                assert!(p.ends_with(&key));
                changed += 1;
            }
        }
    }
    assert!(changed > 0);
    println!(
        "key {:?}, {} paired checks, {} changed rows, exact restoration",
        key,
        proof.witnesses.len(),
        changed
    );
    Ok(())
}
