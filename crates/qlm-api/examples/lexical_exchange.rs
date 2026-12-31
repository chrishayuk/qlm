//! Exchange the actual Core repository and any pack files between hosts.
//! Run with DB to write and reopen, or DB PIN to verify without refitting.
use qlm_api::{
    foundation2::{Model, Result},
    sha256,
};
use std::path::Path;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !matches!(args.len(), 1 | 2) {
        return Err("expected DB [PIN]".into());
    }
    let db = Path::new(&args[0]);
    let mut stories = include_str!("../../../examples/data/vocabulary.txt")
        .lines()
        .cycle()
        .take(100)
        .map(str::to_string)
        .collect::<Vec<_>>();
    stories.push("A\0A\tCafé\r\n茶 🐦".into());
    let pin = match args.get(1) {
        Some(pin) => pin.clone(),
        None => Model::fit(db, &stories, &|| false)?,
    };
    let m = Model::open(db, &pin, &|| false)?;
    if m.stories() != stories {
        return Err("observation drift".into());
    }
    let mut receipt = Vec::new();
    for story in (0..10).chain([100]) {
        let s = &stories[story];
        for occ in m.words(story)? {
            receipt.extend_from_slice(m.resolve(&occ)?);
            receipt.extend_from_slice(occ.identity.as_bytes());
        }
        for i in 0..=s.len() {
            for p in m.predict(&s.as_bytes()[..i])? {
                receipt.extend(p.to_le_bytes());
            }
        }
        receipt.extend(m.score(s, &|| false)?.bits.to_le_bytes());
    }
    let audit = m.audit(b"un", 100, &|| false)?;
    if !audit.evidence.contributes {
        return Err("lost span".into());
    }
    receipt.extend(audit.evidence.gain.to_le_bytes());
    println!("{pin} {}", sha256(&receipt));
    Ok(())
}
