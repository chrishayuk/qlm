//! An educational comparison of whole words and overlapping byte intervals.
use qlm_lexical::{Model, Result};
fn main() -> Result<()> {
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let path = dir.path().join("pages.db");
    let docs = vec!["Café Cafe\u{301}\t猫\0\r\nAda Ada".to_owned(); 10];
    let pin = Model::build(&path, &docs)?;
    let m = Model::open(&path, &pin)?;
    for w in m.words(0)? {
        let surface = std::str::from_utf8(m.resolve(&w)?).map_err(|e| e.to_string())?;
        println!(
            "{:?} [{}..{}) {} recorded suffixes",
            surface,
            w.start,
            w.end,
            m.spans_at(0, w.end)?.len()
        );
    }
    assert_eq!(m.stories(), docs);
    Ok(())
}
