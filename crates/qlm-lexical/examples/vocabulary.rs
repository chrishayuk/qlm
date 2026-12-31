//! Follow an invented identity from an untrained prompt to an acquired observation.
use qlm_lexical::{Model, Result};
fn main() -> Result<()> {
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let path = dir.path().join("lexical.db");
    let docs = include_str!("../fixtures/teaching.txt")
        .lines()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let pin = Model::build(&path, &docs)?;
    let before = Model::open(&path, &pin)?;
    let novel = "flibberwock";
    let words = before.prompt_words("flibberwock flibberwock")?;
    assert_ne!(words[0], words[1]);
    assert_eq!(words[0].identity, words[1].identity);
    let child = Model::append(&path, &pin, &[format!("A {novel} appeared.")])?;
    let after = Model::open(&path, &child)?;
    let acquired = after.words(docs.len())?.remove(1);
    assert_eq!(acquired.identity, words[0].identity);
    assert_eq!(after.resolve(&acquired)?, novel.as_bytes());
    assert_eq!(Model::open(&path, &pin)?.stories(), docs);
    println!(
        "{} at story {} [{}..{})",
        acquired.identity, acquired.story, acquired.start, acquired.end
    );
    Ok(())
}
