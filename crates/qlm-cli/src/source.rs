//! Validate a bounded UTF-8 input and emit its exact graph reconstruction.
use qlm_block::compose::source::SourceText;
use std::io::{Read, Write};

pub fn main(args: &[String]) {
    let [limit] = args else {
        super::fail("usage: qlm source-check MAX_BYTES < input")
    };
    let limit = limit
        .parse::<usize>()
        .unwrap_or_else(|_| super::fail("invalid byte limit"));
    let mut bytes = vec![];
    std::io::stdin()
        .take((limit as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .unwrap_or_else(|e| super::fail(&e.to_string()));
    let text = SourceText::from_utf8(&bytes, limit)
        .and_then(|doc| doc.decode())
        .unwrap_or_else(|e| super::fail(&format!("{e:?}")));
    if text.as_bytes() != bytes {
        super::fail("source reconstruction differs")
    }
    std::io::stdout()
        .write_all(text.as_bytes())
        .unwrap_or_else(|e| super::fail(&e.to_string()));
}
