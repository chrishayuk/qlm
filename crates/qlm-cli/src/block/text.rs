//! Text as the training data was prepared (`q-lm/tools/ts_prep.py`), and token ids.

use super::{fail, Loaded};

pub use qlm_format::text::tokenize;

pub(crate) fn ids(l: &Loaded, text: &str) -> Vec<usize> {
    let unk = l.index.get("<unk>").copied();
    tokenize(text)
        .iter()
        .map(|w| {
            l.index.get(w).copied().or(unk).unwrap_or_else(|| {
                fail(&format!(
                    "{w:?} is not in the vocabulary (and it has no <unk>)"
                ))
            })
        })
        .collect()
}

pub(crate) fn word(l: &Loaded, i: usize) -> &str {
    if i == l.m.start() {
        "START"
    } else if i == l.m.end() {
        "END"
    } else {
        &l.ck.vocab[i]
    }
}
