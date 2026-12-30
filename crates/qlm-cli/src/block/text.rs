//! Text as the training data was prepared (`q-lm/tools/ts_prep.py`), and token ids.

use super::{fail, Loaded};

/// Token ids of `text` by the engine's text layer (ts_prep's tokens; `<unk>` for unknown words,
/// refused without one).
pub(crate) fn ids(l: &Loaded, text: &str) -> Vec<usize> {
    let t = &l.text;
    (t.ids(&t.tokens(text)))
        .unwrap_or_else(|e| fail(&e))
        .into_iter()
        .map(|i| i as usize)
        .collect()
}

pub(crate) fn word(l: &Loaded, i: usize) -> &str {
    if i == l.m.start() {
        "START"
    } else if i == l.m.end() {
        "END"
    } else {
        &l.text.vocab()[i]
    }
}
