//! **Text**: the model's text layer ([`TextLayer`]: text to ids and back under a named layer, "sentences/1" or
//! "document/1", over a closed vocabulary) and the one tokenizer of the engine.
//!
//! The open vocabulary (a word outside the vocabulary spelled character by character) was retired on 2026-12-30
//! (docs/release/retirement.md). A word outside a closed vocabulary is `<unk>`, refused without one.

mod text;
mod tokenize;

pub(crate) use text::unknown_row;
pub use text::{sentence_words, TextLayer, TextWord, SENTENCES_1};
pub use tokenize::{check_unique_vocabulary, tokenize};

/// A word the vocabulary cannot represent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeError {
    MissingUnknown(String),
}

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingUnknown(w) => {
                write!(f, "{w:?} is not in the vocabulary, which has no <unk>")
            }
        }
    }
}

impl std::error::Error for EncodeError {}
