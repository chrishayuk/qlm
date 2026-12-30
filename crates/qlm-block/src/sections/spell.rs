//! The open vocabulary: its token extension, character n-gram and spelling read, and the name of the text layer.
use crate::spell::{CharNgram, SpellParams, SpellVocab};

/// The spell section.
#[derive(Clone, Debug, PartialEq)]
pub struct SpellSection {
    pub vocab: SpellVocab,
    /// Shared ([`std::sync::Arc`]): a composition built from these sections holds the same n-gram.
    pub ngram: std::sync::Arc<CharNgram>,
    pub params: SpellParams,
    /// The text layer's name (e.g. "sentences/1").
    pub text: String,
    /// The most spelled words a document may remember (each keeps a key the width of the base vocabulary on
    /// the working graph): the model's declared budget. `None`: bounded by the session's ids only.
    pub max_words: Option<u64>,
}
