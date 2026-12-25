//! **Text layer**: text to ids and back, named by the checkpoint (the spell section's `text`).
//!
//! "sentences/1", the layer the research candidates were made with (q-lm-arch
//! `v6/engine_candidate.py` `CandidateBackend.words/encode/decode` under `v6/openvocab.py`
//! `OVBackend.encode/decode`):
//!
//! - **words:** ts_prep's tokenizer ([`qlm_format::text::tokenize`]), with a sentence end
//!   after `.`, `!` or `?` when a word follows (not a closing quote), and after a closing
//!   quote that follows one of them when a word follows;
//! - **encode:** a word is its base id and a sentence end is END (= V). Over a closed
//!   vocabulary a word outside it is `<unk>` (refused without one); over an open vocabulary
//!   ([`SpellVocab`]) it is spelled, `[SPELL, c1, ..., ck, EOW]`;
//! - **decode:** spelled words are reassembled ([`SpellVocab::pieces`]); base ids are joined
//!   with spaces, END as a line break, no space before `.,!?;:%)'` or after `($`; each
//!   `<unk>` of that text is replaced by its spelled word, unless the counts disagree.
//!
//! The layer is lossy (case, spacing); decode(encode(text)) is a normalised text.

use super::{EncodeError, Piece, SpellVocab};
use std::collections::HashMap;

/// The text layer of the research candidates.
pub const SENTENCES_1: &str = "sentences/1";
/// Layers supported by an open spelling vocabulary.
pub const TEXT_LAYERS: &[&str] = &[SENTENCES_1];

/// The word of the row that words outside the vocabulary share.
const UNKNOWN: &str = "<unk>";

/// The shared unknown row that `vocab` names, if it does.
pub(crate) fn unknown_row(vocab: &[String]) -> Option<u32> {
    let at = vocab.iter().position(|w| w == UNKNOWN)?;
    u32::try_from(at).ok()
}

const TERMINAL: [&str; 3] = [".", "!", "?"];
const NO_SPACE_BEFORE: [char; 9] = ['.', ',', '!', '?', ';', ':', '%', ')', '\''];
const NO_SPACE_AFTER: [char; 2] = ['(', '$'];

/// One item of [`TextLayer::words`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextWord {
    Word(String),
    /// A sentence end (END).
    End,
}

/// Text to ids and back over a base vocabulary (ids 0..V-1, END = V), closed or extended by a
/// spell section's [`SpellVocab`].
#[derive(Clone, Debug)]
pub struct TextLayer {
    name: String,
    vocab: Vec<String>,
    index: HashMap<String, u32>,
    unk: Option<u32>,
    /// The row every word outside the vocabulary shares, whether or not text may be encoded to it.
    shared: Option<u32>,
    spell: Option<SpellVocab>,
}

impl TextLayer {
    /// Case-sensitive documents split on ASCII whitespace and punctuation.
    /// Punctuation is retained. END is supplied only on explicit close.
    pub const DOCUMENT_1: &'static str = "document/1";

    /// Resolve the text policy once from model data for every consumer.
    pub fn for_sections(
        vocab: Vec<String>,
        sections: &crate::sections::Sections,
    ) -> Result<Self, String> {
        if sections.graph_calls.is_some() {
            return Self::closed_named(vocab, Self::DOCUMENT_1);
        }
        match &sections.occurrences {
            Some(read) => {
                if let Some(spell) = &sections.spell {
                    if read.rules().is_some() || spell.text != read.text() {
                        return Err("invalid occurrence text layer".into());
                    }
                    read.check_vocab(&vocab)?;
                    return Self::of_checkpoint(vocab, Some(spell));
                }
                read.check_vocab(&vocab)?;
                let mut layer = Self::closed_named(vocab, read.text())?;
                // the rule form binds each new surface; the reuse form leaves one unresolved, on the unknown row
                if read.rules().is_some() {
                    layer.unk = None;
                }
                if layer.name == Self::DOCUMENT_1 {
                    layer.shared = layer.id(crate::occurrence::RESIDUAL);
                }
                Ok(layer)
            }
            None => Self::of_checkpoint(vocab, sections.spell.as_ref()),
        }
    }

    /// A closed vocabulary: a word outside it is `<unk>`.
    pub fn closed(vocab: Vec<String>) -> Result<Self, String> {
        Self::closed_named(vocab, SENTENCES_1)
    }

    /// Document vocabulary expansion precedes encoding. An unbound surface
    /// must refuse rather than taking a shared unknown row.
    pub fn closed_named(vocab: Vec<String>, name: &str) -> Result<Self, String> {
        if !matches!(name, SENTENCES_1 | Self::DOCUMENT_1) {
            return Err(format!("unsupported closed text layer {name:?}"));
        }
        if vocab.len() >= u32::MAX as usize {
            return Err(format!(
                "a vocabulary of {} words does not fit 32-bit ids",
                vocab.len()
            ));
        }
        qlm_format::text::check_unique_vocabulary(&vocab)?;
        let index: HashMap<String, u32> = vocab
            .iter()
            .enumerate()
            .map(|(i, w)| (w.clone(), i as u32))
            .collect();
        let shared = index.get(UNKNOWN).copied();
        let unk = shared.filter(|_| name != Self::DOCUMENT_1);
        Ok(TextLayer {
            name: name.to_string(),
            vocab,
            index,
            unk,
            shared,
            spell: None,
        })
    }

    /// An open vocabulary: layer `name` over `vocab` extended by `spell` (whose base is V + 1
    /// and whose unknown token is the vocabulary's `<unk>`).
    pub fn open(vocab: Vec<String>, spell: SpellVocab, name: &str) -> Result<Self, String> {
        if !TEXT_LAYERS.contains(&name) {
            return Err(format!(
                "text layer {name:?}: the engine implements {TEXT_LAYERS:?}"
            ));
        }
        let mut t = Self::closed(vocab)?;
        if spell.base != t.vocab.len() + 1 {
            return Err(format!(
                "spell base {} is not the vocabulary's {} words plus END",
                spell.base,
                t.vocab.len()
            ));
        }
        if t.unk != Some(spell.unk) {
            return Err(format!(
                "spell section unknown token {} is not the vocabulary's <unk>",
                spell.unk
            ));
        }
        t.name = name.to_string();
        t.spell = Some(spell);
        Ok(t)
    }

    /// The layer of a checkpoint: open with a spell section (named by its `text`), else closed.
    pub fn of_checkpoint(
        vocab: Vec<String>,
        spell: Option<&crate::sections::SpellSection>,
    ) -> Result<Self, String> {
        match spell {
            Some(s) => Self::open(vocab, s.vocab.clone(), &s.text),
            None => Self::closed(vocab),
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    /// The base vocabulary, in id order.
    pub fn vocab(&self) -> &[String] {
        &self.vocab
    }
    /// The sentence end id (V).
    pub fn end(&self) -> u32 {
        self.vocab.len() as u32
    }
    /// The base's unknown token, if it has one.
    pub fn unk(&self) -> Option<u32> {
        self.unk
    }
    /// The row that every word outside the vocabulary shares, if there is one: it says which word it was of none.
    /// The one definition of it ([`crate::lexical`]); unlike [`Self::unk`], it is named also where the policy
    /// refuses to encode to it.
    pub fn shared_unknown(&self) -> Option<u32> {
        self.shared
    }
    /// The open vocabulary's token extension, if open.
    pub fn spell_vocab(&self) -> Option<&SpellVocab> {
        self.spell.as_ref()
    }
    /// Ids the layer encodes to: V + 1 (closed) or the extended vocabulary's size (open).
    pub fn n_ids(&self) -> usize {
        self.spell
            .as_ref()
            .map_or(self.vocab.len() + 1, SpellVocab::len)
    }
    /// The base id of a word, if the vocabulary holds it.
    pub fn id(&self, word: &str) -> Option<u32> {
        self.index.get(word).copied()
    }

    /// Lexical surfaces before any END markers.
    pub fn tokens(&self, text: &str) -> Vec<String> {
        if self.name == Self::DOCUMENT_1 {
            document_tokens(text)
        } else {
            qlm_format::text::tokenize(text)
        }
    }

    /// The words of `text` with its sentence ends.
    pub fn words(&self, text: &str) -> Vec<TextWord> {
        if self.name == Self::DOCUMENT_1 {
            self.tokens(text).into_iter().map(TextWord::Word).collect()
        } else {
            sentence_words(text)
        }
    }

    /// Base ids of words (no spelling, no sentence ends): a word outside the vocabulary is
    /// `<unk>`, refused without one.
    pub fn ids<S: AsRef<str>>(&self, words: &[S]) -> Result<Vec<u32>, String> {
        words
            .iter()
            .map(|w| self.closed_id(w.as_ref()).map_err(|e| e.to_string()))
            .collect()
    }

    fn closed_id(&self, w: &str) -> Result<u32, EncodeError> {
        self.id(w)
            .or(self.unk)
            .ok_or_else(|| EncodeError::MissingUnknown(w.to_owned()))
    }

    /// The same vocabulary decision for prepared sentences and live text.
    /// Each caller owns its sentence boundaries. Prepared words are already
    /// segmented and must never be tokenized again.
    pub(crate) fn append_word(&self, word: &str, out: &mut Vec<u32>) -> Result<(), EncodeError> {
        match &self.spell {
            Some(sv) => match self.id(word) {
                Some(i) if Some(i) != self.unk => out.push(i),
                _ => out.extend(sv.spell(word)?),
            },
            None => out.push(self.closed_id(word)?),
        }
        Ok(())
    }

    pub(crate) fn into_vocab(self) -> Vec<String> {
        self.vocab
    }

    /// Close the final open unit exactly once, including for training.
    pub fn encode_document(&self, text: &str) -> Result<Vec<u32>, EncodeError> {
        let mut ids = self.encode(text)?;
        if ids.last() != Some(&self.end()) {
            ids.push(self.end());
        }
        Ok(ids)
    }

    /// Encode the observed prefix using the checkpoint's boundary policy.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, EncodeError> {
        let mut out = Vec::new();
        for w in self.words(text) {
            let w = match w {
                TextWord::End => {
                    out.push(self.end());
                    continue;
                }
                TextWord::Word(w) => w,
            };
            self.append_word(&w, &mut out)?;
        }
        Ok(out)
    }

    /// Refuse out-of-range ids before interpreting spelling controls.
    /// Valid unfinished spellings can occur at generation limits.
    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        let size = self.n_ids();
        let bad: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&t| t as usize >= size)
            .take(5)
            .collect();
        if !bad.is_empty() {
            return Err(format!(
                "ids {bad:?} are outside 0..{size} (END = {})",
                self.end()
            ));
        }
        let Some(sv) = &self.spell else {
            return Ok(base_decode(&self.vocab, ids));
        };
        let unk = sv.unk;
        let (mut base, mut spelled) = (Vec::new(), Vec::new());
        for p in sv.pieces(ids) {
            match p {
                Piece::Base(t) => {
                    if t == unk {
                        spelled.push(None);
                    }
                    base.push(t);
                }
                Piece::Spelled(w) => {
                    base.push(unk);
                    spelled.push(Some(w));
                }
            }
        }
        let text = base_decode(&self.vocab, &base);
        let parts: Vec<&str> = text.split("<unk>").collect();
        if parts.len() != spelled.len() + 1 {
            return Ok(text);
        }
        let mut out = String::with_capacity(text.len());
        out.push_str(parts[0]);
        for (s, p) in spelled.iter().zip(&parts[1..]) {
            out.push_str(s.as_deref().unwrap_or("<unk>"));
            out.push_str(p);
        }
        Ok(out)
    }
}

/// Case-sensitive lexical units. Each ASCII punctuation mark is a symbol.
fn document_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut word = String::new();
    for ch in text.chars().chain([' ']) {
        if ch.is_ascii_whitespace() || ch.is_ascii_punctuation() {
            if !word.is_empty() {
                out.push(std::mem::take(&mut word));
            }
            if ch.is_ascii_punctuation() {
                out.push(ch.to_string());
            }
        } else {
            word.push(ch);
        }
    }
    out
}

/// The words of `text` with a sentence end after `.`, `!` or `?` when a word other than a
/// closing quote follows, and after a quote that follows one of them when a word follows.
pub fn sentence_words(text: &str) -> Vec<TextWord> {
    let ws = qlm_format::text::tokenize(text);
    let mut out = Vec::with_capacity(ws.len() + ws.len() / 8);
    for (i, w) in ws.iter().enumerate() {
        let next = ws.get(i + 1);
        let end = if TERMINAL.contains(&w.as_str()) {
            next.is_some_and(|n| n != "\"")
        } else {
            w == "\"" && i > 0 && TERMINAL.contains(&ws[i - 1].as_str()) && next.is_some()
        };
        out.push(TextWord::Word(w.clone()));
        if end {
            out.push(TextWord::End);
        }
    }
    out
}

/// Base ids (each in 0..=V, END = V) to text: words joined with spaces, END a line break with
/// the spaces beside it dropped, no space before `.,!?;:%)'` or after `($`.
fn base_decode(vocab: &[String], ids: &[u32]) -> String {
    let end = vocab.len() as u32;
    let words: Vec<&str> = ids
        .iter()
        .map(|&i| {
            if i == end {
                "\n"
            } else {
                vocab[i as usize].as_str()
            }
        })
        .collect();
    let text = words
        .join(" ")
        .replace(" \n ", "\n")
        .replace(" \n", "\n")
        .replace("\n ", "\n");
    no_space_after(&no_space_before(&text))
}

/// Drops the space of each " X" with X in [`NO_SPACE_BEFORE`] (left to right, non-overlapping).
fn no_space_before(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c == ' ' && it.peek().is_some_and(|n| NO_SPACE_BEFORE.contains(n)) {
            continue;
        }
        out.push(c);
    }
    out
}

/// Drops the space of each "X " with X in [`NO_SPACE_AFTER`] (left to right, non-overlapping).
fn no_space_after(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        out.push(c);
        if NO_SPACE_AFTER.contains(&c) && it.peek() == Some(&' ') {
            it.next();
        }
    }
    out
}

#[cfg(test)]
#[path = "text_tests.rs"]
mod tests;
