//! **Text layer**: text to ids and back, named by the checkpoint (the spell section's `text`).
//!
//! "sentences/1", the layer the research candidates were made with (q-lm-arch
//! `v6/engine_candidate.py` `CandidateBackend.words/encode/decode` under `v6/openvocab.py`
//! `OVBackend.encode/decode`):
//!
//! - **words:** the checkpoint's segmentation ([`qlm_format::text::tokenize_with`]; ts_prep's, `text/1`, for a
//!   checkpoint without a segmentation section), with a sentence end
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

use crate::sections::SegmentationSection;

use super::{Piece, SpellVocab};
use std::collections::HashMap;

/// The text layer of the research candidates.
pub const SENTENCES_1: &str = "sentences/1";
/// The text layers the engine implements.
pub const TEXT_LAYERS: &[&str] = &[SENTENCES_1];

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
    spell: Option<SpellVocab>,
    /// How text is cut into words: checkpoint data (`text/1` without a segmentation section).
    segmentation: SegmentationSection,
}

impl TextLayer {
    /// A closed vocabulary: a word outside it is `<unk>` (its last occurrence if repeated).
    pub fn closed(vocab: Vec<String>) -> Result<Self, String> {
        if vocab.len() >= u32::MAX as usize {
            return Err(format!(
                "a vocabulary of {} words does not fit 32-bit ids",
                vocab.len()
            ));
        }
        let index: HashMap<String, u32> = vocab
            .iter()
            .enumerate()
            .map(|(i, w)| (w.clone(), i as u32))
            .collect();
        let unk = index.get("<unk>").copied();
        Ok(TextLayer {
            name: SENTENCES_1.to_string(),
            vocab,
            index,
            unk,
            spell: None,
            segmentation: SegmentationSection::text_1(),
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

    /// The layer of a checkpoint: open with a spell section (named by its `text`), else closed; segmented by its
    /// segmentation section, else `text/1`.
    pub fn of_checkpoint(
        vocab: Vec<String>,
        spell: Option<&crate::sections::SpellSection>,
        segmentation: Option<&SegmentationSection>,
    ) -> Result<Self, String> {
        let t = match spell {
            Some(s) => Self::open(vocab, s.vocab.clone(), &s.text),
            None => Self::closed(vocab),
        }?;
        match segmentation {
            Some(s) => t.with_segmentation(s.clone()).map_err(|e| e.to_string()),
            None => Ok(t),
        }
    }

    /// This layer cutting text by `segmentation` (checked: [`qlm_format::text::Segmentation::check`]).
    pub fn with_segmentation(
        mut self,
        segmentation: SegmentationSection,
    ) -> Result<Self, qlm_format::text::SegmentationError> {
        segmentation.segmentation.check()?;
        self.segmentation = segmentation;
        Ok(self)
    }

    /// How the layer cuts text into words.
    pub fn segmentation(&self) -> &SegmentationSection {
        &self.segmentation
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

    /// The tokens of `text` (the layer's segmentation, no sentence ends).
    pub fn tokens(&self, text: &str) -> Vec<String> {
        qlm_format::text::tokenize_with(&self.segmentation.segmentation, text)
    }

    /// The words of `text` with its sentence ends.
    pub fn words(&self, text: &str) -> Vec<TextWord> {
        sentence_words_of(self.tokens(text))
    }

    /// Base ids of words (no spelling, no sentence ends): a word outside the vocabulary is
    /// `<unk>`, refused without one.
    pub fn ids<S: AsRef<str>>(&self, words: &[S]) -> Result<Vec<u32>, String> {
        words.iter().map(|w| self.closed_id(w.as_ref())).collect()
    }

    fn closed_id(&self, w: &str) -> Result<u32, String> {
        self.id(w)
            .or(self.unk)
            .ok_or_else(|| format!("{w:?} is not in the vocabulary, which has no <unk>"))
    }

    /// Text to ids: END at each sentence end; a word outside the vocabulary spelled (open) or
    /// `<unk>` (closed).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut out = Vec::new();
        for w in self.words(text) {
            let w = match w {
                TextWord::End => {
                    out.push(self.end());
                    continue;
                }
                TextWord::Word(w) => w,
            };
            match &self.spell {
                Some(sv) => match self.id(&w) {
                    Some(i) if Some(i) != self.unk => out.push(i),
                    _ => out.extend(sv.spell(&w)),
                },
                None => out.push(self.closed_id(&w)?),
            }
        }
        Ok(out)
    }

    /// Ids to text. Closed: every id in 0..=END. Open: base ids and spelled words, other ids
    /// skipped (see [`SpellVocab::pieces`]).
    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        let Some(sv) = &self.spell else {
            let bad: Vec<u32> = ids
                .iter()
                .copied()
                .filter(|&t| t > self.end())
                .take(5)
                .collect();
            if !bad.is_empty() {
                return Err(format!(
                    "ids {bad:?} are outside 0..{} (END = {})",
                    self.end(),
                    self.end()
                ));
            }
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

/// The words of `text` with a sentence end after `.`, `!` or `?` when a word other than a
/// closing quote follows, and after a quote that follows one of them when a word follows.
/// Under `text/1` ([`qlm_format::text::tokenize`]): the reference the text layer's tests compare with.
#[cfg(test)]
pub(crate) fn sentence_words(text: &str) -> Vec<TextWord> {
    sentence_words_of(qlm_format::text::tokenize(text))
}

/// Sentence ends placed among tokens, as [`sentence_words`] places them.
fn sentence_words_of(ws: Vec<String>) -> Vec<TextWord> {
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
