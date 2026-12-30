//! **Spell.** An open vocabulary over a closed one: a word the base vocabulary does not hold is
//! spelled, so no word needs the unknown token.
//!
//! - **Token extension** ([`SpellVocab`]): ids appended after the base's V ids: SPELL = V,
//!   EOW = V + 1, then one id per character symbol of an alphabet (data). A character outside
//!   the alphabet is refused before a spelling is emitted. A spelled word is [SPELL, c1, ..., ck, EOW].
//! - **Character n-gram** ([`CharNgram`]): interpolated Witten-Bell over character symbols and
//!   an end-of-word symbol, with a begin-of-word context marker; its tables are data (counted
//!   from word spellings by [`CharNgram::count`], or supplied).
//! - **Spelling step** ([`crate::compose::SpellStep`]): word mode passes the base distribution through,
//!   with the unknown token's mass moved to SPELL; spelling mode gives the exact conditional of
//!   the next symbol under a word-level mixture of a context-keyed copy memory of the spellings
//!   seen in the document and the character n-gram.
//! - **Text layer** ([`TextLayer`]): text to ids and back under a named layer ("sentences/1":
//!   words with sentence ends, encode, decode), over a closed vocabulary or this open one.
//!
//! Reference: `q-lm-arch/v6/openvocab.py` (`OVBackend`, `char_ngram`, `_OS`).

pub mod kernel;
mod ngram;
pub mod remembered;
mod text;
mod tokenize;

pub use ngram::CharNgram;
/// The spelling read's parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpellParams {
    /// Weight of the copy memory in the word-level mixture, in [0, 1].
    pub lam: f64,
    /// Half-life of a stored occurrence, in base tokens (> 0).
    pub half: f64,
    /// Strength of the context match (0: copy by recency only).
    pub beta: f64,
    /// Longest word generated (symbols); at this length only EOW.
    pub max_len: usize,
}
pub(crate) use text::unknown_row;
pub use text::{TextLayer, TextWord, SENTENCES_1, TEXT_LAYERS};
pub use tokenize::{check_unique_vocabulary, tokenize};

/// An input the vocabulary cannot represent. The rejected character is
/// preserved even when two inputs used to map to the same symbol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeError {
    UnsupportedCharacter(char),
    MissingUnknown(String),
}

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedCharacter(c) => write!(f, "character {c:?} outside spelling alphabet"),
            Self::MissingUnknown(w) => {
                write!(f, "{w:?} is not in the vocabulary, which has no <unk>")
            }
        }
    }
}

impl std::error::Error for EncodeError {}

/// One piece of a sequence of extended ids ([`SpellVocab::pieces`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Piece {
    /// A base id (below SPELL).
    Base(u32),
    /// A spelled word.
    Spelled(String),
}

/// The extended vocabulary: the base's ids, then SPELL, EOW and the character symbols.
#[derive(Clone, Debug, PartialEq)]
pub struct SpellVocab {
    /// Base vocabulary size V.
    pub base: usize,
    /// The base's unknown token.
    pub unk: u32,
    /// Character symbols, in id order.
    pub symbols: Vec<char>,
    /// Which symbol stands for an unknown one. The designated symbol represents only itself.
    pub fallback: usize,
}

impl SpellVocab {
    pub fn new(base: usize, unk: u32, symbols: Vec<char>, fallback: usize) -> Result<Self, String> {
        if unk as usize >= base {
            return Err(format!("unknown token {unk} outside the base vocabulary"));
        }
        if symbols.is_empty() || fallback >= symbols.len() {
            return Err("a non-empty alphabet with its fallback symbol".into());
        }
        let mut seen = symbols.clone();
        seen.sort_unstable();
        seen.dedup();
        if seen.len() != symbols.len() {
            return Err("repeated alphabet symbols".into());
        }
        if base + 2 + symbols.len() > u32::MAX as usize {
            return Err("the extended vocabulary does not fit 32-bit ids".into());
        }
        Ok(SpellVocab {
            base,
            unk,
            symbols,
            fallback,
        })
    }
    pub fn spell_id(&self) -> u32 {
        self.base as u32
    }
    pub fn eow_id(&self) -> u32 {
        self.base as u32 + 1
    }
    /// Id of symbol 0.
    pub fn first_char_id(&self) -> u32 {
        self.base as u32 + 2
    }
    /// Size of the extended vocabulary.
    pub fn len(&self) -> usize {
        self.base + 2 + self.symbols.len()
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    /// Symbols plus the end-of-word symbol (its index is `symbols.len()`).
    pub fn n_sym(&self) -> usize {
        self.symbols.len() + 1
    }
    pub fn eow_sym(&self) -> usize {
        self.symbols.len()
    }
    /// The symbol of a character.
    pub fn symbol(&self, c: char) -> Result<usize, EncodeError> {
        self.symbols
            .iter()
            .position(|&s| s == c)
            .ok_or(EncodeError::UnsupportedCharacter(c))
    }

    /// The symbol of an extended id, if it is a character id.
    pub fn char_symbol(&self, id: u32) -> Option<usize> {
        let c0 = self.first_char_id();
        (id >= c0 && ((id - c0) as usize) < self.symbols.len()).then(|| (id - c0) as usize)
    }
    /// [SPELL, c1, ..., ck, EOW] for a word.
    pub fn spell(&self, word: &str) -> Result<Vec<u32>, EncodeError> {
        let mut out = vec![self.spell_id()];
        for c in word.chars() {
            out.push(self.first_char_id() + self.symbol(c)? as u32);
        }
        out.push(self.eow_id());
        Ok(out)
    }
    /// `ids` read as base ids and spelled words, in order: a spelled word is complete at its
    /// EOW, or unfinished at the end (kept when it has a character); a SPELL restarts the
    /// word. Inside a spelled word a base id (below SPELL) is passed through and the word goes
    /// on; ids that are neither base ids nor part of a spelled word are skipped.
    pub fn pieces(&self, ids: &[u32]) -> Vec<Piece> {
        let mut out = Vec::new();
        let mut cur: Option<String> = None;
        for &t in ids {
            if t == self.spell_id() {
                cur = Some(String::new());
            } else if cur.is_some() && t == self.eow_id() {
                out.push(Piece::Spelled(cur.take().unwrap_or_default()));
            } else if let (Some(w), Some(k)) = (cur.as_mut(), self.char_symbol(t)) {
                w.push(self.symbols[k]);
            } else if t < self.spell_id() {
                out.push(Piece::Base(t));
            }
        }
        if let Some(w) = cur.filter(|w| !w.is_empty()) {
            out.push(Piece::Spelled(w));
        }
        out
    }
    /// The words spelled in `ids` (complete or unfinished), in order.
    pub fn spelled_words(&self, ids: &[u32]) -> Vec<String> {
        self.pieces(ids)
            .into_iter()
            .filter_map(|p| match p {
                Piece::Spelled(w) => Some(w),
                Piece::Base(_) => None,
            })
            .collect()
    }
}
