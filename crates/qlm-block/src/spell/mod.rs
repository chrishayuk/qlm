//! **Spell.** An open vocabulary over a closed one: a word the base vocabulary does not hold is
//! spelled, so no word needs the unknown token.
//!
//! - **Token extension** ([`SpellVocab`]): ids appended after the base's V ids: SPELL = V,
//!   EOW = V + 1, then one id per character symbol of an alphabet (data). A character outside
//!   the alphabet maps to its fallback symbol. A spelled word is [SPELL, c1, ..., ck, EOW].
//! - **Character n-gram** ([`CharNgram`]): interpolated Witten-Bell over character symbols and
//!   an end-of-word symbol, with a begin-of-word context marker; its tables are data (counted
//!   from word spellings by [`CharNgram::count`], or supplied).
//! - **Spelling session** ([`SpellSession`]): word mode passes the base distribution through,
//!   with the unknown token's mass moved to SPELL; spelling mode gives the exact conditional of
//!   the next symbol under a word-level mixture of a context-keyed copy memory of the spellings
//!   seen in the document and the character n-gram.
//! - **Text layer** ([`TextLayer`]): text to ids and back under a named layer ("sentences/1":
//!   words with sentence ends, encode, decode), over a closed vocabulary or this open one.
//!
//! Reference: `q-lm-arch/v6/openvocab.py` (`OVBackend`, `char_ngram`, `_OS`).

pub mod kernel;
mod ngram;
mod session;
mod text;

pub use ngram::CharNgram;
pub use session::{SpellParams, SpellSession};
pub use text::{TextLayer, TextWord, SENTENCES_1, TEXT_LAYERS};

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
    /// The symbol of characters outside the alphabet.
    pub fallback: usize,
    /// Open symbols (opt-in, [`SpellVocab::with_open_symbols`]): a character outside the alphabet keeps its identity
    /// at encoding, as a reserved id past the extended vocabulary ([`SpellVocab::literal`]); prediction still reads it
    /// as the fallback symbol ([`SpellVocab::predicted`]), so only the text and the working graph see the character.
    pub open: bool,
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
            open: false,
        })
    }
    /// The same vocabulary with open symbols: every code point gets a reserved id `len() + c`.
    pub fn with_open_symbols(mut self) -> Result<Self, String> {
        if self.len() + char::MAX as usize >= u32::MAX as usize {
            return Err("the reserved symbol ids do not fit 32-bit ids".into());
        }
        self.open = true;
        Ok(self)
    }
    /// The first reserved id of open symbols (the extended vocabulary's size).
    pub fn open_base(&self) -> u32 {
        self.len() as u32
    }
    /// The character a reserved id keeps (open symbols only).
    pub fn literal(&self, id: u32) -> Option<char> {
        let b = self.open_base();
        (self.open && id >= b)
            .then(|| char::from_u32(id - b))
            .flatten()
    }
    /// The id prediction reads for `id`: a reserved id is its fallback symbol's id, any other id itself.
    pub fn predicted(&self, id: u32) -> u32 {
        match self.literal(id) {
            Some(_) => self.first_char_id() + self.fallback as u32,
            None => id,
        }
    }
    /// Whether `id` is an id of this vocabulary (below its size, or a reserved id of open symbols).
    pub fn holds(&self, id: u32) -> bool {
        (id as usize) < self.len() || self.literal(id).is_some()
    }
    /// The character an id stands for: an alphabet symbol, or the character a reserved id keeps.
    pub fn char_of(&self, id: u32) -> Option<char> {
        self.literal(id)
            .or_else(|| self.char_symbol(id).map(|k| self.symbols[k]))
    }
    /// The id of a character in a spelled word: its symbol's, or (open symbols, a character outside the
    /// alphabet) its reserved id.
    pub fn char_id(&self, c: char) -> u32 {
        match self.open && !self.symbols.contains(&c) {
            true => self.open_base() + c as u32,
            false => self.first_char_id() + self.symbol(c) as u32,
        }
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
    pub fn symbol(&self, c: char) -> usize {
        self.symbols
            .iter()
            .position(|&s| s == c)
            .filter(|&k| k != self.fallback)
            .unwrap_or(self.fallback)
    }
    /// The symbol of an extended id, if it is a character id.
    pub fn char_symbol(&self, id: u32) -> Option<usize> {
        let c0 = self.first_char_id();
        (id >= c0 && ((id - c0) as usize) < self.symbols.len()).then(|| (id - c0) as usize)
    }
    /// [SPELL, c1, ..., ck, EOW] for a word.
    pub fn spell(&self, word: &str) -> Vec<u32> {
        let mut out = vec![self.spell_id()];
        out.extend(word.chars().map(|c| self.char_id(c)));
        out.push(self.eow_id());
        out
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
            } else if let (Some(w), Some(c)) = (cur.as_mut(), self.char_of(t)) {
                w.push(c);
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
