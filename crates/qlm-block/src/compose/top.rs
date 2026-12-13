//! Stages above the open vocabulary: they act on the distribution over the extended vocabulary
//! and read the **word stream** (base words by their text, spelled words assembled, the end
//! token as its configured word), and the slot memory of the stage below that keeps one.

use crate::slots::SlotMemory;

/// What a stage above the open vocabulary reads at the current position.
#[derive(Clone, Copy, Debug)]
pub struct TopContext<'a> {
    /// The document (its word stream: the words read so far, not including a word being spelled).
    pub doc: &'a super::Document,
    /// The words read so far (`doc.words()`).
    pub words: &'a [String],
    /// The slot memory of the stack below, if a stage keeps one.
    pub memory: Option<&'a SlotMemory>,
}

/// One stage above the open vocabulary.
pub trait TopStage {
    fn kind(&self) -> &'static str;
    /// The distribution at the current position (extended vocabulary), given the one below.
    fn apply(&mut self, lp: Vec<f64>, ctx: &TopContext<'_>) -> Result<Vec<f64>, String>;
    /// Advance by `tok`. `below` is the distribution below the stage at this position; `ctx`
    /// is the context before the token.
    fn push(&mut self, tok: u32, below: &[f64], ctx: &TopContext<'_>) -> Result<(), String>;
    /// Whether [`TopStage::push`] of `tok` reads `below` (when no stage does, a push without a
    /// prior `next_log_probs` does not compute the stack's distribution, and `below` is empty).
    fn needs_below(&self, _tok: u32) -> bool {
        true
    }
    /// Called after the base token of the last [`TopStage::push`] is in the document (on the graph path, as its
    /// last Token node): the stage writes what it has to say about that token. Not called for a pushed id that
    /// adds no base token.
    fn written(&mut self, _doc: &super::Document) -> Result<(), String> {
        Ok(())
    }
    /// The accounts of the values the stage emitted (see [`super::ValueTrace`]).
    fn traces(&self) -> &[super::ValueTrace] {
        &[]
    }
}

/// The latest question in a word stream: the words after the last delimiter before the last
/// question mark, up to it. Configured by data (the delimiters and the question mark).
///
/// Not the same function as [`crate::quantity::frame`], the value read's question frame, and
/// deliberately kept apart: this one anchors on the last mark (one word) and searches back for
/// a one-word delimiter (none: the stream's start), and is None without a mark; `frame` anchors
/// its start first, after the last two-word `label sep` pair (none: a fixed window), then ends
/// at the last of a set of question words after it (none: the end), and always has a range.
/// They follow different references (`boolread.py` `question_ids` and `numread.py` `qtype`;
/// `numread.py` `frame`) and give different spans on the same words.
#[derive(Clone, Debug, PartialEq)]
pub struct QuestionSpan {
    pub delimiters: Vec<String>,
    pub mark: String,
}

impl QuestionSpan {
    /// (start, mark position) of the latest question, if the stream has a question mark.
    pub fn find(&self, words: &[String]) -> Option<(usize, usize)> {
        let i = words.iter().rposition(|w| *w == self.mark)?;
        let start = words[..i]
            .iter()
            .rposition(|w| self.delimiters.contains(w))
            .map_or(0, |j| j + 1);
        Some((start, i))
    }

    /// The question type: the first `n` words from the question's start (they may run past the
    /// mark when the question is shorter), or None without a question.
    pub fn qtype<'w>(&self, words: &'w [String], n: usize) -> Option<&'w [String]> {
        let (s, _) = self.find(words)?;
        Some(&words[s..(s + n).min(words.len())])
    }

    /// The question's words (the mark excluded).
    pub fn words<'w>(&self, words: &'w [String]) -> &'w [String] {
        match self.find(words) {
            Some((s, i)) => &words[s..i],
            None => &[],
        }
    }
}
