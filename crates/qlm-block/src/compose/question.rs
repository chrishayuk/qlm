//! The latest question in a word stream (configured by data).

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
        Some(&words[s..s.saturating_add(n).min(words.len())])
    }

    /// The question's words (the mark excluded).
    pub fn words<'w>(&self, words: &'w [String]) -> &'w [String] {
        match self.find(words) {
            Some((s, i)) => &words[s..i],
            None => &[],
        }
    }
}
