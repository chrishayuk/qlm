//! The story state: counts over the story's completed sentences and the current sentence.

use std::fmt;

/// Caller-supplied bounds of one story (no defaults: the caller states its limits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoryLimits {
    /// Tokens (END included) a story may hold before [`StoryState::push`] refuses more.
    pub max_tokens: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoryError {
    /// A token outside words 0..V and END = V.
    Token { tok: usize, end: usize },
    /// The story already holds `max_tokens` tokens.
    Full { max_tokens: usize },
    /// The working graph the story writes its tokens into refused a write (a budget, an open
    /// region), or the request needs a graph of the story's own ([`crate::StorySession::reset`]
    /// on a document's graph).
    Graph(String),
    /// A request this model or policy cannot serve over a story.
    Unsupported(&'static str),
}

impl fmt::Display for StoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoryError::Token { tok, end } => {
                write!(f, "token {tok} out of range (words 0..{end}, END {end})")
            }
            StoryError::Full { max_tokens } => {
                write!(f, "the story holds its limit of {max_tokens} tokens")
            }
            StoryError::Graph(e) => write!(f, "the working graph refused the token: {e}"),
            StoryError::Unsupported(what) => write!(f, "not supported: {what}"),
        }
    }
}

impl std::error::Error for StoryError {}

const NEVER: u32 = u32::MAX;

/// Counts of a story in progress over V1 = V + 1 outcomes (words and END). See the module
/// documentation for its transitions.
#[derive(Clone, Debug, PartialEq)]
pub struct StoryState {
    end: usize,
    limits: StoryLimits,
    /// Per word: occurrences in the completed sentences.
    counts: Vec<u32>,
    /// Per word: the index of the last completed sentence it occurs in (NEVER if none).
    last: Vec<u32>,
    /// The completed sentences' distinct words, in first-occurrence order.
    order: Vec<usize>,
    sentences: usize,
    tokens: usize,
    /// The current sentence's words (END excluded).
    current: Vec<usize>,
}

impl StoryState {
    /// An empty story over words 0..`end` and END = `end`.
    pub fn new(end: usize, limits: StoryLimits) -> Self {
        let v1 = end + 1;
        StoryState {
            end,
            limits,
            counts: vec![0; v1],
            last: vec![NEVER; v1],
            order: Vec::new(),
            sentences: 0,
            tokens: 0,
            current: Vec::new(),
        }
    }

    /// The state an empty story reaches by taking `tokens` in order. Everything a story state holds is a function
    /// of its tokens: an index of them, rebuilt here from scratch (on the graph path from the story's Token nodes,
    /// [`crate::StorySession::check_indexes`]).
    pub fn of_tokens(
        end: usize,
        limits: StoryLimits,
        tokens: impl IntoIterator<Item = usize>,
    ) -> Result<StoryState, StoryError> {
        let mut s = StoryState::new(end, limits);
        for t in tokens {
            s.push(t)?;
        }
        Ok(s)
    }

    pub fn v1(&self) -> usize {
        self.end + 1
    }
    pub fn end(&self) -> usize {
        self.end
    }
    pub fn limits(&self) -> StoryLimits {
        self.limits
    }
    /// Completed sentences (the current sentence's index).
    pub fn sentences(&self) -> usize {
        self.sentences
    }
    /// Tokens appended since the story began (END included).
    pub fn tokens(&self) -> usize {
        self.tokens
    }
    /// The current sentence so far (END excluded).
    pub fn current(&self) -> &[usize] {
        &self.current
    }
    /// A word's count over the completed sentences.
    pub fn count(&self, w: usize) -> u32 {
        self.counts[w]
    }
    /// The last completed sentence a word occurs in.
    pub fn last_sentence(&self, w: usize) -> Option<usize> {
        (self.last[w] != NEVER).then_some(self.last[w] as usize)
    }
    /// The completed sentences' distinct words, in first-occurrence order.
    pub fn story_words(&self) -> &[usize] {
        &self.order
    }
    /// Append a token. A word joins the current sentence; END closes it (its words are folded
    /// into the story's counts). Returns whether a sentence closed.
    pub fn push(&mut self, tok: usize) -> Result<bool, StoryError> {
        if tok > self.end {
            return Err(StoryError::Token { tok, end: self.end });
        }
        if self.tokens >= self.limits.max_tokens {
            return Err(StoryError::Full {
                max_tokens: self.limits.max_tokens,
            });
        }
        self.tokens += 1;
        if tok == self.end {
            self.close_sentence();
            return Ok(true);
        }
        self.current.push(tok);
        Ok(false)
    }

    fn close_sentence(&mut self) {
        let k = self.sentences as u32;
        for &w in &self.current {
            if self.counts[w] == 0 {
                self.order.push(w);
            }
            self.counts[w] += 1;
            self.last[w] = k;
        }
        self.current.clear();
        self.sentences += 1;
    }

    /// Begin a new story: every count, the order, the current sentence and the token budget.
    pub fn reset(&mut self) {
        *self = StoryState::new(self.end, self.limits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: usize = 5;

    fn st(max: usize) -> StoryState {
        StoryState::new(END, StoryLimits { max_tokens: max })
    }

    #[test]
    fn sentence_boundaries_fold_the_current_sentence() {
        let mut s = st(100);
        assert_eq!(s.story_words(), &[] as &[usize]);
        for t in [2, 0, 2] {
            assert_eq!(s.push(t), Ok(false));
        }
        assert_eq!(s.current(), &[2, 0, 2]);
        assert_eq!(s.count(2), 0, "story counts change only at the boundary");
        assert_eq!(s.push(END), Ok(true));
        assert_eq!((s.sentences(), s.tokens()), (1, 4));
        assert_eq!(s.current(), &[] as &[usize]);
        assert_eq!(s.story_words(), &[2, 0]);
        assert_eq!((s.count(2), s.count(0), s.count(END)), (2, 1, 0));
        assert_eq!(s.last_sentence(2), Some(0));
        for t in [4, 0, END] {
            s.push(t).unwrap();
        }
        assert_eq!(s.story_words(), &[2, 0, 4]);
        assert_eq!(
            (s.count(0), s.last_sentence(0), s.last_sentence(2)),
            (2, Some(1), Some(0))
        );
        assert_eq!(s.last_sentence(3), None);
        // an empty sentence closes too
        s.push(END).unwrap();
        assert_eq!(s.sentences(), 3);
        assert_eq!(s.last_sentence(0), Some(1));
    }

    #[test]
    fn limits_tokens_and_reset() {
        let mut s = st(3);
        assert_eq!(s.push(END + 1), Err(StoryError::Token { tok: 6, end: END }));
        for t in [1, 1, END] {
            s.push(t).unwrap();
        }
        assert_eq!(s.push(1), Err(StoryError::Full { max_tokens: 3 }));
        assert_eq!(s.tokens(), 3, "a refused token changes nothing");
        s.reset();
        assert_eq!(s, st(3));
        s.push(1).unwrap();
        assert_eq!(st(0).push(1), Err(StoryError::Full { max_tokens: 0 }));
    }
}
