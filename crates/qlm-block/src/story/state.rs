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
    /// Caller-supplied logits of the wrong length (one per word and END, V1, is required).
    Logits { len: usize, v1: usize },
    /// Caller-supplied logits holding a value that is not finite.
    NonFinite { index: usize },
    /// The working graph the story writes its tokens into refused a write (a budget, an open
    /// region), or the request needs a graph of the story's own ([`crate::StorySession::reset`]
    /// on a document's graph).
    Graph(String),
    /// A request this model or policy cannot serve over a story.
    Unsupported(&'static str),
    /// A sentence given whole holds END before its last token: END closes a sentence, so the tokens after it
    /// belong to another (a session would score them from a new sentence's start).
    EndInside { sentence: usize, position: usize },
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
            StoryError::Logits { len, v1 } => {
                write!(f, "{len} logits given, {v1} needed (one per word and END)")
            }
            StoryError::NonFinite { index } => {
                write!(f, "logit {index} is not finite")
            }
            StoryError::Graph(e) => write!(f, "the working graph refused the token: {e}"),
            StoryError::Unsupported(what) => write!(f, "not supported: {what}"),
            StoryError::EndInside { sentence, position } => write!(
                f,
                "sentence {sentence} holds END at position {position}, before its last token: END closes a sentence"
            ),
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
    /// The current sentence's words (END excluded), and their counts in first-occurrence order.
    current: Vec<usize>,
    cur_count: Vec<u32>,
    cur_order: Vec<usize>,
    /// How many completed sentences' words are kept for cross-sentence reads (0: none).
    keep: usize,
    /// The last `keep` completed sentences (END excluded), oldest first.
    recent: std::collections::VecDeque<Vec<usize>>,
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
            cur_count: vec![0; v1],
            cur_order: Vec::new(),
            keep: 0,
            recent: std::collections::VecDeque::new(),
        }
    }

    /// The same (empty) story keeping the words of its last `sentences` completed sentences,
    /// for a cross-sentence read ([`crate::story::StoryRead`]); the bound is the caller's.
    pub fn keeping(mut self, sentences: usize) -> Self {
        assert_eq!(self.tokens, 0, "set before the story begins");
        self.keep = sentences;
        self
    }

    /// The state an empty story keeping `keep` sentences reaches by taking `tokens` in order. Everything a story
    /// state holds is a function of its tokens: an index of them, rebuilt here from scratch (on the graph path
    /// from the story's Token nodes, [`crate::StorySession::check_indexes`]).
    pub fn of_tokens(
        end: usize,
        limits: StoryLimits,
        keep: usize,
        tokens: impl IntoIterator<Item = usize>,
    ) -> Result<StoryState, StoryError> {
        let mut s = StoryState::new(end, limits).keeping(keep);
        for t in tokens {
            s.push(t)?;
        }
        Ok(s)
    }

    /// The same story as `other`: every count, order, sentence and kept sentence, all but the number of tokens
    /// taken. That counter only bounds further pushes; a story memory counts the words of sentences it later
    /// discards in it, which its sentences no longer show.
    pub(crate) fn same_story(&self, other: &StoryState) -> bool {
        let mut o = other.clone();
        o.tokens = self.tokens;
        &o == self
    }

    /// This story with `other`'s count of tokens taken (the counter [`StoryState::same_story`] leaves out): a story
    /// rebuilt from its nodes keeps the bound on further pushes its incremental copy had.
    pub(crate) fn taking_count_of(mut self, other: &StoryState) -> StoryState {
        self.tokens = other.tokens;
        self
    }

    /// How many completed sentences' words it keeps ([`StoryState::keeping`]).
    pub fn kept(&self) -> usize {
        self.keep
    }

    /// The kept completed sentences (END excluded), oldest first: at most the number given to
    /// [`StoryState::keeping`]. An empty sentence is a sentence.
    pub fn recent(&self) -> impl ExactSizeIterator<Item = &[usize]> {
        self.recent.iter().map(Vec::as_slice)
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
    /// The current sentence's distinct words and their counts, in first-occurrence order.
    pub fn in_sentence(&self) -> Vec<(usize, u32)> {
        self.cur_order
            .iter()
            .map(|&w| (w, self.cur_count[w]))
            .collect()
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
        if self.cur_count[tok] == 0 {
            self.cur_order.push(tok);
        }
        self.cur_count[tok] += 1;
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
        for &w in &self.cur_order {
            self.cur_count[w] = 0;
        }
        self.cur_order.clear();
        if self.keep > 0 {
            if self.recent.len() == self.keep {
                self.recent.pop_front();
            }
            self.recent.push_back(std::mem::take(&mut self.current));
        }
        self.current.clear();
        self.sentences += 1;
    }

    /// Ends the current sentence without folding it in: the completed sentences are unchanged.
    pub(super) fn discard_sentence(&mut self) {
        for &w in &self.cur_order {
            self.cur_count[w] = 0;
        }
        self.cur_order.clear();
        self.current.clear();
    }

    /// Begin a new story: every count, the order, the current sentence and the token budget.
    pub fn reset(&mut self) {
        *self = StoryState::new(self.end, self.limits).keeping(self.keep);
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
        assert_eq!(s.in_sentence(), vec![(2, 2), (0, 1)]);
        assert_eq!(s.count(2), 0, "story counts change only at the boundary");
        assert_eq!(s.push(END), Ok(true));
        assert_eq!((s.sentences(), s.tokens()), (1, 4));
        assert_eq!(s.current(), &[] as &[usize]);
        assert!(s.in_sentence().is_empty());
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

    #[test]
    fn recent_sentences_are_kept_to_the_bound_oldest_first() {
        let mut s = st(100);
        for t in [1, 2, END] {
            s.push(t).unwrap();
        }
        assert_eq!(s.recent().len(), 0, "nothing is kept unless asked");
        let mut s = st(100).keeping(2);
        for t in [1, 2, END, END, 3, END] {
            s.push(t).unwrap();
        }
        let r: Vec<&[usize]> = s.recent().collect();
        assert_eq!(
            r,
            vec![&[] as &[usize], &[3]],
            "an empty sentence is a sentence"
        );
        s.push(4).unwrap();
        assert_eq!(
            s.recent().len(),
            2,
            "the current sentence is not among them"
        );
        s.reset();
        assert_eq!(s, st(100).keeping(2), "reset keeps the bound");
    }
}
