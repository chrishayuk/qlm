//! **Admission of a story's sentences to its readers** (engine requirement 14).
//!
//! A story session holds two readers of earlier sentences: the story read ([`super::StoryRead`])
//! and the story memory ([`super::StoryMemory`]). Under a [`StoryAdmission`] each sees only the
//! completed sentences its [`Admission`] admits, as if the others had never been in the story:
//! - the story read takes its window, and numbers its distances, over the admitted sentences;
//! - the memory's counts, triggers, "previous sentence" and opening test are over the admitted
//!   sentences.
//!
//! The sentence in progress is always visible to both, whatever its origin. A sentence is
//! admitted or not when its END is taken.
//!
//! **Origin.** Every token comes with the [`Mode`] that produced it. A sentence is of the mode of
//! its last token that was not [`Mode::Observed`], and observed only if all of it was: a prompt
//! the model continued is not an observation.

use super::{StoryLimits, StoryState};
use qlm_wgraph::{Admission, Mode};

/// Per reader, what it admits (`None`: every sentence).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StoryAdmission {
    pub story_read: Option<Admission>,
    pub memory: Option<Admission>,
}

struct Completed {
    mode: Mode,
    /// Its first token's index in the story.
    first: usize,
    /// Its words (END excluded).
    words: Vec<usize>,
}

/// The story as its readers see it under an admission policy.
pub(super) struct AdmittedStory {
    policy: StoryAdmission,
    window: usize,
    log: Vec<Completed>,
    /// The mode of the sentence in progress.
    current: Mode,
    tokens: usize,
    /// The story memory's state, and the sentences folded into it.
    memory: StoryState,
    folded: Vec<usize>,
}

impl AdmittedStory {
    /// An empty story whose story read reaches back `window` admitted sentences.
    pub(super) fn new(
        policy: StoryAdmission,
        end: usize,
        limits: StoryLimits,
        window: usize,
    ) -> Self {
        AdmittedStory {
            policy,
            window,
            log: Vec::new(),
            current: Mode::Observed,
            tokens: 0,
            memory: StoryState::new(end, limits),
            folded: Vec::new(),
        }
    }

    pub(super) fn memory(&self) -> &StoryState {
        &self.memory
    }

    /// The mode of the sentence in progress if `mode` produced its next token.
    pub(super) fn sentence_mode(&self, mode: Mode) -> Mode {
        match mode {
            Mode::Observed => self.current,
            m => m,
        }
    }

    fn eligible(&self, policy: &Option<Admission>) -> Vec<usize> {
        match policy {
            None => (0..self.log.len()).collect(),
            Some(p) => p.eligible(&self.log.iter().map(|s| s.mode).collect::<Vec<_>>()),
        }
    }

    fn read(&self) -> Vec<usize> {
        let mut e = self.eligible(&self.policy.story_read);
        e.drain(..e.len().saturating_sub(self.window));
        e
    }

    /// The sentences the story read may read, oldest first (END excluded).
    pub(super) fn recent(&self) -> Vec<&[usize]> {
        (self.read().iter()).map(|&i| &*self.log[i].words).collect()
    }

    /// Those sentences' words, as ranges of the story's token indices.
    pub(super) fn spans(&self) -> Vec<std::ops::Range<usize>> {
        (self.read().iter().map(|&i| &self.log[i]))
            .map(|s| s.first..s.first + s.words.len())
            .collect()
    }

    /// Takes a token the story has accepted. Returns whether the memory's completed sentences
    /// changed (its sentence terms are unchanged otherwise).
    pub(super) fn push(&mut self, tok: usize, mode: Mode) -> bool {
        self.current = self.sentence_mode(mode);
        self.tokens += 1;
        if tok != self.memory.end() {
            self.memory.push(tok).expect("within the story's limits");
            return false;
        }
        let words = self.memory.current().to_vec();
        self.log.push(Completed {
            mode: std::mem::replace(&mut self.current, Mode::Observed),
            first: self.tokens - 1 - words.len(),
            words,
        });
        let now = self.eligible(&self.policy.memory);
        let new = self.log.len() - 1;
        if now == self.folded {
            self.memory.discard_sentence();
            return false;
        }
        if now.split_last() == Some((&new, &self.folded)) {
            self.memory.push(tok).expect("within the story's limits");
        } else {
            // a sentence folded earlier is no longer admitted: fold the admitted ones afresh
            let (end, limits) = (self.memory.end(), self.memory.limits());
            self.memory = StoryState::new(end, limits);
            for &i in &now {
                for &w in self.log[i].words.iter().chain([&end]) {
                    self.memory.push(w).expect("within the story's limits");
                }
            }
        }
        self.folded = now;
        true
    }

    pub(super) fn reset(&mut self) {
        let (end, limits) = (self.memory.end(), self.memory.limits());
        *self = AdmittedStory::new(self.policy.clone(), end, limits, self.window);
    }
}
