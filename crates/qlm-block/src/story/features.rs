//! **Story features**: every position's finished state and its separate reads, in one pass over a
//! story ([`crate::read_parts`]), for acquisition on top of a frozen model.
//!
//! The states are story execution's own ([`crate::Model::run_in_story`]'s code path), so they
//! equal [`crate::StorySession::readout_input`] bit for bit; nothing is decoded over the
//! vocabulary and no session is kept. Rows are handed to the caller one at a time: what is
//! stored, and how much, is the caller's choice.

use super::{StoryError, StoryLimits, StoryState};
use crate::model::Model;
use crate::read_parts::ReadParts;
use crate::route::Policy;

/// One position of a story.
pub struct FeatureRow<'a> {
    /// The token this position predicts (its index in the story).
    pub index: usize,
    /// Its sentence, and its position in it.
    pub sentence: usize,
    pub position: usize,
    /// The readout input (D).
    pub x: &'a [f64],
    pub reads: &'a ReadParts,
}

/// Runs a story (token ids, END closing each sentence; the last may be unfinished) and calls
/// `row` for the position before each token, in order. Refused before any row: a model without
/// attention (it makes no read), an `Explicit` policy (it routes one sentence), a token out of
/// range, a story past `limits`.
pub fn story_features(
    m: &Model,
    story: &[usize],
    policy: &Policy,
    limits: StoryLimits,
    mut row: impl FnMut(FeatureRow<'_>),
) -> Result<(), StoryError> {
    let end = m.end();
    if !m.arm.attention {
        return Err(StoryError::Unsupported("a model that makes no read"));
    }
    if matches!(policy, Policy::Explicit(_)) {
        return Err(StoryError::Unsupported("explicit routes over a story"));
    }
    if let Some(&tok) = story.iter().find(|&&t| t > end) {
        return Err(StoryError::Token { tok, end });
    }
    if story.len() > limits.max_tokens {
        return Err(StoryError::Full {
            max_tokens: limits.max_tokens,
        });
    }
    let window = m.story_read.as_ref().map_or(0, |r| r.window());
    let mut st = StoryState::new(end, limits).keeping(window);
    let mut at = 0;
    for (sentence, seq) in story.split_inclusive(|&t| t == end).enumerate() {
        let ctx = m.story_context(st.recent());
        let mut each = |position: usize, x: &[f64], reads: &ReadParts| {
            row(FeatureRow {
                index: at + position,
                sentence,
                position,
                x,
                reads,
            })
        };
        m.states_in_story(seq, policy, ctx.as_ref(), &mut each)
            .map_err(StoryError::Graph)?;
        for &t in seq {
            st.push(t)?;
        }
        at += seq.len();
    }
    Ok(())
}
