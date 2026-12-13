//! The stage interface and the stages over the base vocabulary that are not yet steps of the cycle (the exact
//! memory is one: [`crate::exact::ExactMixStep`]).
//!
//! A [`ComposeStage`] transforms the next-token log-probabilities over the base vocabulary at the
//! current position and observes every base token pushed. A pushed token carries its spelling
//! when it stands for a spelled word (the open vocabulary pushes the base's unknown token at the
//! word's end), so a stage that needs the word stream reads the assembled word there.

use super::document::Document;

/// A base token pushed to the stack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pushed<'a> {
    pub token: u32,
    /// The spelled word the token stands for (the open vocabulary's unknown token), if any.
    pub spelling: Option<&'a str>,
}

/// One stage of a composed session, over the base vocabulary.
pub trait ComposeStage {
    /// The stage's kind (its configuration's `kind`).
    fn kind(&self) -> &'static str;
    /// The distribution at the current position, given the one below the stage and the document.
    fn apply(&self, doc: &Document, lp: Vec<f64>) -> Result<Vec<f64>, String>;
    /// Observe a pushed base token (already appended to `doc`).
    fn push(&mut self, doc: &Document, tok: &Pushed<'_>) -> Result<(), String>;
}
