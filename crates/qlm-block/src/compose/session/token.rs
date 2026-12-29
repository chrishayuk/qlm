//! The one place a composed session writes a Token: the occurrence with its rows and sequence, then what the engine's
//! own writers link it to.

use super::ComposedSession;
use crate::model::Model;
use crate::state::Mode;
use std::ops::Deref;

impl<M: Deref<Target = Model> + Clone> ComposedSession<M> {
    /// Writes the next Token, of base id `id` (a spelled word's `surface` with the unknown id), and its occurrence
    /// writes as one list. A further kind of identity adds its list here. Inside a transition: a refusal is rolled
    /// back with it.
    pub(super) fn write_token(
        &mut self,
        id: u32,
        origin: Option<Mode>,
        surface: Option<&str>,
    ) -> Result<(), String> {
        let node = self
            .base
            .append_unscored(id as usize, origin)
            .map_err(|e| e.to_string())?
            .ok_or("a pushed word has no Token node")?;
        self.doc.push(id)?;
        node.finish(Some((
            &self.recipe.lexicon,
            surface,
            self.recipe.form_limits,
        )))?;
        Ok(())
    }
}
