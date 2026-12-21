//! The one place a composed session writes a Token: the occurrence with its rows and sequence, then what the engine's
//! own writers link it to.

use super::ComposedSession;
use crate::lexical;
use crate::model::Model;
use qlm_wgraph::Mode;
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
        match origin {
            None => self.base.push_unscored(id as usize),
            Some(m) => self.base.push_unscored_from(id as usize, m),
        }
        .map_err(|e| e.to_string())?;
        self.doc.push(id)?;
        let mut g = self.doc.graph_mut();
        let token = (g.current()).ok_or("a pushed word has no Token node")?;
        let lexicon = &self.recipe.lexicon;
        let identity = match surface {
            Some(word) => lexicon.of_surface(word),
            None => lexicon.of_id(id),
        };
        // an unresolved word gets no edge: a reader is told so ([`lexical::form_of`])
        let form = match identity {
            Ok(i) => lexical::occurrence_writes(&g, token, &i, self.recipe.form_limits)
                .map_err(|e| e.to_string())?,
            Err(_) => vec![],
        };
        crate::cycle::write_occurrence_lists(&mut g, &[form]).map_err(|e| e.to_string())?;
        Ok(())
    }
}
