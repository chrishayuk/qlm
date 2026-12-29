//! Spelling transitions in the composed document.
use super::{SpellStep, Spelling};
use crate::cycle::{AppliedWrites, Operator, Settlement};
use crate::state::{Graph, Mode};

impl SpellStep {
    /// Check the mode before any transition. A completed word advances the base.
    pub(super) fn accept_id(
        &self,
        g: &Graph,
        open: Option<&Spelling>,
        tok: u32,
    ) -> Result<Option<u32>, String> {
        let v = self.vocab();
        if let Some(open) = open {
            if g.open_regions() != open.depth {
                return Err("an id of a spelled word while a region is open inside it".into());
            }
            if tok == v.eow_id() && !self.symbols(g, open.goal)?.0.is_empty() {
                open.room.clone()?;
                // Preflight the rows against the root before a scored push
                // can issue a read or release the unfinished word.
                let rows = open.rows(self, g)?;
                let dense =
                    crate::cycle::token_row_size(g, &rows.rows).map_err(|e| e.to_string())?;
                g.room_for_token_after_discard(&[&open.region], dense)
                    .map_err(|e| format!("{e:?}"))?;
                return Ok(Some(v.unk));
            }
            if v.char_symbol(tok).is_none() {
                return Err(format!(
                    "token {tok} is not a character or EOW inside a spelled word"
                ));
            }
        } else if (tok as usize) < v.base {
            return Ok(Some(tok));
        } else if tok == v.spell_id() {
            self.room(g)?;
        } else {
            return Err(format!("token {tok} outside a spelled word"));
        }
        Ok(None)
    }

    /// Advance an admitted id. At SPELL the base supplies the key and its
    /// admission decision for the unknown token, needed only at EOW.
    pub(super) fn take_id(
        &self,
        g: &mut Graph,
        open: &mut Option<Spelling>,
        tok: u32,
        origin: Option<Mode>,
        left: usize,
        start: Option<(Vec<f64>, Result<(), String>)>,
    ) -> Result<(Option<u32>, Option<AppliedWrites>), String> {
        if let Some(word) = open {
            if tok == self.vocab().eow_id() {
                return Ok((Some(self.vocab().unk), None));
            }
            return Ok((None, Some(self.push_symbol(g, word.goal, tok, origin)?)));
        }
        if tok != self.vocab().spell_id() {
            return Ok((Some(tok), None));
        }
        let (key, room) = start.ok_or("SPELL needs the base log-probabilities here")?;
        let (region, goal, applied) = self.begin_key(g, key, origin, left)?;
        *open = Some(Spelling {
            region,
            goal,
            room,
            depth: g.open_regions(),
        });
        Ok((None, Some(applied)))
    }
}

impl Spelling {
    fn rows(&self, step: &SpellStep, g: &Graph) -> Result<Settlement, String> {
        step.settle(g, self.goal, step.vocab().unk)?
            .ok_or_else(|| "missing spelling settlement".into())
    }

    pub(super) fn finish(&self, step: &SpellStep, g: &mut Graph) -> Result<Settlement, String> {
        let rows = self.rows(step, g)?;
        g.discard_region(&self.region)
            .map_err(|e| format!("{e:?}"))?;
        Ok(rows)
    }
}
