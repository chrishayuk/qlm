//! The computation reads' rows over a text, for fitting outside the engine (INVOKE-001 §2, E3 spec §2): the engine's
//! own computation of them, so a fit reads them and does not reimplement them.

use super::*;
use crate::compose::numeric_step::{EvidenceCaps, InvokeRow, RowCap, RowsRefusal};
use std::collections::HashMap;

/// Which word starts get a row.
#[derive(Clone, Debug, PartialEq)]
pub enum RowPositions {
    /// Every word start.
    All,
    /// The word starts whose target word is a number (as the frame's record reader reads it).
    Numbers,
    /// The word starts with these indices in the word stream.
    Words(Vec<usize>),
}

/// The caller's bounds and choices for [`ComposedSession::invoke_rows`]: no defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct InvokeRowsConfig {
    /// Candidates kept per read in a row.
    pub top_k: usize,
    /// Run the reads' derivations at every word start, whatever today's gate (otherwise only where it opens).
    pub every: bool,
    pub positions: RowPositions,
    /// An acquired word class table (model data): the previous words' classes are reported when given.
    pub classes: Option<HashMap<String, String>>,
    /// The value read's candidates with their scorer terms (req 40), under the caller's caps; None: no terms.
    pub evidence: Option<EvidenceCaps>,
}

impl<M: Deref<Target = Model> + Clone> ComposedSession<M> {
    /// Pushes `ids` as observed text and returns the computation reads' row at each chosen word start, before the
    /// word's first id is pushed ([`InvokeRow`]). The read of each word start is the one the session makes anyway;
    /// `log_p_v1` is the session's own distribution there, so a row can be checked against today's composition.
    /// Refused without computation reads.
    pub fn invoke_rows(
        &mut self,
        ids: &[u32],
        cfg: &InvokeRowsConfig,
    ) -> Result<Vec<InvokeRow>, RowsRefusal> {
        let numeric = (self.numeric.clone()).ok_or(RowsRefusal::NoReads)?;
        // an edited graph is an experiment's, not the text's: its values must never reach fitting rows
        if !self.graph_edits.is_empty() {
            return Err(RowsRefusal::Edited);
        }
        self.set_derive_every(cfg.every);
        let out = self.rows_of(&numeric, ids, cfg);
        self.set_derive_every(false);
        out
    }

    fn rows_of(
        &mut self,
        numeric: &NumericStep,
        ids: &[u32],
        cfg: &InvokeRowsConfig,
    ) -> Result<Vec<InvokeRow>, RowsRefusal> {
        let mut out = Vec::new();
        for (t, &y) in ids.iter().enumerate() {
            if !self.spelling()
                && self
                    .wanted(numeric, ids, t, cfg)
                    .map_err(RowsRefusal::Session)?
            {
                let lp = self.below_top().map_err(RowsRefusal::Session)?;
                // next_log_probs makes the read of this word start (the chain's read phase), once
                let v1 = self.next_log_probs().map_err(RowsRefusal::Session)?;
                // the evidence comes from the read's own policy (a fresh copy of it)
                let evidence = match (&cfg.evidence, self.policy.as_deref()) {
                    (Some(c), Some(p)) => Some((c, p)),
                    (Some(_), None) => return Err(RowsRefusal::NoPolicy),
                    (None, _) => None,
                };
                let g = self.doc.graph();
                if let Some(mut row) =
                    numeric.invoke_row(&g, &lp, y, cfg.top_k, cfg.classes.as_ref(), evidence)?
                {
                    if let Some(c) = &cfg.evidence {
                        if out.len() >= c.max_rows {
                            return Err(RowsRefusal::OutOfCaps {
                                what: RowCap::Rows,
                                cap: c.max_rows,
                                needed: out.len() + 1,
                            });
                        }
                    }
                    row.t = t;
                    row.log_p_v1 = v1[y as usize];
                    out.push(row);
                }
            }
            self.push_unscored_from(y, Mode::Observed)
                .map_err(RowsRefusal::Session)?;
        }
        Ok(out)
    }

    /// Whether the word start before `ids[t]` gets a row.
    fn wanted(
        &self,
        numeric: &NumericStep,
        ids: &[u32],
        t: usize,
        cfg: &InvokeRowsConfig,
    ) -> Result<bool, String> {
        match &cfg.positions {
            RowPositions::All => Ok(true),
            RowPositions::Words(w) => Ok(w.contains(&numeric.words(&self.doc.graph()).len())),
            RowPositions::Numbers => {
                let word = match (&self.spell, ids[t]) {
                    (Some(s), y) if y == s.vocab().spell_id() => {
                        match s.vocab().pieces(&ids[t..]).first() {
                            Some(crate::spell::Piece::Spelled(w)) => w.clone(),
                            _ => return Ok(false),
                        }
                    }
                    (_, y) => numeric.base_word(y).unwrap_or_default(),
                };
                numeric.is_number(&word)
            }
        }
    }
}
