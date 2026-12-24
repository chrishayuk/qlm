//! The Boolean read at a word start: its weight and its answer distribution.

use super::*;

impl NumericStep {
    /// The Boolean read at the current word start (None: no Boolean read, or no status to answer). Whether it applies
    /// is the value read's selection's decision ([`crate::quantity::ValueKernel`]), made once, where it mixes.
    /// Perf note: the distribution is now read at every word start of a composition with a Boolean read, even where
    /// its gate is closed (one slot-memory view and one status lookup); intended, so that one site decides. Measured
    /// in the perf run; if it matters, the step asks the selection's gate test (`Selection::opens`) before it.
    pub(super) fn answer(
        &self,
        g: &Graph,
        words: &Stream,
        offer: &Offer,
    ) -> Result<Option<AnswerRead>, String> {
        let Some(lam) = self.answer_lam(g, words, offer)? else {
            return Ok(None);
        };
        Ok(self
            .answer_dist(g, words)?
            .map(|answers| AnswerRead { lam, answers }))
    }

    /// Only a separately keyed lexical read needs another query. The
    /// address-table weight was checked together with the value, including
    /// the distinction between a missing observation and a sign transfer.
    pub(super) fn answer_lam(
        &self,
        g: &Graph,
        words: &Stream,
        offer: &Offer,
    ) -> Result<Option<f64>, String> {
        match &self.bound.boolean {
            None => Ok(None),
            Some(b) => match &b.separate {
                Some(query) => Ok(Some(self.query(g, words, query)?.lam)),
                None => Ok(offer.boolean),
            },
        }
    }

    /// The Boolean read's answer distribution at this word start, whatever its gate weight (None: no Boolean
    /// read, or no status to answer).
    pub(super) fn answer_dist(
        &self,
        g: &Graph,
        words: &Stream,
    ) -> Result<Option<Vec<(String, f64)>>, String> {
        let Some(b) = &self.bound.boolean else {
            return Ok(None);
        };
        if !self.memory {
            // refused at construction (boolean_needs_memory); kept so a step can never read past its precondition
            return Err(super::BOOLEAN_NEEDS_MEMORY.into());
        }
        let mem = SlotView::of(g);
        let index = &self.kernel.config().base_words;
        let q = self
            .cfg
            .question
            .words(words)
            .iter()
            .filter_map(|w| index.get(w).copied());
        let status = (b.comparison.status_words(q, &mem)).map_err(String::from)?;
        Ok(status.and_then(|s| b.table.distribution(s)))
    }
}
