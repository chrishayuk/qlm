//! The features of a word start (one implementation: the rows report them, and an address table keys the reads'
//! weights by them), and the address table's weights from them.

use super::*;

impl NumericStep {
    /// The features of the word start after the newest Token (one implementation: the rows report them, and an
    /// address table keys the reads' weights by them). Known before the read derives.
    pub(super) fn features(&self, g: &Graph, words: &Stream) -> Result<Features, String> {
        self.features_of(g, words, &self.frame_state(g, words, &words.nodes)?)
    }

    /// [`NumericStep::features`] of the frame state `f` (the read's own: the frame is taken once per word start).
    pub(super) fn features_of(
        &self,
        g: &Graph,
        words: &Stream,
        f: &FrameState,
    ) -> Result<Features, String> {
        let (r, state, placed) = (f.range.clone(), &f.state, &f.words);
        let question = match self.cfg.question.find(words) {
            None => Some(0),
            Some((s, m)) => Some(placed.iter().filter(|&&w| s <= w && w < m).count()),
        };
        let newest = words.nodes.last().copied();
        let kind = match newest {
            None => "start",
            Some(n) if g.token(n).is_some_and(|t| t as u32 == self.end) => "end",
            Some(n) if self.spell.token_word(g, n)?.is_some() => "spelled",
            Some(n) => {
                let id = g
                    .token(n)
                    .and_then(|id| usize::try_from(id).ok())
                    .ok_or("missing Token for lexical class")?;
                if self.bound.vocabulary.number(id)? {
                    "number"
                } else {
                    "word"
                }
            }
        };
        let said = (QuantityTypes::lookup(g)).map_or(0, |t| {
            let nodes = &words.nodes;
            (r.clone().filter_map(|i| nodes.get(i)))
                .filter(|&&n| g.attr(n, t.said_value).is_some())
                .count()
        });
        let id = |w: &String| match *w == self.cfg.end_word {
            true => Some(self.end),
            false => self.kernel.config().base_words.get(w).copied(),
        };
        let back = |k: usize| words.len().checked_sub(k).map(|i| id(&words[i]));
        Ok(Features {
            records: state.records.len(),
            question,
            said,
            kind,
            w1: back(1),
            w2: back(2),
        })
    }

    /// The reads' weights and the key row at the word start after the newest Token, with an address table.
    pub(super) fn address_lams(
        &self,
        a: &AddressTable,
        g: &Graph,
        words: &Stream,
    ) -> Result<(f64, Option<f64>, Vec<f64>), String> {
        self.address_lams_of(a, g, words, &self.frame_state(g, words, &words.nodes)?)
    }

    /// [`NumericStep::address_lams`] of the frame state `f`.
    pub(super) fn address_lams_of(
        &self,
        a: &AddressTable,
        g: &Graph,
        words: &Stream,
        f: &FrameState,
    ) -> Result<(f64, Option<f64>, Vec<f64>), String> {
        let row = a.row(&self.features_of(g, words, f)?);
        let key = a.key_of_row(&row);
        // Same address, independent symbol pools. Only the Boolean table
        // can be absent. An absent value estimate cannot mean zero.
        let words = key.iter().map(Option::as_deref);
        let value = a.value.words(words.clone())?;
        let boolean = a
            .boolean
            .as_ref()
            .map(|gate| gate.words(words))
            .transpose()?;
        Ok((value, boolean, row))
    }
}
