//! The frame's records placed in the word stream, and (E7, opt-in) the said Results they stand for.
//!
//! A frame's records come from its text re-tokenised by the numeral tokeniser. A record is placed at a word of the
//! document when the frame's words split into exactly the frame's tokens; otherwise no record is placed and the read
//! is as before. The placement is shared by the rows ([`NumericStep::invoke_row`]'s Q) and the operand binding.

use super::*;
use std::ops::Range;

impl NumericStep {
    /// The word (index in the stream) of each record of the frame `r` of `words`, whose text split into `toks`
    /// tokens; None when the words do not split into those tokens one by one or a record is outside them.
    pub(crate) fn record_words(
        &self,
        words: &[String],
        r: Range<usize>,
        toks: usize,
        state: &QuantityState,
    ) -> Option<Vec<usize>> {
        let mut tok_word: Vec<usize> = Vec::with_capacity(toks);
        for i in r.filter(|&i| words[i] != self.cfg.end_word) {
            let n = self.cfg.tokens.split(&words[i]).len();
            tok_word.extend(std::iter::repeat_n(i, n));
        }
        if tok_word.len() != toks {
            return None;
        }
        (state.records.iter())
            .map(|x| {
                let at = state.sentences.get(x.sentence)?.start + x.position;
                tok_word.get(at).copied()
            })
            .collect()
    }

    /// E7: for each record (at word `record_words[i]`), the Result it stands for: the record's word lies in a span
    /// whose saying has the record's value, and the span expresses a Result with that value that is committed and
    /// neither rejected nor expired (several: the highest weight, then the lowest id). A Result already bound to an
    /// earlier record is not bound again. None: the record is a new Quantity node.
    pub(crate) fn said_operands(
        &self,
        g: &Graph,
        record_words: &[usize],
        state: &QuantityState,
    ) -> Vec<Option<NodeId>> {
        let mut out = vec![None; state.records.len()];
        let Some(t) = QuantityTypes::lookup(g) else {
            return out;
        };
        let yes = Some(&Value::Bool(true));
        let nodes = g.token_nodes();
        // said spans: (first word, words spanned, the Token that says it)
        let spans: Vec<(usize, usize, NodeId)> = (nodes.iter().enumerate())
            .filter_map(|(i, &n)| {
                g.attr(n, t.said_value)?;
                let len = match g.attr(n, t.length) {
                    Some(Value::Int(l)) => num_traits::ToPrimitive::to_usize(l)?,
                    _ => return None,
                };
                Some((i, len, n))
            })
            .collect();
        let mut used: Vec<NodeId> = Vec::new();
        for (i, (&w, rec)) in record_words.iter().zip(&state.records).enumerate() {
            let Some(&(_, _, tok)) = (spans.iter()).find(|s| {
                s.0 <= w && w < s.0 + s.1 && g.attr(s.2, t.said_value) == Some(&rec.value)
            }) else {
                continue;
            };
            let best = (g.edges(tok, t.expresses).into_iter())
                .filter(|e| {
                    g.attr(e.dst, t.committed) == yes
                        && g.attr(e.dst, t.rejected) != yes
                        && g.attr(e.dst, t.expired) != yes
                        && g.attr(e.dst, t.value) == Some(&rec.value)
                        && !used.contains(&e.dst)
                })
                .fold(None::<(f64, NodeId)>, |b, e| match b {
                    Some((bw, bn)) if bw > e.weight || (bw == e.weight && bn < e.dst) => {
                        Some((bw, bn))
                    }
                    _ => Some((e.weight, e.dst)),
                });
            if let Some((_, n)) = best {
                used.push(n);
                out[i] = Some(n);
            }
        }
        out
    }
}
