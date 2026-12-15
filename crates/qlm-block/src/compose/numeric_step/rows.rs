//! The rows of the computation reads at a word start, for fitting outside the engine (INVOKE-001 §2, E3 spec §2).
//!
//! One row per word start: the generic features of the position, read from the graph and the word stream
//! (raw, not binned), the distribution below the reads at the target id, and for each read its candidates
//! (executed derivations) with the target's probability under each. Read only: the read itself must have been made
//! ([`NumericStep::read_with`]). The said form of a value and its first id are the ones today's mixture uses
//! ([`crate::quantity::ValueReadSession::said_first_id`]), so a read's `l` is the mixture's read vector at the
//! target.

use super::*;
use serde_json::{json, Value as Json};

/// One candidate of a read: its Result node (None for a value read across a sign word), the value as said, its
/// probability in the read and its result confidence (1 for an executed Result; refused ones are never written).
#[derive(Clone, Debug, PartialEq)]
pub struct InvokeCandidate {
    pub node: Option<NodeId>,
    pub value: String,
    pub q: f64,
    pub c_res: f64,
}

/// One read at a word start: its gate weight today, the target's probability under the read
/// (sum over candidates of q · c_res · p_express(y | value), q renormalised over the candidates that can be said, as
/// today's mixture does), the number of candidates, the mass of those that can be said, and the top candidates.
#[derive(Clone, Debug, PartialEq)]
pub struct InvokeRead {
    pub lam: f64,
    pub l: f64,
    pub count: usize,
    pub sayable: f64,
    pub top: Vec<InvokeCandidate>,
}

/// One row: the target id `y` at position `t` of the ids (word `word` of the word stream), the features, the
/// log-probability of `y` below the reads and under today's composition, and the reads.
#[derive(Clone, Debug, PartialEq)]
pub struct InvokeRow {
    pub t: usize,
    pub word: usize,
    pub y: u32,
    pub features: Json,
    pub log_p_lang: f64,
    pub log_p_v1: f64,
    pub answered: bool,
    pub continues: bool,
    pub min_lam: f64,
    pub value: InvokeRead,
    pub boolean: Option<InvokeRead>,
}

impl InvokeRow {
    pub fn to_json(&self) -> Json {
        let read = |r: &InvokeRead| {
            let top: Vec<Json> = (r.top.iter())
                .map(|c| json!({"node": c.node, "value": c.value, "q": c.q, "c_res": c.c_res}))
                .collect();
            json!({"lam": r.lam, "l": r.l, "count": r.count, "sayable": r.sayable, "top": top})
        };
        json!({"t": self.t, "word": self.word, "y": self.y, "features": self.features,
               "log_p_lang": self.log_p_lang, "log_p_v1": self.log_p_v1, "answered": self.answered,
               "continues": self.continues, "min_lam": self.min_lam, "value": read(&self.value),
               "boolean": self.boolean.as_ref().map(read)})
    }
}

impl NumericStep {
    /// The base vocabulary's word of id `y` (None for END and ids beyond the base).
    pub(crate) fn base_word(&self, y: u32) -> Option<String> {
        (y != self.end).then(|| self.words.get(y as usize).cloned())?
    }

    /// Whether `word` is a number, as the frame's record reader reads one (the lexicon's data).
    pub(crate) fn is_number(&self, word: &str) -> Result<bool, String> {
        let one = QuantityState::read(&self.cfg.tokens.split(word), &self.data.lexicon, &self.alu)?;
        Ok(!one.records.is_empty())
    }

    /// The row of the word start after the newest Token for target `y`, given the distribution below the reads
    /// `lp`. None inside a spelled word. `classes` maps a word to its acquired class (model data supplied by the
    /// caller); the previous words' classes are reported when it is given.
    pub(crate) fn invoke_row(
        &self,
        g: &Graph,
        lp: &[f64],
        y: u32,
        top_k: usize,
        classes: Option<&HashMap<String, String>>,
    ) -> Result<Option<InvokeRow>, String> {
        if self.spell.open(g).is_some() {
            return Ok(None);
        }
        let words = self.words(g);
        let o = (self.offer(g, &words)?)
            .ok_or("the numeric read of this word start has not been made")?;
        let newest = g.token_nodes().last().copied();
        let lex = &self.data.lexicon;
        // the frame, its records, and each record's word in the stream (None when the frame's tokens do not split
        // word by word: then no record is placed)
        let r = frame(&words, lex);
        let text = frame_text(&words[r.clone()], &self.cfg.end_word);
        let toks = self.cfg.tokens.split(&text);
        let state = QuantityState::read(&toks, lex, &self.alu)?;
        let mut tok_word: Vec<usize> = Vec::new();
        for i in r.clone().filter(|&i| words[i] != self.cfg.end_word) {
            let n = self.cfg.tokens.split(&words[i]).len();
            tok_word.extend(std::iter::repeat_n(i, n));
        }
        let placed = (tok_word.len() == toks.len()).then_some(&tok_word);
        let record_word = |x: &crate::quantity::Record| {
            let at = state.sentences.get(x.sentence)?.start + x.position;
            placed.and_then(|w| w.get(at).copied())
        };
        let q_records = match self.cfg.question.find(&words) {
            None => Some(0),
            Some((s, m)) => (placed.is_some()).then(|| {
                (state.records.iter())
                    .filter(|x| record_word(x).is_some_and(|w| s <= w && w < m))
                    .count()
            }),
        };
        let kind = match newest {
            None => "start",
            Some(n) if g.token(n).is_some_and(|t| t as u32 == self.end) => "end",
            Some(n) if self.spell.token_word(g, n).is_some() => "spelled",
            Some(_) if self.is_number(&words[words.len() - 1])? => "number",
            Some(_) => "word",
        };
        let back = |k: usize| words.len().checked_sub(k).map(|i| words[i].clone());
        let class = |w: &Option<String>| match (classes, w) {
            (Some(c), Some(w)) => Some(c.get(w).cloned().unwrap_or_default()),
            _ => None,
        };
        let (w1, w2) = (back(1), back(2));
        let said = (QuantityTypes::lookup(g)).map_or(0, |t| {
            let nodes = g.token_nodes();
            (r.clone().filter_map(|i| nodes.get(i)))
                .filter(|&&n| g.attr(n, t.said_value).is_some())
                .count()
        });
        // the value read: its candidates from the Goal's candidate edges, in derivation order
        let given = o.cont.clone().unwrap_or_else(|| o.given.clone());
        let mut cands: Vec<InvokeCandidate> = Vec::new();
        if let (Some(goal), None, Some(t)) = (o.goal, &o.cont, QuantityTypes::lookup(g)) {
            let candidate = g
                .types
                .get("candidate")
                .ok_or("a Goal without candidate edges")?;
            for e in g.edges(goal, candidate) {
                let Some(v) = g.attr(e.dst, t.value) else {
                    continue;
                };
                if let Some(s) = self.cfg.expression.text(v) {
                    cands.push(InvokeCandidate {
                        node: Some(e.dst),
                        value: s,
                        q: e.weight,
                        c_res: 1.0,
                    });
                } else {
                    cands.push(InvokeCandidate {
                        node: Some(e.dst),
                        value: v.to_string(),
                        q: e.weight,
                        c_res: 0.0,
                    });
                }
            }
        } else {
            // across a sign word (or without a Goal): the said values the read gives, one candidate each
            for (s, p) in &given.values {
                cands.push(InvokeCandidate {
                    node: None,
                    value: s.clone(),
                    q: *p,
                    c_res: 1.0,
                });
            }
        }
        let sayable: f64 = cands.iter().filter(|c| c.c_res > 0.0).map(|c| c.q).sum();
        let l = if sayable > 0.0 {
            (cands.iter())
                .filter(|c| c.c_res > 0.0 && self.kernel.said_first_id(&c.value).0 == y)
                .map(|c| c.q / sayable)
                .sum()
        } else {
            0.0
        };
        let margin = {
            let mut q: Vec<f64> = cands.iter().map(|c| c.q).collect();
            q.sort_by(|a, b| b.total_cmp(a));
            match (q.first(), q.get(1)) {
                (Some(&a), Some(&b)) if a > 0.0 && b > 0.0 => Some(a.ln() - b.ln()),
                _ => None,
            }
        };
        let count = cands.len();
        let mut top = cands;
        top.sort_by(|a, b| b.q.total_cmp(&a.q));
        top.truncate(top_k);
        let value = InvokeRead {
            lam: given.lam,
            l,
            count,
            sayable,
            top,
        };
        // the Boolean read, whatever its gate weight
        let boolean = match self.answer_lam(&words)? {
            None => None,
            Some(lam) => {
                let answers = if self.memory {
                    self.answer_dist(g, &words)?.unwrap_or_default()
                } else {
                    Vec::new()
                };
                let index = &self.kernel.config().base_words;
                let tot: f64 = answers.iter().map(|a| a.1).sum();
                let l = (answers.iter())
                    .filter(|a| index.get(&a.0) == Some(&y))
                    .map(|a| a.1)
                    .sum();
                let mut top: Vec<InvokeCandidate> = (answers.iter())
                    .map(|a| InvokeCandidate {
                        node: None,
                        value: a.0.clone(),
                        q: a.1,
                        c_res: 1.0,
                    })
                    .collect();
                let count = top.len();
                top.sort_by(|a, b| b.q.total_cmp(&a.q));
                top.truncate(top_k);
                Some(InvokeRead {
                    lam,
                    l,
                    count,
                    sayable: tot,
                    top,
                })
            }
        };
        let features = json!({"R": state.records.len(), "Q": q_records, "K": kind, "w1": w1, "w2": w2,
                              "c1": class(&w1), "c2": class(&w2), "M": margin, "P": said});
        Ok(Some(InvokeRow {
            t: 0,
            word: words.len(),
            y,
            features,
            log_p_lang: lp
                .get(y as usize)
                .copied()
                .ok_or("the target outside the distribution")?,
            log_p_v1: f64::NAN,
            answered: newest.is_some_and(|n| flag(g, n, NUMERIC_ANSWERED)),
            continues: o.cont.is_some(),
            min_lam: self.cfg.min_lam,
            value,
            boolean,
        }))
    }
}
