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
/// probability in the read, its result confidence (1 for an executed Result; refused ones are never written) and,
/// for a value read's candidate, the derivation it is (read from the graph).
#[derive(Clone, Debug, PartialEq)]
pub struct InvokeCandidate {
    pub node: Option<NodeId>,
    pub value: String,
    pub q: f64,
    pub c_res: f64,
    pub derivation: Option<CandidateDerivation>,
}

/// A candidate's derivation, read from the graph (the Result's operation, its `derived_from` edges in order and its
/// level): the root operation (None: the candidate is a record), the expression ("6 - 2", "(6 - 2) * 3"), the
/// records it consumed in order as their word indices in the word stream (`{"result": node}` for a record that is
/// a bound Result (E7), null for a record not placed in the word stream), and its depth (0 for a record).
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateDerivation {
    pub op: Option<String>,
    pub expr: String,
    pub operands: Vec<Json>,
    pub depth: usize,
}

impl InvokeCandidate {
    fn new(node: Option<NodeId>, value: String, q: f64, c_res: f64) -> InvokeCandidate {
        InvokeCandidate {
            node,
            value,
            q,
            c_res,
            derivation: None,
        }
    }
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
                .map(|c| {
                    let mut j =
                        json!({"node": c.node, "value": c.value, "q": c.q, "c_res": c.c_res});
                    if let Some(d) = &c.derivation {
                        j["op"] = json!(d.op);
                        j["expr"] = json!(d.expr);
                        j["operands"] = json!(d.operands);
                        j["depth"] = json!(d.depth);
                    }
                    j
                })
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

    /// The base ids whose word the frame's record reader reads as a number (END excluded), in id order; read once.
    pub(crate) fn number_ids(&self) -> Result<&[u32], String> {
        if let Some(v) = self.numbers.get() {
            return Ok(v);
        }
        let mut v = Vec::new();
        for (i, w) in self.words.iter().enumerate() {
            if i as u32 != self.end && self.is_number(w)? {
                v.push(i as u32);
            }
        }
        Ok(self.numbers.get_or_init(|| v))
    }

    /// N: the mass the distribution `lp` (log-probabilities) gives the base words read as numbers, summed in id order.
    pub(crate) fn number_mass(&self, lp: &[f64]) -> Result<f64, String> {
        let ids = self.number_ids()?;
        Ok(ids
            .iter()
            .filter_map(|&y| lp.get(y as usize))
            .map(|l| l.exp())
            .sum())
    }

    /// The derivation candidate `n` is, read from the graph: records are the Goal's first candidates, in record order
    /// (`records`: node → record index; `placed`: each record's word).
    fn derivation_of(
        &self,
        g: &Graph,
        t: &QuantityTypes,
        n: NodeId,
        records: &HashMap<NodeId, usize>,
        placed: Option<&[usize]>,
    ) -> Result<CandidateDerivation, String> {
        let text = |n: NodeId| -> Result<String, String> {
            let v = g
                .attr(n, t.value)
                .ok_or_else(|| format!("node {n} has no value"))?;
            Ok(self.cfg.expression.text(v).unwrap_or_else(|| v.to_string()))
        };
        if let Some(&i) = records.get(&n) {
            let operand = match g.kind(n) {
                Some(NodeKind::Result) => json!({"result": n}),
                _ => json!(placed.and_then(|p| p.get(i))),
            };
            return Ok(CandidateDerivation {
                op: None,
                expr: text(n)?,
                operands: vec![operand],
                depth: 0,
            });
        }
        if g.kind(n) != Some(NodeKind::Result) {
            return Err(format!("candidate {n} is neither a record nor a Result"));
        }
        let op = (g.provenance(n))
            .map(|p| p.op.clone())
            .ok_or("a Result without provenance")?;
        let mut parts = Vec::new();
        let (mut operands, mut depth) = (Vec::new(), 0);
        for e in g.edges(n, t.derived_from) {
            let d = self.derivation_of(g, t, e.dst, records, placed)?;
            parts.push(match d.op {
                Some(_) => format!("({})", d.expr),
                None => d.expr,
            });
            operands.extend(d.operands);
            depth = depth.max(d.depth + 1);
        }
        let sym = match op.as_str() {
            "ADD" => "+",
            "SUB" => "-",
            "MUL" => "*",
            "DIV" => "/",
            o => o,
        };
        Ok(CandidateDerivation {
            expr: parts.join(&format!(" {sym} ")),
            op: Some(op),
            operands,
            depth,
        })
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
        // the features of this word start: the one function an address table keys the reads' weights by
        let f = self.features(g, &words)?;
        let back = |k: usize| words.len().checked_sub(k).map(|i| words[i].clone());
        let class = |w: &Option<String>| match (classes, w) {
            (Some(c), Some(w)) => Some(c.get(w).cloned().unwrap_or_default()),
            _ => None,
        };
        let (w1, w2) = (back(1), back(2));
        // with an address table: the key the reads' weights were looked up under (as the read wrote it)
        let key = (self.data.address.as_ref()).map(|a| {
            let row = (newest.zip(g.types.get(NUMERIC_READ_KEY)))
                .and_then(|(n, t)| g.dense(n, t).map(<[f64]>::to_vec))
                .unwrap_or_else(|| a.row(&f));
            a.key_of_row(&row)
        });
        // the value read: its candidates from the Goal's candidate edges, in derivation order
        let given = o.cont.clone().unwrap_or_else(|| o.given.clone());
        let mut cands: Vec<InvokeCandidate> = Vec::new();
        if let (Some(goal), None, Some(t)) = (o.goal, &o.cont, QuantityTypes::lookup(g)) {
            let candidate = g
                .types
                .get("candidate")
                .ok_or("a Goal without candidate edges")?;
            // the records are the Goal's first candidates, in record order (every item is linked, in item order)
            let (_, state, placed) = self.frame_state(&words)?;
            let edges = g.edges(goal, candidate);
            if edges.len() < state.records.len() {
                return Err("a Goal with fewer candidates than the frame's records".into());
            }
            let records: HashMap<NodeId, usize> = (edges.iter().take(state.records.len()))
                .enumerate()
                .map(|(i, e)| (e.dst, i))
                .collect();
            for e in edges {
                let Some(v) = g.attr(e.dst, t.value) else {
                    continue;
                };
                let (said, c_res) = match self.cfg.expression.text(v) {
                    Some(s) => (s, 1.0),
                    None => (v.to_string(), 0.0),
                };
                let mut c = InvokeCandidate::new(Some(e.dst), said, e.weight, c_res);
                c.derivation =
                    Some(self.derivation_of(g, &t, e.dst, &records, placed.as_deref())?);
                cands.push(c);
            }
        } else {
            // across a sign word (or without a Goal): the said values the read gives, one candidate each
            for (s, p) in &given.values {
                cands.push(InvokeCandidate::new(None, s.clone(), *p, 1.0));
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
        let boolean = match self.answer_lam(g, &words)? {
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
                    .map(|a| InvokeCandidate::new(None, a.0.clone(), a.1, 1.0))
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
        let mut features = json!({"R": f.records, "Q": f.question, "K": f.kind, "w1": w1, "w2": w2,
                              "c1": class(&w1), "c2": class(&w2), "M": margin, "P": f.said,
                              "N": self.number_mass(lp)?});
        if let Some(k) = key {
            features["key"] = json!(k);
        }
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
