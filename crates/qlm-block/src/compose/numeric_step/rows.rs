//! The rows of the computation reads at a word start, for fitting outside the engine (INVOKE-001 §2, E3 spec §2).
//!
//! One row per word start: the generic features of the position, read from the graph and the word stream
//! (raw, not binned), the distribution below the reads at the target id, and for each read its candidates
//! (executed derivations) with the target's probability under each. Read only: the read itself must have been made
//! ([`NumericStep::read_with`]). The said form of a value and its first id are the ones today's mixture uses
//! ([`crate::quantity::ValueKernel::said_first_id`]), so a read's `l` is the mixture's read vector at the
//! target.

use super::*;
use crate::compose::ReadPolicy;
use crate::quantity::scorer::{Evidence, Term};
use crate::quantity::{Derivation, Operand};
use serde_json::{json, Value as Json};

mod evidence;
pub use evidence::*;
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
    /// Every candidate with its scorer terms, when the caller asked for evidence (req 40).
    pub terms: Option<Result<CandidateEvidence, NoTerms>>,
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
            let mut j =
                json!({"lam": r.lam, "l": r.l, "count": r.count, "sayable": r.sayable, "top": top});
            if let Some(ts) = &r.terms {
                match ts {
                    Ok(ev) => {
                        j["terms"] = Json::Array(
                            ev.candidates.iter().map(CandidateTerms::to_json).collect(),
                        );
                        j["vectors"] = Json::Array(
                            ev.vectors
                                .iter()
                                .map(|(sentence, v)| json!({"sentence":sentence,"vector":v}))
                                .collect(),
                        );
                    }
                    Err(reason) => {
                        j["terms"] = json!({"none":match reason {NoTerms::Boolean=>"boolean",NoTerms::AcrossSign=>"across_sign",NoTerms::NoGoal=>"no_goal"}})
                    }
                }
            }
            j
        };
        json!({"t": self.t, "word": self.word, "y": self.y, "features": self.features,
               "log_p_lang": self.log_p_lang, "log_p_v1": self.log_p_v1, "answered": self.answered,
               "continues": self.continues, "min_lam": self.min_lam, "value": read(&self.value),
               "boolean": self.boolean.as_ref().map(read)})
    }
}

impl NumericStep {
    /// Every candidate of the read at `goal` with its scorer terms (req 40): the read's Results read back from the graph
    /// (its derivation tree), scored again with evidence by a fresh copy of the read's own policy, and checked against
    /// the read's probabilities on the graph, bit for bit.
    /// Supply the graph as of the read. Probabilities cannot detect a common score shift,
    /// a singleton score change or differences lost to softmax underflow.
    fn read_terms(
        &self,
        g: &Graph,
        words: &Stream,
        goal: NodeId,
        policy: &dyn ReadPolicy,
        max_candidates: usize,
    ) -> Result<CandidateEvidence, RowsRefusal> {
        let t = QuantityTypes::lookup(g).ok_or(RowsRefusal::Read(ReadBack::NoQuantityTypes))?;
        let f = self
            .frame_state(g, words, &words.nodes)
            .map_err(|_| RowsRefusal::Read(ReadBack::Frame))?;
        let caps: Vec<(Id, String)> = (self.cfg.derive.capabilities.iter())
            .map(|c| (c.id, c.name.clone()))
            .collect();
        let search = crate::quantity::derivation_id(&self.cfg.derive)
            .map_err(|_| RowsRefusal::Read(ReadBack::Search))?;
        let (d, nodes) = settle::derivations_of(g, goal, &t, &f.state, &f.nodes, &caps, search)
            .map_err(|_| RowsRefusal::Read(ReadBack::Derivations))?;
        if nodes.len() > max_candidates {
            return Err(RowsRefusal::OutOfCaps {
                what: RowCap::Candidates,
                cap: max_candidates,
                needed: nodes.len(),
            });
        }
        let mut fresh = policy.initial();
        let ev = (fresh.evidence(&f.state, &d.items))
            .ok_or(RowsRefusal::NoEvidence)?
            .map_err(RowsRefusal::Policy)?;
        let crate::compose::ReadTerms { items: ev, vectors } = ev;
        if ev.len() != nodes.len() {
            return Err(RowsRefusal::Count {
                expected: nodes.len(),
                actual: ev.len(),
            });
        }
        let scores = (ev.iter())
            .map(|e| e.total())
            .collect::<Result<Vec<f64>, _>>()
            .map_err(|e| RowsRefusal::Policy(crate::cycle::PolicyError::Evidence(e)))?;
        // the read's own probabilities, by the same function the read used
        let probs = crate::quantity::softmax(&scores).ok_or(RowsRefusal::NoDistribution)?;
        if let Some(item) =
            (probs.iter().zip(&d.probs)).position(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(RowsRefusal::NotTheReadsScores { item });
        }
        let candidates = (ev.into_iter().enumerate())
            .map(|(i, evidence)| CandidateTerms {
                earlier_node: match evidence.terms.first() {
                    Some(Term::Earlier { item, .. }) if *item < i => Some(nodes[*item]),
                    _ => None,
                },
                value: d.items[i].value.clone(),
                probability: d.probs[i],
                committed: crate::quantity::graph::result_status(g, nodes[i], &t).0,
                item: i,
                node: nodes[i],
                level: d.items[i].level,
                ops: tree_ops(&d.items, i),
                score: scores[i],
                evidence,
            })
            .collect();
        Ok(CandidateEvidence {
            chosen: g.edges(goal, t.asked).first().map(|e| e.dst),
            policy: policy.identity(),
            candidates,
            vectors,
        })
    }

    /// Inspect only the live offer on the reconstructed graph. No new selection is made here.
    pub(crate) fn offer_terms(
        &self,
        g: &Graph,
        policy: &dyn ReadPolicy,
    ) -> Result<Option<(NodeId, CandidateEvidence)>, RowsRefusal> {
        let words = self.stream(g).map_err(RowsRefusal::Session)?;
        let Some(offer) = self
            .offer(g, words.nodes.last().copied())
            .map_err(RowsRefusal::Session)?
        else {
            return Ok(None);
        };
        let Some(goal) = offer.goal.filter(|_| offer.cont.is_none()) else {
            return Ok(None);
        };
        let cap = (self.cfg.derive.max_expansions as usize).saturating_add(words.len());
        self.read_terms(g, &words, goal, policy, cap)
            .map(|terms| Some((goal, terms)))
    }

    /// Diagnostic filtering of a future target. A completed spelling
    /// has no base row. No predictive feature reads the target.
    pub(crate) fn target_number(&self, y: u32, spelling: Option<&str>) -> Result<bool, String> {
        if let Some(word) = spelling {
            let tokens = self.cfg.tokens.split(word);
            let mentions =
                crate::quantity::mention::parse_segment(&tokens, &self.bound.lexicon, &self.alu)?;
            return Ok(mentions.iter().any(|m| m.in_frame(true)));
        }
        if y == self.end || y as usize >= self.base_words() {
            return Ok(false);
        }
        self.bound.vocabulary.number(y as usize)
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
        evidence: Option<(&EvidenceCaps, &dyn ReadPolicy)>,
    ) -> Result<Option<InvokeRow>, RowsRefusal> {
        if self.spell.open(g).is_some() {
            return Ok(None);
        }
        let words = self.stream(g).map_err(RowsRefusal::Session)?;
        let o = (self
            .offer(g, words.nodes.last().copied())
            .map_err(RowsRefusal::Session)?)
        .ok_or_else(|| {
            RowsRefusal::Session("the numeric read of this word start has not been made".into())
        })?;
        let newest = words.nodes.last().copied();
        // the features of this word start: the one function an address table keys the reads' weights by
        let f = self.features(g, &words).map_err(RowsRefusal::Session)?;
        let back = |k: usize| words.len().checked_sub(k).map(|i| words[i].clone());
        let class = |w: &Option<String>| match (classes, w) {
            (Some(c), Some(w)) => Some(c.get(w).cloned().unwrap_or_default()),
            _ => None,
        };
        let (w1, w2) = (back(1), back(2));
        // with an address table: the key the reads' weights were looked up under (as the read wrote it)
        let key = match (self.bound.value.columns.as_ref(), newest) {
            (None, _) => None,
            (Some(a), Some(n)) if o.cont.is_none() => {
                Some(a.read_key(g, n).map_err(RowsRefusal::Session)?)
            }
            // No gate is run before the first Token or on a sign continuation.
            (Some(a), _) => Some(a.key(&f).map_err(RowsRefusal::Session)?),
        };
        // the value read: its candidates from the Goal's candidate edges, in derivation order
        let given = o.cont.clone().unwrap_or_else(|| o.given.clone());
        let mut cands: Vec<InvokeCandidate> = Vec::new();
        if let (Some(goal), None, Some(t)) = (o.goal, &o.cont, QuantityTypes::lookup(g)) {
            let candidate = g
                .types
                .get(crate::quantity::graph::names::CANDIDATE)
                .ok_or_else(|| RowsRefusal::Session("a Goal without candidate edges".into()))?;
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
        // the scorer terms of every candidate, when asked (only a read with derivations has them)
        let terms = match (evidence, o.goal, &o.cont) {
            (Some((c, p)), Some(goal), None) => {
                Some(Ok(self.read_terms(g, &words, goal, p, c.max_candidates)?))
            }
            (Some(_), _, Some(_)) => Some(Err(NoTerms::AcrossSign)),
            (Some(_), None, None) => Some(Err(NoTerms::NoGoal)),
            _ => None,
        };
        let value = InvokeRead {
            lam: given.lam,
            l,
            count,
            sayable,
            top,
            terms,
        };
        // the Boolean read, whatever its gate weight
        let boolean = match self
            .answer_lam(g, &words, &o)
            .map_err(RowsRefusal::Session)?
        {
            None => None,
            Some(lam) => {
                let answers = if self.memory {
                    self.answer_dist(g, &words)
                        .map_err(RowsRefusal::Session)?
                        .unwrap_or_default()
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
                    terms: evidence.map(|_| Err(NoTerms::Boolean)),
                })
            }
        };
        let mut features = json!({"R": f.records, "Q": f.question, "K": f.kind, "w1": w1, "w2": w2,
                              "c1": class(&w1), "c2": class(&w2), "M": margin, "P": f.said});
        if let Some(k) = key {
            features["key"] = json!(k);
        }
        Ok(Some(InvokeRow {
            t: 0,
            word: words.len(),
            y,
            features,
            log_p_lang: lp.get(y as usize).copied().ok_or_else(|| {
                RowsRefusal::Session("the target outside the distribution".into())
            })?,
            log_p_v1: f64::NAN,
            answered: newest.is_some_and(|n| flag(g, n, NUMERIC_ANSWERED)),
            continues: o.cont.is_some(),
            min_lam: self.cfg.min_lam,
            value,
            boolean,
        }))
    }
}
