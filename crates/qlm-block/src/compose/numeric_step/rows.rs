//! The rows of the computation reads at a word start, for fitting outside the engine (INVOKE-001 §2, E3 spec §2).
//!
//! One row per word start: the generic features of the position, read from the graph and the word stream
//! (raw, not binned), the distribution below the reads at the target id, and for each read its candidates
//! (executed derivations) with the target's probability under each. Read only: the read itself must have been made
//! ([`NumericStep::read_with`]). The said form of a value and its first id are the ones today's mixture uses
//! ([`crate::quantity::ValueReadSession::said_first_id`]), so a read's `l` is the mixture's read vector at the
//! target.

use super::*;
use crate::compose::ReadPolicy;
use crate::quantity::scorer::{Evidence, Term};
use crate::quantity::{Derivation, Operand};
use serde_json::{json, Value as Json};

/// The caller's caps on the scorer evidence a row request carries (req 40): no defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvidenceCaps {
    /// Rows with evidence, at most.
    pub max_rows: usize,
    /// Candidates of one read, at most.
    pub max_candidates: usize,
}

/// Which cap a request went past.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowCap {
    Rows,
    Candidates,
}

/// Why a row's evidence is refused (typed; a String only at the request's boundary).
#[derive(Clone, Debug, PartialEq)]
pub enum RowsRefusal {
    /// More rows or candidates than the caller's cap.
    OutOfCaps {
        what: RowCap,
        cap: usize,
        needed: usize,
    },
    /// The read's policy gives no terms (a caller's policy, or none).
    NoEvidence,
    /// The policy's evidence does not make the read's own probabilities (on the graph) at item `item`, bit for bit.
    NotTheReadsScores { item: usize },
    /// The scorer refused (an operation without a symbol, terms out of order, ...).
    Policy(crate::cycle::PolicyError),
    /// The read's Results could not be read back from the graph.
    Read(String),
}

impl std::fmt::Display for RowsRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RowsRefusal::OutOfCaps { what, cap, needed } => {
                write!(f, "row evidence refused: {needed} {what:?} past the caller's cap of {cap}")
            }
            RowsRefusal::NoEvidence => {
                write!(f, "row evidence refused: the read's policy gives no terms (a caller's policy)")
            }
            RowsRefusal::NotTheReadsScores { item } => write!(
                f,
                "row evidence refused: the policy's evidence does not make the read's probability of item {item}"
            ),
            RowsRefusal::Policy(e) => write!(f, "row evidence refused: {e}"),
            RowsRefusal::Read(e) => write!(f, "row evidence refused: {e}"),
        }
    }
}

impl From<RowsRefusal> for String {
    fn from(e: RowsRefusal) -> String {
        e.to_string()
    }
}

/// One candidate of a read with its scorer terms (req 40): its item index among the read's candidates (derivation
/// order, records first), its node, level, the operations of its derivation tree by name (the earliest step first),
/// its score and the evidence that makes it (`Term::Earlier` names an item index of the same list).
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateTerms {
    pub item: usize,
    pub node: NodeId,
    pub level: usize,
    pub ops: Vec<String>,
    pub score: f64,
    pub evidence: Evidence,
}

impl CandidateTerms {
    pub fn to_json(&self) -> Json {
        let terms: Vec<Json> = (self.evidence.terms.iter())
            .map(|t| match t {
                Term::Earlier { item, score } => json!({"earlier": item, "score": score}),
                Term::Bucket { bucket, weight } => json!({"bucket": bucket, "weight": weight}),
                Term::Dense {
                    block,
                    sentence,
                    value,
                } => json!({"dense": block, "sentence": sentence, "value": value}),
            })
            .collect();
        json!({"item": self.item, "node": self.node, "level": self.level, "ops": self.ops,
               "score": self.score, "terms": terms})
    }
}

/// The operations of item `i`'s derivation tree by name, the earliest step first.
fn tree_ops(items: &[Derivation], i: usize) -> Vec<String> {
    let mut out = Vec::new();
    for o in &items[i].operands {
        if let Operand::Derived(j) = *o {
            out.extend(tree_ops(items, j));
        }
    }
    if let Some(op) = &items[i].op {
        out.push(op.name());
    }
    out
}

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
    /// Every candidate with its scorer terms, when the caller asked for evidence (req 40); None otherwise, and for a
    /// read with no derivations (across a sign word, the Boolean read).
    pub terms: Option<Vec<CandidateTerms>>,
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
                j["terms"] = Json::Array(ts.iter().map(CandidateTerms::to_json).collect());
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
    pub(crate) fn read_terms(
        &self,
        g: &Graph,
        words: &[String],
        goal: NodeId,
        policy: &dyn ReadPolicy,
        max_candidates: usize,
    ) -> Result<Vec<CandidateTerms>, RowsRefusal> {
        let t = QuantityTypes::lookup(g)
            .ok_or(RowsRefusal::Read("a read without quantity types".into()))?;
        let f = self.frame_state(g, words).map_err(RowsRefusal::Read)?;
        let caps: Vec<(Id, String)> = (self.cfg.derive.capabilities.iter())
            .map(|c| (c.id, c.name.clone()))
            .collect();
        let search = crate::quantity::derivation_id(&self.cfg.derive).map_err(RowsRefusal::Read)?;
        let (d, nodes) = settle::derivations_of(g, goal, &t, &f.state, &f.nodes, &caps, search)
            .map_err(RowsRefusal::Read)?;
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
        let scores = (ev.iter())
            .map(|e| e.total())
            .collect::<Result<Vec<f64>, _>>()
            .map_err(|e| RowsRefusal::Policy(crate::cycle::PolicyError::Evidence(e)))?;
        // the read's own probabilities, by the same function the read used
        let probs = crate::quantity::softmax(&scores);
        if let Some(item) =
            (probs.iter().zip(&d.probs)).position(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(RowsRefusal::NotTheReadsScores { item });
        }
        (ev.into_iter().enumerate())
            .map(|(i, evidence)| {
                Ok(CandidateTerms {
                    item: i,
                    node: nodes[i],
                    level: d.items[i].level,
                    ops: tree_ops(&d.items, i),
                    score: scores[i],
                    evidence,
                })
            })
            .collect()
    }

    /// The base vocabulary's word of id `y` (None for END and ids beyond the base).
    pub(crate) fn base_word(&self, y: u32) -> Option<String> {
        (y != self.end).then(|| self.words.get(y as usize).cloned())?
    }

    /// Whether `word` is a number, as the frame's record reader reads one (the lexicon's data): the one segment
    /// parser over the word's tokens, as a frame of one segment.
    pub(crate) fn is_number(&self, word: &str) -> Result<bool, String> {
        use crate::quantity::mention::{frame_records, parse_segment, FrameSegment};
        let tokens = self.cfg.tokens.split(word);
        let lex = &self.data.lexicon;
        let mentions = parse_segment(&tokens, lex, &self.alu)?;
        let one = [FrameSegment {
            tokens: &tokens,
            mentions: &mentions,
        }];
        Ok(!frame_records(&one, lex).is_empty())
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
                .get(crate::quantity::graph::names::CANDIDATE)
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
        // the scorer terms of every candidate, when asked (only a read with derivations has them)
        let terms = match (evidence, o.goal, &o.cont) {
            (Some((c, p)), Some(goal), None) => {
                Some(self.read_terms(g, &words, goal, p, c.max_candidates)?)
            }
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
                    terms: None,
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
