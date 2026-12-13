//! **The computation reads above the open vocabulary**: the value read (computed quantities
//! said through the language interface) and the Boolean read (an answer table on a comparison's
//! status), one [`TopStage`] over [`crate::quantity::ValueReadSession`].
//!
//! At a word start (configured data throughout):
//! - **Boolean read:** λb = a [`CountedGate`] on the key (last two words, first word of the
//!   latest question); where λb ≥ `min_lam`, the [`Comparison`] status of the latest question's
//!   words against the stack's [`SlotMemory`] selects P(answer | status) from the
//!   [`AnswerTable`].
//! - **Value read:** λ = a [`CountedGate`] on the key (last two words, first two words of the
//!   latest question); where λ ≥ `min_lam`, the current question frame ([`frame`]) is split
//!   into tokens ([`NumeralTokens`]), read as a [`QuantityState`], its derivations enumerated
//!   and executed by the ALU and scored by a pluggable [`ReadPolicy`], and the said values'
//!   distribution ([`Expression`]) is mixed in.
//! - After a read's answer word, the END mixture μ = (post_n + a) / (post_n + a + b) (the value
//!   gate's a, b).
//!
//! Reference: `q-lm-arch/v6/numread.py` (`_NS`, `qtype`, `frame`, `NumReadBackend.lam`,
//! `lam_bool`) and `v6/boolread.py` (`status`, `question_ids`).

use super::top::{QuestionSpan, TopContext, TopStage};
use super::trace::{self, ReadRecord, ValueTrace};
use crate::compare::{AnswerTable, Comparison};
use crate::counted_gate::CountedGate;
use crate::quantity::graph::{
    answer_values, commit_results, derive_on_graph, write_records, write_said, QuantityTypes,
};
use crate::quantity::scorer::TemplateScorer;
use crate::quantity::{
    frame, AnswerRead, Derivation, DerivationPolicy, Derivations, DeriveConfig, Expression,
    NumeralTokens, QuantityLexicon, QuantityState, ValueRead, ValueReadConfig, ValueReadSession,
};
use crate::slots::SlotMemory;
use crate::spell::SpellVocab;
use qlm_alu::{Alu, Limits};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, NodeKind, Provenance, SharedGraph, StateBudgets};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

/// Scores the derivations of a frame (the learned selector; pluggable). `begin` is called with
/// the frame's text (its words joined by single spaces) before its derivations are scored.
pub trait ReadPolicy {
    fn begin(&mut self, text: &str) -> Result<(), String>;
    fn score(
        &mut self,
        state: &QuantityState,
        items: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, String>;
}

/// The engine's own scorer reads the frame's records, not its text.
impl ReadPolicy for TemplateScorer {
    fn begin(&mut self, _text: &str) -> Result<(), String> {
        Ok(())
    }
    fn score(
        &mut self,
        state: &QuantityState,
        items: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, String> {
        DerivationPolicy::score(self, state, items, new)
    }
}

struct Adapter<'a>(&'a mut dyn ReadPolicy);

impl DerivationPolicy for Adapter<'_> {
    fn score(
        &mut self,
        state: &QuantityState,
        items: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, String> {
        self.0.score(state, items, new)
    }
}

/// How a gate key is formed: the last two words, then the first `question_words` words of the
/// latest question (no question: that many "no word" components; an empty question type: the
/// same if `empty_as_none`, else nothing, i.e. padding).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuestionKey {
    pub question_words: usize,
    pub empty_as_none: bool,
}

/// The computation reads' settings (no tables: those are [`NumericData`]).
#[derive(Clone, Debug)]
pub struct NumericReadConfig {
    pub derive: DeriveConfig,
    /// ALU limits (bits of a result, of intermediate work).
    pub result_bits: u64,
    pub work_bits: u64,
    /// Which values are said.
    pub expression: Expression,
    /// A read applies where its gate's λ ≥ min_lam.
    pub min_lam: f64,
    /// Answer lines seen ending right after the answer (0: no END mixture).
    pub post_n: f64,
    /// The sign word of a negative value.
    pub sign: String,
    pub tokens: NumeralTokens,
    pub question: QuestionSpan,
    pub value_key: QuestionKey,
    pub bool_key: QuestionKey,
    /// The word the end token stands for in the word stream (it is not part of a frame).
    pub end_word: String,
}

/// The Boolean read's data.
#[derive(Clone, Debug)]
pub struct BooleanData {
    pub gate: Arc<CountedGate>,
    pub comparison: Arc<Comparison>,
    pub table: Arc<AnswerTable>,
}

/// The computation reads' data.
#[derive(Clone, Debug)]
pub struct NumericData {
    pub lexicon: Arc<QuantityLexicon>,
    pub value_gate: Arc<CountedGate>,
    pub boolean: Option<BooleanData>,
}

/// A said value awaiting its Token node: the Goal it responds to, the exact value, the retained Results that
/// produced that value (with their probability in the read), and how many Token nodes the value spans.
struct Said {
    goal: NodeId,
    value: qlm_alu::Value,
    results: Vec<(NodeId, f64)>,
    tokens: usize,
}

/// One document's computation reads.
pub struct NumericStage {
    cfg: Arc<NumericReadConfig>,
    data: NumericData,
    alu: Alu,
    policy: Box<dyn ReadPolicy>,
    session: ValueReadSession,
    /// The value read at the word start of this many words, with its derivations.
    cache: Option<(usize, ValueRead, Option<Arc<ReadRecord>>)>,
    /// Inside a spelled word that started where the read offered values: its characters.
    spelled: Option<(usize, String)>,
    /// After the read's sign word: where it started.
    signed: Option<usize>,
    /// The emitted values' traces.
    traces: Vec<ValueTrace>,
    /// A value said by the token being pushed, to be written on the graph once its Token node is there.
    said: Option<Said>,
    /// Reads computed (derivations run), for diagnostics.
    reads: usize,
    /// A placeholder distribution for pushes that do not read the one below.
    zeros: Vec<f64>,
    /// The document's working graph: each read runs in a region of it.
    graph: SharedGraph,
}

fn gate_key<'w>(words: &'w [String], span: &QuestionSpan, k: QuestionKey) -> Vec<Option<&'w str>> {
    let n = words.len();
    let mut key = vec![
        (n > 1).then(|| words[n - 2].as_str()),
        words.last().map(|w| w.as_str()),
    ];
    match span.qtype(words, k.question_words) {
        None => key.extend(std::iter::repeat_n(None, k.question_words)),
        Some(q) if q.is_empty() && k.empty_as_none => {
            key.extend(std::iter::repeat_n(None, k.question_words))
        }
        Some(q) => key.extend(q.iter().map(|w| Some(w.as_str()))),
    }
    key
}

impl NumericStage {
    pub fn new(
        cfg: Arc<NumericReadConfig>,
        data: NumericData,
        vocab: SpellVocab,
        base_words: Arc<HashMap<String, u32>>,
        end: u32,
        policy: Box<dyn ReadPolicy>,
        graph: SharedGraph,
    ) -> Result<Self, String> {
        cfg.derive.check()?;
        cfg.expression.check()?;
        let g = data.value_gate.params();
        let post_mu = if cfg.post_n > 0.0 {
            crate::select::rate(cfg.post_n, cfg.post_n, g.a, g.b)
        } else {
            0.0
        };
        let n_ext = vocab.len();
        let session = ValueReadSession::new(ValueReadConfig {
            vocab,
            base_words,
            end,
            sign: cfg.sign.clone(),
            min_lam: cfg.min_lam,
            post_mu,
        })?;
        Ok(NumericStage {
            alu: Alu::new(Limits::bounded(cfg.result_bits, cfg.work_bits)),
            cfg,
            data,
            policy,
            session,
            cache: None,
            spelled: None,
            signed: None,
            traces: Vec::new(),
            said: None,
            reads: 0,
            zeros: vec![0.0; n_ext],
            graph,
        })
    }

    pub fn session(&self) -> &ValueReadSession {
        &self.session
    }
    /// Value reads computed so far (derivations run).
    pub fn reads(&self) -> usize {
        self.reads
    }

    /// P(said value) of the current question frame (empty without records).
    pub fn values(&mut self, words: &[String]) -> Result<Vec<(String, f64)>, String> {
        Ok(self.derive_values(words)?.0)
    }

    fn derive_values(
        &mut self,
        words: &[String],
    ) -> Result<(Vec<(String, f64)>, Option<Arc<ReadRecord>>), String> {
        let r = frame(words, &self.data.lexicon);
        let fr: Vec<&str> = words[r]
            .iter()
            .filter(|w| **w != self.cfg.end_word)
            .map(|w| w.as_str())
            .collect();
        let text = fr.join(" ");
        let toks = self.cfg.tokens.split(&text);
        let state = QuantityState::read(&toks, &self.data.lexicon, &self.alu)?;
        if state.records.is_empty() {
            return Ok((Vec::new(), None));
        }
        self.reads += 1;
        self.policy.begin(&text)?;
        // The read runs in a region of the document's working graph: the derivations run on it (operands read from
        // nodes, each result written as it is derived) and the value distribution is read back from the goal. The
        // selected result is kept; the alternatives are released when the region closes.
        let mut g = self.graph.borrow_mut();
        let region = g
            .open_region(question_budgets(&state, &self.cfg.derive))
            .map_err(|e| format!("{e:?}"))?;
        let read = read_in_region(&mut g, &state, self.policy.as_mut(), &self.cfg, &self.alu);
        let (d, dist, goal, keep) = match read {
            Ok(r) => r,
            Err(e) => {
                g.discard_region(&region).map_err(|e| format!("{e:?}"))?;
                return Err(e);
            }
        };
        let kept = match keep {
            Some(_) => match g.commit_region(&region, &[goal]) {
                Ok(m) => m,
                Err(e) => {
                    // a refused commit leaves the region open: release it, then report the refusal
                    g.discard_region(&region).map_err(|e| format!("{e:?}"))?;
                    return Err(format!("{e:?}"));
                }
            },
            None => g.discard_region(&region).map_err(|e| format!("{e:?}"))?,
        };
        let retained = (keep.iter().flat_map(|k| &k.1).enumerate())
            .filter_map(|(i, &n)| kept.get(n).map(|m| (i, m)))
            .collect();
        let rec = ReadRecord {
            frame: text,
            state,
            derivations: d,
            goal: keep.and_then(|_| kept.get(goal)),
            retained,
        };
        Ok((dist, Some(Arc::new(rec))))
    }

    /// The value read offered at the current word start (cached per word count).
    fn read(&mut self, words: &[String]) -> Result<ValueRead, String> {
        if let Some((n, r, _)) = &self.cache {
            if *n == words.len() {
                return Ok(r.clone());
            }
        }
        let key = gate_key(words, &self.cfg.question, self.cfg.value_key);
        let lam = self.data.value_gate.lam(&key)?;
        let (values, rec) = if lam >= self.cfg.min_lam {
            self.derive_values(words)?
        } else {
            (Vec::new(), None)
        };
        let r = ValueRead { lam, values };
        self.cache = Some((words.len(), r.clone(), rec));
        Ok(r)
    }

    /// Record the trace of a value emitted at word `at` (said form `said`), if the read at
    /// that word start offered it.
    ///
    /// The saying is also kept for the working graph (`tokens`: the Token nodes the value spans, ending at the
    /// token being pushed), when the read kept a Goal: [`TopStage::written`] writes it.
    fn trace(&mut self, at: usize, said: String, tokens: usize) {
        let Some((n, r, Some(rec))) = &self.cache else {
            return;
        };
        if *n != at || !r.values.iter().any(|(v, _)| *v == said) {
            return;
        }
        let support = trace::support(&rec.derivations, &said, &self.cfg.expression);
        self.said = (rec.goal.zip(support.first())).map(|(goal, &first)| Said {
            goal,
            value: rec.derivations.items[first].value.clone(),
            results: (support.iter())
                .filter_map(|i| {
                    let node = rec.retained.iter().find(|r| r.0 == *i)?.1;
                    Some((node, rec.derivations.probs[*i]))
                })
                .collect(),
            tokens,
        });
        self.traces.push(ValueTrace {
            position: at,
            value: said,
            lam: r.lam,
            posterior: r.values.clone(),
            read: rec.clone(),
            support,
        });
    }

    /// The Boolean read at the current word start, if it applies.
    fn answer(
        &self,
        words: &[String],
        mem: Option<&SlotMemory>,
    ) -> Result<Option<AnswerRead>, String> {
        let Some(b) = &self.data.boolean else {
            return Ok(None);
        };
        let lam = b
            .gate
            .lam(&gate_key(words, &self.cfg.question, self.cfg.bool_key))?;
        if lam < self.cfg.min_lam {
            return Ok(None);
        }
        let mem = mem.ok_or("the Boolean read needs a slot memory below it")?;
        let index = &self.session.config().base_words;
        let q: Vec<u32> = (self.cfg.question.words(words).iter())
            .filter_map(|w| index.get(w).copied())
            .collect();
        let dist = b
            .comparison
            .status_in(&q, mem)
            .and_then(|s| b.table.distribution(s));
        Ok(dist.map(|answers| AnswerRead { lam, answers }))
    }
}

/// The nodes one read keeps in the document graph, at most: the Goal, and the selected derivation with what it
/// was derived from. A level-L derivation combines a level-(L-1) item with one record, so it holds L Result nodes
/// and at most L + 1 records.
pub fn retained_per_read(cfg: &DeriveConfig) -> usize {
    cfg.depth.saturating_mul(2).saturating_add(2)
}

/// The budgets of one read's region: the derivation bound of `cfg` over the read's records (every item a node; the
/// goal links to every item), the records as Quantity nodes, and the Goal node.
fn question_budgets(state: &QuantityState, cfg: &DeriveConfig) -> StateBudgets {
    let n = state.records.len();
    let ops = cfg.ops.len() + cfg.capabilities.len();
    // Level 1: ordered pairs × operations; each later level: beam items × records × operations × 2 orders.
    let items = n
        .saturating_add(n.saturating_mul(n).saturating_mul(ops))
        .saturating_add(
            (cfg.depth.saturating_sub(1))
                .saturating_mul(cfg.beam)
                .saturating_mul(n)
                .saturating_mul(ops)
                .saturating_mul(2),
        );
    StateBudgets {
        max_nodes: items.saturating_add(1),
        max_edges: items.saturating_add(2),
        max_dense_values: 0,
    }
}

/// What a read found inside its region: the derivations, the said values' distribution, the Goal, and the
/// selected item with every item's node.
type RegionRead = (
    Derivations,
    Vec<(String, f64)>,
    NodeId,
    Option<(usize, Vec<NodeId>)>,
);

/// One read inside an open region: records and the Goal are written, the derivations run on the graph, the
/// distribution is read from the goal, and the goal is relinked to the selected derivation alone (the most
/// probable derivation of the most probable said value), so that committing the goal keeps exactly that result.
fn read_in_region(
    g: &mut Graph,
    state: &QuantityState,
    policy: &mut dyn ReadPolicy,
    cfg: &NumericReadConfig,
    alu: &Alu,
) -> Result<RegionRead, String> {
    let e = |e: qlm_wgraph::StateError| format!("{e:?}");
    let t = QuantityTypes::intern(g);
    let records = write_records(state, g, &t).map_err(e)?;
    let goal = g
        .add_node(
            NodeKind::Goal,
            Provenance {
                mode: Mode::Observed,
                by: None,
                op: "question".into(),
            },
        )
        .map_err(e)?;
    let (d, nodes) = derive_on_graph(
        state,
        &mut Adapter(policy),
        &cfg.derive,
        alu,
        g,
        &t,
        &records,
        goal,
    )?;
    let dist = cfg.expression.distribution(&answer_values(g, goal, &t));
    let top = dist
        .iter()
        .fold(None::<&(String, f64)>, |b, x| match b {
            Some(b) if b.1 >= x.1 => Some(b),
            _ => Some(x),
        })
        .and_then(|(said, _)| trace::support(&d, said, &cfg.expression).first().copied());
    g.remove_edges(goal, t.candidate).map_err(e)?;
    if let Some(i) = top {
        g.add_edge(goal, t.candidate, nodes[i], d.probs[i])
            .map_err(e)?;
        // the selector's choice: the Goal asked for this Result, and it (with what it consumed) is committed
        g.add_edge(goal, t.asked, nodes[i], 1.0).map_err(e)?;
        commit_results(g, nodes[i], &t).map_err(e)?;
    }
    Ok((d, dist, goal, top.map(|i| (i, nodes))))
}

impl TopStage for NumericStage {
    fn kind(&self) -> &'static str {
        "numeric_read"
    }

    /// The values emitted so far (where the distribution was computed before the push: the
    /// read's support is set there), with their accounts.
    fn traces(&self) -> &[ValueTrace] {
        &self.traces
    }

    fn apply(&mut self, lp: Vec<f64>, ctx: &TopContext<'_>) -> Result<Vec<f64>, String> {
        if self.session.spelling() {
            return self
                .session
                .next_log_probs(&lp, None, &ValueRead::default());
        }
        let answer = self.answer(ctx.words, ctx.memory)?;
        let read = if self.session.continuing() {
            ValueRead::default()
        } else {
            self.read(ctx.words)?
        };
        self.session.next_log_probs(&lp, answer.as_ref(), &read)
    }

    fn needs_below(&self, tok: u32) -> bool {
        // the distribution's value at the pushed token is read only by a spelled value's
        // posterior, at SPELL and at the sign word (see ValueReadSession::push)
        if self.session.spelling() {
            return self.session.spelled_read();
        }
        let c = self.session.config();
        tok == c.vocab.spell_id() || c.base_words.get(&self.cfg.sign) == Some(&tok)
    }

    fn push(&mut self, tok: u32, below: &[f64], ctx: &TopContext<'_>) -> Result<(), String> {
        // a saying belongs to the push that made it: one not yet written (no base token followed) is dropped
        self.said = None;
        if below.is_empty() {
            // not read for this token (needs_below): any distribution of the right length
            let z = std::mem::take(&mut self.zeros);
            let r = self.push(tok, &z, ctx);
            self.zeros = z;
            return r;
        }
        let spell_id = self.session.config().vocab.spell_id();
        let sign = self
            .session
            .config()
            .base_words
            .get(&self.cfg.sign)
            .copied();
        let at_start = !self.session.spelling() && !self.session.continuing();
        let read = if at_start && (tok == spell_id || Some(tok) == sign) {
            self.read(ctx.words)?
        } else {
            ValueRead::default()
        };
        let n = ctx.words.len();
        let spelling = self.session.spelling();
        let ch = if spelling {
            let v = &self.session.config().vocab;
            v.char_symbol(tok).map(|k| v.symbols[k])
        } else {
            None
        };
        // the sign word's start, kept through a spelled magnitude
        let signed = self.signed;
        self.session.push(tok, below, &read)?;
        // the traces: which word was emitted, and from which word start's read
        if spelling {
            if let Some(c) = ch {
                if let Some((_, w)) = self.spelled.as_mut() {
                    w.push(c);
                }
                return Ok(());
            }
            self.signed = None;
            let Some((at, w)) = self.spelled.take() else {
                return Ok(());
            };
            match signed.filter(|&s| s + 1 == at) {
                Some(s) => self.trace(s, format!("{}{w}", self.cfg.sign), 2),
                None if self.session.answered() => self.trace(at, w, 1),
                None => {}
            }
            return Ok(());
        }
        if tok == spell_id {
            self.spelled = Some((n, String::new()));
            return Ok(());
        }
        self.signed = None;
        if Some(tok) == sign && at_start {
            self.signed = Some(n);
            return Ok(());
        }
        let (at, neg) = match signed.filter(|&s| s + 1 == n) {
            Some(s) => (s, true),
            None if self.session.answered() => (n, false),
            None => return Ok(()),
        };
        // the emitted word among the values the read offered (no vocabulary scan)
        let said = match &self.cache {
            Some((c, r, _)) if *c == at => (r.values.iter())
                .map(|(v, _)| v)
                .find(|v| {
                    let m = if neg {
                        v.strip_prefix(self.cfg.sign.as_str())
                    } else {
                        Some(v.as_str())
                    };
                    m.and_then(|m| self.session.config().base_words.get(m)) == Some(&tok)
                })
                .cloned(),
            _ => None,
        };
        if let Some(v) = said {
            self.trace(at, v, if neg { 2 } else { 1 });
        }
        Ok(())
    }

    fn written(&mut self, doc: &super::Document) -> Result<(), String> {
        let Some(said) = self.said.take() else {
            return Ok(());
        };
        if !doc.tokens_on_graph() {
            // the document's tokens are not graph nodes on this path: there is no Token to say it from
            return Ok(());
        }
        let mut g = doc.graph_mut();
        let nodes = g.token_nodes();
        let Some(&first) = (nodes.len().checked_sub(said.tokens)).and_then(|i| nodes.get(i)) else {
            return Err("a said value spans more Token nodes than the document holds".into());
        };
        let t = QuantityTypes::intern(&mut g);
        // A record of the question (a Quantity read from its text, no operation) can carry the said value and be
        // retained as an operand of the chosen Result. It is not a Result: the saying does not express it.
        let results: Vec<(qlm_wgraph::basics::NodeId, f64)> = (said.results.iter().copied())
            .filter(|r| g.kind(r.0) == Some(qlm_wgraph::NodeKind::Result))
            .collect();
        write_said(
            &mut g,
            &t,
            first,
            said.tokens,
            said.value,
            said.goal,
            &results,
        )
        .map_err(|e| format!("{e:?}"))
    }
}
