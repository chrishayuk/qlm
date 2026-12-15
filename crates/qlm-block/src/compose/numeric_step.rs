//! **The computation reads as a step of the cycle** (the value read and the Boolean read above the open
//! vocabulary). The step keeps nothing of its own: what a document's reads know is on its working graph, and the
//! arithmetic is [`crate::quantity::ValueReadSession`]'s, resumed from that state at each id.
//!
//! On the graph (the word start of a read is the position after the newest Token node, here "its Token"):
//! - [`NUMERIC_READ`], a one-value row on that Token: the read of this word start was made, with its gate's λ.
//!   The read is made once: when the distribution is first asked for here, or when the next id is pushed,
//!   whichever comes first. So a document pushed without reading holds the same reads as one read at every
//!   position, and the policy's `begin` runs once per word start.
//! - [`NUMERIC_OFFER`], an edge Token → the read's Goal: **the offer is active**. The Goal's `candidate` edges
//!   reach every derivation (weight: its probability); the selector's choice is `asked` and committed, the others
//!   are candidates, neither committed nor rejected. No reader of committed state returns them.
//! - The offer lives as long as the expression it may be said as: to the next word's push; through a spelled
//!   value, to the word's end; after the read's sign word, to the end of the magnitude's word.
//!   [`NUMERIC_CONTINUES`] (a Boolean attribute of the sign word's Token; the continuation's posterior weight is
//!   the weight of that Token's `numeric.offer` edge) carries it across the sign word, and [`NUMERIC_POSTERIOR`] (a one-value row on the Goal of the word being spelled:
//!   the read's posterior weight, negative when the read has left the mixture) through a spelled value.
//! - **Expiry** ([`NumericStep::settle`]): the candidates that were not committed are marked `status/expired` (not
//!   rejected: no selector judged them), the Goal's `candidate` edges are cut back to the selected Result, and the
//!   `numeric.offer` edge is removed. An expired offer leaves no edge to an expired Result.
//! - [`NUMERIC_ANSWERED`], a Boolean attribute of a Token: that word was a read's answer (the next position mixes
//!   mass to the end token).
//! - **A settlement cannot be refused part-way.** What a pushed word makes the read write is attributes (no
//!   budget), edge removals, and edges: those on nodes that exist are checked before the push changes anything
//!   ([`NumericStep::room`]); those on the word's own Token are inside the per-node budget the composition sizes.
//!   It writes no dense value outside a region.
//! - A said value is written as before (`said_value`, `length`, `responds_to`, `expresses`).
//!
//! Selection and normalisation are unchanged (the most probable derivation of the most probable said value).

use super::numeric::{gate_key, offer_in_region, NumericData, NumericReadConfig, ReadPolicy};
use super::trace::{self, ReadRecord, ValueTrace};
use super::SpellStep;
use crate::cycle::{Operator, Output, Physical};
use crate::quantity::graph::{answer_values, expire_result, write_said, QuantityTypes};
use crate::quantity::{
    frame, AnswerRead, Derivation, Derivations, Operand, QuantityState, Transform, ValueRead,
    ValueReadConfig, ValueReadSession, ValueReadState,
};
use crate::slots::SlotView;
use qlm_alu::Value;
use qlm_alu::{Alu, Limits};
use qlm_program::capability::Id;
use qlm_program::template::ContentHasher;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Mode;
use qlm_wgraph::{Graph, NodeKind};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub const NUMERIC_STEP_SEMANTICS: &str = "qlm-block/numeric-step/1";
pub const NUMERIC_READ: &str = "numeric.read";
pub const NUMERIC_OFFER: &str = "numeric.offer";
pub const NUMERIC_CONTINUES: &str = "numeric.continues";
pub const NUMERIC_POSTERIOR: &str = "numeric.posterior";
pub const NUMERIC_ANSWERED: &str = "numeric.answered";
/// With an address table: the Boolean read's weight and the key, as rows on the Token the read was made after.
pub const NUMERIC_READ_BOOLEAN: &str = "numeric.read.boolean";
pub const NUMERIC_READ_KEY: &str = "numeric.read.key";
/// Boolean attribute of a saying Token (E7 only): the said word was stated in the input text (true) or produced by
/// the session (false); absent when its origin was not given.
pub const SAID_OBSERVED: &str = "said/observed";

/// The computation reads of a composition: configuration and tables. Its one document-dependent field is a derived
/// index of the word stream ([`WordIndex`]), rebuilt from the Token nodes whenever they disagree with it.
pub struct NumericStep {
    cfg: Arc<NumericReadConfig>,
    data: NumericData,
    alu: Alu,
    /// The arithmetic, with no state (resumed from the graph at each id).
    kernel: ValueReadSession,
    spell: Arc<SpellStep>,
    /// The base vocabulary's words, by id.
    words: Arc<Vec<String>>,
    end: u32,
    /// Whether the stack below keeps a slot memory (the Boolean read needs one).
    memory: bool,
    id: Id,
    /// The document's word stream as last read ([`NumericStep::words`]): a derived index, never authoritative.
    index: Mutex<WordIndex>,
    /// The base ids read as numbers ([`NumericStep::number_ids`]), read once.
    numbers: std::sync::OnceLock<Vec<u32>>,
}

/// A derived index of the document's word stream: the Token nodes it was read from and their words. Rebuilt
/// from the Token nodes whenever they are not its nodes; extended by the new ones. A Token's word is final once
/// the push that added it is done (its settlement writes on it during that push), so only the newest is read
/// again at every call.
#[derive(Default)]
struct WordIndex {
    nodes: Vec<NodeId>,
    words: Arc<Vec<String>>,
}

/// What a push leaves to be written once the pushed word's Token exists ([`NumericStep::settle`]).
#[derive(Debug, Default)]
pub struct Pending {
    /// The posterior weight to keep on the Goal of the word the pushed SPELL opens (negative: none).
    pub posterior: Option<f64>,
    answered: bool,
    /// The read continues after its sign word: (posterior weight, the read's Goal).
    continues: Option<(f64, NodeId)>,
    said: Option<Said>,
    /// The offer that ends with this word: (its Goal, the Token that carries its `numeric.offer` edge).
    expire: Option<(NodeId, NodeId)>,
    /// The pushed id adds a base Token.
    token: bool,
}

/// A said value awaiting its Token node: the Goal it responds to, the exact value, every Result on the graph that
/// produced that value, committed or not (with its probability in the read), and how many Token nodes the value
/// spans.
#[derive(Debug)]
struct Said {
    goal: NodeId,
    value: qlm_alu::Value,
    results: Vec<(NodeId, f64)>,
    tokens: usize,
}

/// The read in force at a word start, as the graph holds it.
struct Offer {
    /// What the arithmetic is given: the read (λ, said values), or nothing after the sign word.
    given: ValueRead,
    /// After the read's sign word: the magnitudes' read.
    cont: Option<ValueRead>,
    goal: Option<NodeId>,
}

fn flag(g: &Graph, n: NodeId, name: &str) -> bool {
    (g.types.get(name)).is_some_and(|t| g.attr(n, t) == Some(&Value::Bool(true)))
}

/// The continuation's posterior weight, if Token `n` is a read's sign word: the weight of its offer edge.
fn continues(g: &Graph, n: NodeId) -> Option<f64> {
    let offer = g.types.get(NUMERIC_OFFER)?;
    let e = g.edges(n, offer);
    (flag(g, n, NUMERIC_CONTINUES)).then(|| e.first().map(|e| e.weight))?
}

fn one(g: &Graph, n: NodeId, name: &str) -> Option<f64> {
    let t = g.types.get(name)?;
    g.dense(n, t).and_then(|r| r.first().copied())
}

mod address;
mod operands;
mod rows;
mod settle;

pub use address::{AddressTable, Features, ADDRESS_FAMILIES, KINDS};

pub use rows::{CandidateDerivation, InvokeCandidate, InvokeRead, InvokeRow};

impl NumericStep {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: Arc<NumericReadConfig>,
        data: NumericData,
        spell: Arc<SpellStep>,
        base_words: Arc<HashMap<String, u32>>,
        words: Arc<Vec<String>>,
        end: u32,
        memory: bool,
    ) -> Result<Self, String> {
        cfg.derive.check()?;
        cfg.expression.check()?;
        let g = data.value_gate.params();
        let post_mu = if cfg.post_n > 0.0 {
            crate::select::rate(cfg.post_n, cfg.post_n, g.a, g.b)
        } else {
            0.0
        };
        let kernel = ValueReadSession::new(ValueReadConfig {
            vocab: spell.vocab().clone(),
            base_words,
            end,
            sign: cfg.sign.clone(),
            min_lam: cfg.min_lam,
            post_mu,
        })?;
        // every parameter that changes behaviour: the configuration (its JSON form names them all), the gates'
        // parameters, and the open vocabulary the read is said through. The tables are the checkpoint's sections.
        let mut h = ContentHasher::new(NUMERIC_STEP_SEMANTICS);
        h.text(&cfg.to_json().to_string());
        for x in [g.a, g.b, g.s, g.min_lam, post_mu] {
            h.f64(x);
        }
        h.n(end as u64);
        h.n(u64::from(memory));
        // hashed only when present: a step without an address table keeps its id
        if let Some(a) = &data.address {
            h.text("address");
            for (f, b) in a.families.iter().zip(&a.bins) {
                h.text(f);
                b.iter().for_each(|&e| h.n(e));
            }
            for t in std::iter::once(&a.value).chain(a.boolean.as_ref()) {
                let p = t.params();
                for x in [p.a, p.b, p.s, p.min_lam] {
                    h.f64(x);
                }
                h.n(p.coarse_len as u64);
            }
        }
        h.id(spell.content());
        Ok(NumericStep {
            alu: Alu::new(Limits::bounded(cfg.result_bits, cfg.work_bits)),
            cfg,
            data,
            kernel,
            spell,
            words,
            end,
            memory,
            id: h.finish(),
            index: Mutex::default(),
            numbers: std::sync::OnceLock::new(),
        })
    }

    pub fn config(&self) -> &NumericReadConfig {
        &self.cfg
    }

    /// Dense values and edges one Token may carry for the step besides a saying's `expresses` edges: the read's
    /// mark, the offer edge, and `responds_to`. A saying's `expresses` edges are at most the Results one read
    /// keeps, inside the per-node edge budget the composition sizes from the read's node budget; the settlement
    /// checks their room before it writes anything.
    pub fn token_room(&self) -> (usize, usize) {
        (1, 2 + self.cfg.derive.depth)
    }

    /// The base vocabulary's words it reads tokens as (the end token included).
    pub fn base_words(&self) -> usize {
        self.words.len()
    }

    /// The word stream of the document's Token nodes: a base word by its text, a spelled word assembled, the end
    /// token as its configured word. Read through the step's derived index ([`WordIndex`]): the words of the
    /// Tokens before the newest are kept from the last call when the Token nodes up to them are the same; the
    /// newest is read again. Equal to [`NumericStep::words_rebuilt`] at every call (asserted in debug builds).
    pub fn words(&self, g: &Graph) -> Arc<Vec<String>> {
        let nodes = g.token_nodes();
        let mut ix = self.index.lock().unwrap_or_else(|e| e.into_inner());
        // the cached words to keep: those of nodes before the newest, where the node list still agrees
        let keep = ix.nodes.len().min(nodes.len().saturating_sub(1));
        let keep = if ix.nodes[..keep] == nodes[..keep] {
            keep
        } else {
            0
        };
        ix.nodes.truncate(keep);
        ix.nodes.extend_from_slice(&nodes[keep..]);
        let words = Arc::make_mut(&mut ix.words);
        words.truncate(keep);
        words.extend(nodes[keep..].iter().map(|&n| self.word_of(g, n)));
        debug_assert_eq!(
            *ix.words,
            self.words_rebuilt(g),
            "the word index is the Token nodes' words"
        );
        ix.words.clone()
    }

    /// The word stream read from every Token node afresh: what [`NumericStep::words`] equals.
    pub fn words_rebuilt(&self, g: &Graph) -> Vec<String> {
        (g.token_nodes().iter())
            .map(|&n| self.word_of(g, n))
            .collect()
    }

    fn word_of(&self, g: &Graph, n: NodeId) -> String {
        match self.spell.token_word(g, n) {
            Some(w) => w,
            None => match g.token(n) {
                Some(t) if t as u32 == self.end => self.cfg.end_word.clone(),
                Some(t) => self.words[t as usize].clone(),
                None => String::new(),
            },
        }
    }

    /// The said values a Goal offers, read from its `candidate` edges.
    fn values(&self, g: &Graph, goal: NodeId) -> Vec<(String, f64)> {
        match QuantityTypes::lookup(g) {
            Some(t) => self
                .cfg
                .expression
                .distribution(&answer_values(g, goal, &t)),
            None => Vec::new(),
        }
    }

    fn offer_goal(&self, g: &Graph, token: NodeId) -> Option<NodeId> {
        let t = g.types.get(NUMERIC_OFFER)?;
        g.edges(token, t).first().map(|e| e.dst)
    }

    fn gate(&self, words: &[String]) -> Result<f64, String> {
        let key = gate_key(words, &self.cfg.question, self.cfg.value_key);
        self.data.value_gate.lam(&key)
    }

    /// The value read's frame at the word start after the newest word: its range in the word stream, the quantity
    /// state read from it and each record's word (None: a record not placed in the word stream).
    pub(crate) fn frame_state(
        &self,
        words: &[String],
    ) -> Result<(std::ops::Range<usize>, QuantityState, Option<Vec<usize>>), String> {
        let lex = &self.data.lexicon;
        let r = frame(words, lex);
        let text = frame_text(&words[r.clone()], &self.cfg.end_word);
        let toks = self.cfg.tokens.split(&text);
        let state = QuantityState::read(&toks, lex, &self.alu)?;
        let placed = self.record_words(words, r.clone(), toks.len(), &state);
        Ok((r, state, placed))
    }

    /// The features of the word start after the newest Token (one implementation: the rows report them, and an
    /// address table keys the reads' weights by them). Known before the read derives.
    pub(crate) fn features(&self, g: &Graph, words: &[String]) -> Result<Features, String> {
        let (r, state, placed) = self.frame_state(words)?;
        let question = match self.cfg.question.find(words) {
            None => Some(0),
            Some((s, m)) => {
                (placed.as_ref()).map(|w| w.iter().filter(|&&w| s <= w && w < m).count())
            }
        };
        let newest = g.token_nodes().last().copied();
        let kind = match newest {
            None => "start",
            Some(n) if g.token(n).is_some_and(|t| t as u32 == self.end) => "end",
            Some(n) if self.spell.token_word(g, n).is_some() => "spelled",
            Some(_) if self.is_number(&words[words.len() - 1])? => "number",
            Some(_) => "word",
        };
        let said = (QuantityTypes::lookup(g)).map_or(0, |t| {
            let nodes = g.token_nodes();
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
    fn address_lams(
        &self,
        a: &AddressTable,
        g: &Graph,
        words: &[String],
    ) -> Result<(f64, Option<f64>, Vec<f64>), String> {
        let row = a.row(&self.features(g, words)?);
        let key = a.key_of_row(&row);
        let v = a.lam(&key, false)?.unwrap_or(0.0);
        Ok((v, a.lam(&key, true)?, row))
    }

    /// The value read's weight at the word start after the newest Token: the word-keyed gate, or with an address
    /// table the weight the read wrote (computed before the first word).
    fn value_lam(&self, g: &Graph, words: &[String]) -> Result<f64, String> {
        match &self.data.address {
            None => self.gate(words),
            Some(a) => match g.token_nodes().last() {
                Some(&n) => one(g, n, NUMERIC_READ)
                    .ok_or_else(|| "the numeric read of this word start has not been made".into()),
                None => Ok(self.address_lams(a, g, words)?.0),
            },
        }
    }

    /// The read in force at the word start after the newest Token, if it was made.
    fn offer(&self, g: &Graph, words: &[String]) -> Result<Option<Offer>, String> {
        let Some(&newest) = g.token_nodes().last() else {
            // before the first word: no frame, so no value; nothing to keep
            let lam = self.value_lam(g, words)?;
            return Ok(Some(Offer {
                given: ValueRead {
                    lam,
                    values: Vec::new(),
                },
                cont: None,
                goal: None,
            }));
        };
        let goal = self.offer_goal(g, newest);
        if let Some(w) = continues(g, newest) {
            let all = ValueRead {
                lam: 1.0,
                values: goal.map_or(Vec::new(), |n| self.values(g, n)),
            };
            let (_, values, _) = self.kernel.magnitudes(&all);
            return Ok(Some(Offer {
                given: ValueRead::default(),
                cont: Some(ValueRead { lam: w, values }),
                goal,
            }));
        }
        Ok(one(g, newest, NUMERIC_READ).map(|lam| Offer {
            given: ValueRead {
                lam,
                values: goal.map_or(Vec::new(), |n| self.values(g, n)),
            },
            cont: None,
            goal,
        }))
    }

    /// Room for what one pushed id can make the read write on a node that exists: a saying's edges on the newest
    /// Token (when the value follows its sign word). Checked before the push changes anything, so a refusal
    /// leaves the graph and the session as they were. The rest of a settlement cannot be refused: attributes
    /// and removals take no budget, it writes no dense value, and the pushed word's own Token takes at most
    /// [`NumericStep::token_room`] edges, inside the per-node budget the composition sizes.
    pub fn room(&self, g: &Graph) -> Result<(), String> {
        let b = g.state_budgets().ok_or(NO_ROOM)?;
        match g.token_nodes().last() {
            Some(&n) if g.out_edges(n).len() + self.token_room().1 > b.max_edges => {
                Err(format!("{NO_ROOM} (edges on the newest Token)"))
            }
            _ => Ok(()),
        }
    }

    /// Makes the read of the current word start, if it has not been made: the gate, and where it opens, the
    /// frame's derivations on the graph ([`offer_in_region`]). Writes [`NUMERIC_READ`] and, with an offer,
    /// [`NUMERIC_OFFER`] on the newest Token. Nothing inside a spelled word, after the read's sign word, or
    /// before the first word. Returns whether derivations were run. A refusal writes nothing.
    pub fn read(&self, g: &mut Graph, policy: &mut dyn ReadPolicy) -> Result<bool, String> {
        self.read_with(g, policy, false)
    }

    /// [`NumericStep::read`]; with `every`, the frame's derivations run whatever the gate's weight (for rows: a
    /// read below `min_lam` still enters no mixture, so the distribution is unchanged).
    pub(crate) fn read_with(
        &self,
        g: &mut Graph,
        policy: &mut dyn ReadPolicy,
        every: bool,
    ) -> Result<bool, String> {
        let e = |e: qlm_wgraph::StateError| format!("the numeric read's state: {e:?}");
        if self.spell.open(g).is_some() {
            return Ok(false);
        }
        let Some(&newest) = g.token_nodes().last() else {
            return Ok(false);
        };
        if one(g, newest, NUMERIC_READ).is_some() || flag(g, newest, NUMERIC_CONTINUES) {
            return Ok(false);
        }
        // the read is written on the document's Token nodes: not while the caller holds a region open
        if g.open_regions() > 0 {
            return Err("the numeric read while a region is open on the document graph".into());
        }
        // room for the read's mark and its offer edge, before anything is derived or written
        dense_room(g, 1)?;
        g.room_for(0, &[(newest, 1)]).map_err(e)?;
        let read = g.declare_dense(NUMERIC_READ, 1).map_err(e)?;
        let offer = g.types.id(NUMERIC_OFFER);
        let words = self.words(g);
        // with an address table: both reads' weights and the key, from the graph's features, written beside the read
        let (lam, address) = match &self.data.address {
            None => (self.gate(&words)?, None),
            Some(a) => {
                let (v, b, row) = self.address_lams(a, g, &words)?;
                dense_room(g, 1 + row.len() + usize::from(b.is_some()))?;
                (v, Some((b, row)))
            }
        };
        let mut ran = false;
        let mut goal = None;
        if every || lam >= self.cfg.min_lam {
            let r = frame(&words, &self.data.lexicon);
            let text = frame_text(&words[r.clone()], &self.cfg.end_word);
            let toks = self.cfg.tokens.split(&text);
            let state = QuantityState::read(&toks, &self.data.lexicon, &self.alu)?;
            if !state.records.is_empty() {
                // E7 (opt-in): records that say a committed Result are that Result
                let bound = match self.cfg.bind_said_results {
                    false => Vec::new(),
                    true => (self.record_words(&words, r, toks.len(), &state))
                        .map(|w| self.said_operands(g, &w, &state))
                        .unwrap_or_default(),
                };
                policy.begin(&text)?;
                ran = true;
                goal = offer_in_region(g, &state, policy, &self.cfg, &self.alu, &bound)?;
            }
        }
        g.set_dense(newest, read, &[lam]).map_err(e)?;
        if let Some((b, row)) = address {
            let k = g.declare_dense(NUMERIC_READ_KEY, row.len()).map_err(e)?;
            g.set_dense(newest, k, &row).map_err(e)?;
            if let Some(b) = b {
                let t = g.declare_dense(NUMERIC_READ_BOOLEAN, 1).map_err(e)?;
                g.set_dense(newest, t, &[b]).map_err(e)?;
            }
        }
        if let Some(goal) = goal {
            g.add_edge(newest, offer, goal, 1.0).map_err(e)?;
        }
        Ok(ran)
    }

    /// The Boolean read at the current word start, if it applies.
    fn answer(&self, g: &Graph, words: &[String]) -> Result<Option<AnswerRead>, String> {
        let Some(lam) = self.answer_lam(g, words)? else {
            return Ok(None);
        };
        if lam < self.cfg.min_lam {
            return Ok(None);
        }
        Ok(self
            .answer_dist(g, words)?
            .map(|answers| AnswerRead { lam, answers }))
    }

    /// The Boolean read's gate weight at this word start (None: the composition has no Boolean read).
    fn answer_lam(&self, g: &Graph, words: &[String]) -> Result<Option<f64>, String> {
        let Some(b) = &self.data.boolean else {
            return Ok(None);
        };
        // an address table with a Boolean read: the weight the read wrote (computed before the first word)
        if let Some(a) = self.data.address.as_ref().filter(|a| a.boolean.is_some()) {
            return match g.token_nodes().last() {
                Some(&n) => Ok(one(g, n, NUMERIC_READ_BOOLEAN)),
                None => Ok(self.address_lams(a, g, words)?.1),
            };
        }
        let key = gate_key(words, &self.cfg.question, self.cfg.bool_key);
        Ok(Some(b.gate.lam(&key)?))
    }

    /// The Boolean read's answer distribution at this word start, whatever its gate weight (None: no Boolean
    /// read, or no status to answer).
    fn answer_dist(
        &self,
        g: &Graph,
        words: &[String],
    ) -> Result<Option<Vec<(String, f64)>>, String> {
        let Some(b) = &self.data.boolean else {
            return Ok(None);
        };
        if !self.memory {
            return Err("the Boolean read needs a slot memory below it".into());
        }
        let mem = SlotView::of(g);
        let index = &self.kernel.config().base_words;
        let q: Vec<u32> = (self.cfg.question.words(words).iter())
            .filter_map(|w| index.get(w).copied())
            .collect();
        Ok(b.comparison
            .status_in(&q, &mem)
            .and_then(|s| b.table.distribution(s)))
    }

    /// The arithmetic resumed inside the spelled word at `goal`, with the read in force at its start.
    fn in_word(&self, g: &Graph, goal: NodeId, o: &Offer) -> ValueReadSession {
        let mut at_start = self.kernel.clone();
        at_start.set_state(ValueReadState {
            cont: o.cont.clone(),
            ..Default::default()
        });
        let (_, vals, _) = at_start.spelled_values(&o.given);
        let mut s = self.kernel.clone();
        s.set_state(ValueReadState {
            spell: Some(self.spell.text(g, goal)),
            num: one(g, goal, NUMERIC_POSTERIOR)
                .filter(|w| *w >= 0.0)
                .map(|w| (w, vals)),
            ..Default::default()
        });
        // what the read offered at the word's start (a spelled value is compared with it at the word's end)
        let mut support = at_start;
        support.set_support(None, &o.given);
        s.take_support(&support);
        s
    }

    /// Whether the push of `tok` reads the distribution below the step at this position: a spelled value's
    /// posterior does, at SPELL, at each of its ids while the read is in the mixture, and at the sign word.
    pub fn needs_below(&self, g: &Graph, tok: u32) -> bool {
        let c = self.kernel.config();
        match self.spell.open(g) {
            Some(goal) => one(g, goal, NUMERIC_POSTERIOR).is_some_and(|w| w >= 0.0),
            None => tok == c.vocab.spell_id() || c.base_words.get(&self.cfg.sign) == Some(&tok),
        }
    }

    /// Advances by `tok` (before it is on the graph): `below` is the distribution below the step here (any row
    /// of the right width when [`NumericStep::needs_below`] says it is not read). The read of this word start
    /// must have been made ([`NumericStep::read`]). Inside a spelled word the posterior on the word's Goal is
    /// updated; everything else is returned for [`NumericStep::settle`]. A value said by this id is added to
    /// `traces`.
    pub fn advance(
        &self,
        g: &mut Graph,
        tok: u32,
        below: &[f64],
        traces: &mut Vec<ValueTrace>,
    ) -> Result<Pending, String> {
        let e = |e: qlm_wgraph::StateError| format!("the numeric read's state: {e:?}");
        let words = self.words(g);
        let n = words.len();
        let v = &self.kernel.config().vocab;
        let sign = self.kernel.config().base_words.get(&self.cfg.sign).copied();
        let o = (self.offer(g, &words)?)
            .ok_or("the numeric read of this word start has not been made")?;
        let newest = g.token_nodes().last().copied();
        // the newest word is the sign word, said where a read (not a continuation) stood
        let after_sign = newest.is_some_and(|t| {
            let nodes = g.token_nodes();
            let before = nodes.len().checked_sub(2).map(|i| nodes[i]);
            g.token(t).map(|x| x as u32) == sign
                && sign.is_some()
                && self.spell.token_word(g, t).is_none()
                && !before.is_some_and(|b| flag(g, b, NUMERIC_CONTINUES))
        });
        let offer_at = |goal: NodeId| newest.map(|t| (goal, t));
        let mut p = Pending::default();
        if let Some(word) = self.spell.open(g) {
            let mut s = self.in_word(g, word, &o);
            let pre = self.spell.text(g, word);
            s.push(tok, below, &ValueRead::default())?;
            if tok != v.eow_id() {
                if let Some(t) = g.types.get(NUMERIC_POSTERIOR) {
                    if g.dense(word, t).is_some() {
                        let w = s.state().num.map_or(-1.0, |x| x.0);
                        g.set_dense(word, t, &[w]).map_err(e)?;
                    }
                }
                return Ok(p);
            }
            p.token = true;
            p.answered = s.answered();
            p.expire = o.goal.and_then(offer_at);
            let said = match after_sign {
                // after a sign word the read did not offer, nothing is said (the word is not the read's)
                true => (o.cont.is_some()).then(|| (n - 1, format!("{}{pre}", self.cfg.sign), 2)),
                false if p.answered => Some((n, pre, 1)),
                false => None,
            };
            if let Some((at, said, tokens)) = said {
                p.said = self.trace(g, &words, at, said, tokens, o.goal, traces)?;
            }
            return Ok(p);
        }
        let answer = self.answer(g, &words)?;
        let mut s = self.kernel.clone();
        s.set_state(ValueReadState {
            cont: o.cont.clone(),
            ..Default::default()
        });
        s.set_support(answer.as_ref(), &o.given);
        s.push(tok, below, &o.given)?;
        if tok == v.spell_id() {
            // declared here, before the word's region opens: the row is written on the word's Goal
            g.declare_dense(NUMERIC_POSTERIOR, 1).map_err(e)?;
            p.posterior = Some(s.state().num.map_or(-1.0, |x| x.0));
            return Ok(p);
        }
        p.token = true;
        p.answered = s.answered();
        match (s.state().cont, o.goal) {
            (Some(c), Some(goal)) => p.continues = Some((c.lam, goal)),
            _ => p.expire = o.goal.and_then(offer_at),
        }
        if Some(tok) == sign && o.cont.is_none() {
            return Ok(p);
        }
        let base = &self.kernel.config().base_words;
        let said = match after_sign {
            // the magnitude of a signed value: among the negative values the read offered
            true => (o.goal.filter(|_| o.cont.is_some()))
                .map(|goal| self.values(g, goal))
                .and_then(|vals| {
                    (vals.into_iter().map(|x| x.0)).find(|v| {
                        (v.strip_prefix(self.cfg.sign.as_str())).and_then(|m| base.get(m))
                            == Some(&tok)
                    })
                })
                .map(|v| (n - 1, v, 2)),
            false if p.answered => (o.given.values.iter().map(|x| &x.0))
                .find(|v| base.get(v.as_str()) == Some(&tok))
                .cloned()
                .map(|v| (n, v, 1)),
            false => None,
        };
        if let Some((at, said, tokens)) = said {
            p.said = self.trace(g, &words, at, said, tokens, o.goal, traces)?;
        }
        Ok(p)
    }
}

const NO_ROOM: &str = "numeric read refused: the document graph has no room for the read's state";

/// Refuses, by name, unless the document graph can take `values` more dense values outside any region (the
/// values of an open region count too: the check is conservative).
fn dense_room(g: &Graph, values: usize) -> Result<(), String> {
    let b = g.state_budgets().ok_or(NO_ROOM)?;
    match g.dense_values().saturating_add(values) > b.max_dense_values {
        true => Err(format!("{NO_ROOM} ({values} dense values)")),
        false => Ok(()),
    }
}

fn nodes_before(g: &Graph, token: NodeId) -> Option<NodeId> {
    let nodes = g.token_nodes();
    let i = nodes.iter().rposition(|&n| n == token)?;
    i.checked_sub(1).map(|j| nodes[j])
}

/// A frame's text: its words but the end word, joined by single spaces.
fn frame_text(words: &[String], end_word: &str) -> String {
    let fr: Vec<&str> = (words.iter())
        .filter(|w| *w != end_word)
        .map(|w| w.as_str())
        .collect();
    fr.join(" ")
}

impl Operator for NumericStep {
    fn content(&self) -> Id {
        self.id
    }
    /// The distribution at the graph's position: the row below mixed with the reads in force there. Reads the
    /// graph alone; the read of the word start must have been made ([`NumericStep::read`]).
    fn apply(&self, g: &Graph, _: NodeId, _: NodeId, row: &[f64]) -> Result<Output, String> {
        let words = self.words(g);
        let o = (self.offer(g, &words)?)
            .ok_or("the numeric read of this word start has not been made")?;
        let out = match self.spell.open(g) {
            Some(word) => {
                let mut s = self.in_word(g, word, &o);
                s.next_log_probs(row, None, &ValueRead::default())?
            }
            None => {
                let answer = self.answer(g, &words)?;
                let mut s = self.kernel.clone();
                let answered =
                    (g.token_nodes().last()).is_some_and(|&t| flag(g, t, NUMERIC_ANSWERED));
                s.set_state(ValueReadState {
                    answered,
                    cont: o.cont.clone(),
                    ..Default::default()
                });
                s.next_log_probs(row, answer.as_ref(), &o.given)?
            }
        };
        Ok(Output {
            row: out,
            work: self.work(),
            counted: self.physical(g),
        })
    }
    /// Up to three mixtures over the extended vocabulary.
    fn work(&self) -> u64 {
        4 * self.kernel.config().vocab.len() as u64
    }
    fn physical(&self, g: &Graph) -> Physical {
        Physical {
            nodes_read: g.token_nodes().len() as u64 + 2,
            held: 4 * self.kernel.config().vocab.len() as u64,
        }
    }
}
