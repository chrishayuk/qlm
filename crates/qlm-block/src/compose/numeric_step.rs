//! **The computation reads as a step of the cycle** (the value read and the Boolean read above the open
//! vocabulary). The step keeps nothing of its own: what a document's reads know is on its working graph, and the
//! arithmetic is [`crate::quantity::ValueKernel`]'s, resumed from that state at each id.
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
//! - **Expiry** ([`crate::cycle::selection::expire`], from the read's settlement): the candidates that were not committed are marked `status/expired` (not
//!   rejected: no selector judged them), the Goal's `candidate` edges are cut back to the selected Result, and the
//!   `numeric.offer` edge is removed. An expired offer leaves no edge to an expired Result.
//! - [`NUMERIC_ANSWERED`], a Boolean attribute of a Token: that word was a read's answer (the next position mixes
//!   mass to the end token).
//! - **A settlement cannot be refused part-way.** What a pushed word makes the read write is attributes (no
//!   budget), edge removals, and edges: those on nodes that exist are checked before the push changes anything
//!   ([`NumericStep::room`]); those on the word's own Token are inside the per-node budget the composition sizes.
//!   A settlement writes no dense value outside a region. The read phase does: the read's weight, address key and
//!   Boolean rows on the newest Token (`NUMERIC_READ`, `NUMERIC_READ_KEY`, `NUMERIC_READ_BOOLEAN`), written directly,
//!   not through the write list (see [`crate::compose::ComposedSession::last_writes`]).
//! - A said value is written as before (`said_value`, `length`, `responds_to`, `expresses`).
//!
//! Selection and normalisation are unchanged (the most probable derivation of the most probable said value).

use super::numeric::{offer_in_region, NumericData, NumericReadConfig, ReadPolicy};
use super::trace::{self, ReadRecord, ValueTrace};
use super::SpellStep;
use crate::counted_gate::CountedGate;
use crate::cycle::{Advance, AdvanceAt, GraphWrite, Operator, Output, Physical, Place, Settlement};
use crate::quantity::graph::{answer_values, QuantityTypes};
use crate::quantity::{
    frame, AnswerRead, Derivation, Derivations, Operand, QuantityState, Transform, ValueKernel,
    ValueRead, ValueReadConfig, ValueReadState,
};
use crate::slots::SlotView;
use qlm_alu::Value;
use qlm_alu::{Alu, Limits};
use qlm_program::capability::Id;
use qlm_program::template::ContentHasher;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind};
use std::collections::HashMap;
use std::sync::Arc;

pub const NUMERIC_STEP_SEMANTICS: &str = "qlm-block/numeric-step/1";
/// The family of the numeric read's state: every name of it starts with this.
pub const NUMERIC_PREFIX: &str = "numeric.";
pub const NUMERIC_READ: &str = "numeric.read";
pub const NUMERIC_OFFER: &str = "numeric.offer";
pub const NUMERIC_CONTINUES: &str = "numeric.continues";
pub const NUMERIC_POSTERIOR: &str = "numeric.posterior";
pub const NUMERIC_ANSWERED: &str = "numeric.answered";
/// With an address table: the Boolean read's weight and the key, as rows on the Token the read was made after.
pub const NUMERIC_READ_BOOLEAN: &str = "numeric.read.boolean";
pub const NUMERIC_READ_KEY: &str = "numeric.read.key";

mod bind;
pub(super) use bind::BoundRead;
mod key;

/// Immutable computation reads. Each operation borrows its input from one graph.
pub struct NumericStep {
    cfg: Arc<NumericReadConfig>,
    bound: Arc<BoundRead>,
    alu: Alu,
    /// The arithmetic, with no state (resumed from the graph at each id).
    kernel: ValueKernel,
    spell: Arc<SpellStep>,
    end: u32,
    /// Whether the stack below keeps a slot memory (the Boolean read needs one).
    memory: bool,
    id: Id,
}

/// Immutable model vocabulary, shared by all sessions including replay.
/// K is a lexical class of an observed Token, independent of its role
/// in a particular frame. The spelling stage supplies non-base words.
#[derive(Debug)]
pub(super) struct Vocabulary {
    words: Arc<Vec<String>>,
    ids: Arc<HashMap<String, u32>>,
    numbers: Vec<bool>,
    errors: std::collections::BTreeMap<usize, String>,
}

impl Vocabulary {
    pub(super) fn new(
        words: Arc<Vec<String>>,
        ids: Arc<HashMap<String, u32>>,
        cfg: &NumericReadConfig,
        lex: &crate::quantity::QuantityLexicon,
    ) -> Self {
        let alu = Alu::new(Limits::bounded(cfg.result_bits, cfg.work_bits));
        let names = qlm_alu::number::NumberWords::new(lex.number_words.clone());
        let mut errors = std::collections::BTreeMap::new();
        let numbers = words
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let tokens = cfg.tokens.split(w);
                // One lexical item is a single question segment, even if it
                // splits into several pieces. Retain failures until that id is read.
                match crate::quantity::mention::parse_with(&tokens, lex, &alu, &names) {
                    Ok(ms) => ms.iter().any(|m| m.in_frame(true)),
                    Err(e) => {
                        errors.insert(i, e);
                        false
                    }
                }
            })
            .collect();
        Self {
            words,
            ids,
            numbers,
            errors,
        }
    }
    fn number(&self, id: usize) -> Result<bool, String> {
        if let Some(error) = self.errors.get(&id) {
            return Err(error.clone());
        }
        self.numbers
            .get(id)
            .copied()
            .ok_or_else(|| "no lexical class for Token".into())
    }
}

/// A single read's surface forms and their exact Token occurrences.
/// This projection is never retained by an operator or a session.
#[derive(Default)]
struct Stream {
    nodes: Vec<NodeId>,
    words: Vec<String>,
}
impl std::ops::Deref for Stream {
    type Target = [String];
    fn deref(&self) -> &Self::Target {
        &self.words
    }
}
fn sequence(g: &Graph) -> Result<Vec<NodeId>, String> {
    g.token_sequence()
        .map_err(|e| format!("numeric Token order: {e:?}"))
}

/// What the word a push ends leaves the read to write on its Token ([`NumericStep::settlement`]).
#[derive(Debug, Default)]
struct Ends {
    answered: bool,
    /// The read continues after its sign word: (posterior weight, the read's Goal).
    continues: Option<(f64, NodeId)>,
    said: Option<Said>,
    /// The offer that ends with this word: (its Goal, the Token that carries its `numeric.offer` edge).
    expire: Option<(NodeId, NodeId)>,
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
    /// Second weight from the same address as the value. A sign transfer
    /// carries the magnitude only. Independent lexical queries have no column.
    boolean: Option<f64>,
    /// After the read's sign word: the magnitudes' read.
    cont: Option<ValueRead>,
    goal: Option<NodeId>,
}

fn flag(g: &Graph, n: NodeId, name: &str) -> bool {
    (g.types.get(name)).is_some_and(|t| g.attr(n, t) == Some(&Value::Bool(true)))
}

/// First component, also used to detect presence before validating a recorded row.
fn one(g: &Graph, n: NodeId, name: &str) -> Option<f64> {
    let t = g.types.get(name)?;
    g.dense(n, t).and_then(|r| r.first().copied())
}

/// An observation can have zero mass. Missing or invalid mass is never an abstention.
fn recorded_weight(g: &Graph, n: NodeId, name: &str) -> Result<f64, String> {
    g.types
        .get(name)
        .and_then(|t| g.dense(n, t))
        .and_then(|row| match row {
            [x] if (0.0..=1.0).contains(x) => Some(*x),
            _ => None,
        })
        .ok_or_else(|| format!("numeric offer has no valid recorded weight for {name}"))
}

mod address;
pub mod author;
mod boolean;
mod features;
mod frame_state;
mod offer;
pub use author::{SAID_AUTHOR, WORD_AUTHOR};
pub(super) use frame_state::FrameState;
pub use frame_state::{
    MentionTypes, HISTORY_REFUSED, MENTIONS, MENTION_OFFSET, MENTION_PREFIX, ROOM_REFUSED, SEGMENT,
    UNSUPPORTED_REFUSED,
};
#[cfg(test)]
mod frame_split_tests;
mod rows;
mod settle;
#[cfg(test)]
mod settle_tests;

pub use address::{AddressEstimator, AddressTable, Features, ADDRESS_FAMILIES, KINDS};

pub use rows::{
    CandidateEvidence, CandidateTerms, EvidenceCaps, InvokeCandidate, InvokeRead, InvokeRow,
    NoTerms, ReadBack, RowCap, RowsRefusal,
};

/// Why a composition with a Boolean read and no slot memory is refused.
pub(crate) const BOOLEAN_NEEDS_MEMORY: &str = "the Boolean read needs a slots stage below it";

/// The Boolean read answers from the slot memory below it, so a Boolean read without one is refused when it is built
/// or validated, never when its gate first opens. The one statement of this precondition: the composition's validation
/// (a checkpoint is refused when written or loaded) and [`NumericStep::new`] (a step built directly) both call it.
pub(crate) fn boolean_needs_memory(boolean: bool, memory: bool) -> Result<(), String> {
    match boolean && !memory {
        true => Err(BOOLEAN_NEEDS_MEMORY.into()),
        false => Ok(()),
    }
}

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
        boolean_needs_memory(data.boolean.is_some(), memory)?;
        if let Some(a) = &data.address {
            a.check(words.len())?;
        }
        let bound = Arc::new(BoundRead::new(words, base_words, &cfg, data)?);
        Self::from_bound(cfg, bound, spell, end, memory)
    }

    pub(super) fn from_bound(
        cfg: Arc<NumericReadConfig>,
        bound: Arc<BoundRead>,
        spell: Arc<SpellStep>,
        end: u32,
        memory: bool,
    ) -> Result<Self, String> {
        let kernel = ValueKernel::new(ValueReadConfig {
            vocab: spell.vocab().clone(),
            base_words: bound.vocabulary.ids.clone(),
            end,
            sign: cfg.sign.clone(),
            min_lam: cfg.min_lam,
            post_mu: bound.post_mu,
        })?;
        // every parameter that changes behaviour: the configuration (its JSON form names them all), the gates'
        // parameters, and the open vocabulary the read is said through. The tables are the checkpoint's sections.
        let mut h = ContentHasher::new(NUMERIC_STEP_SEMANTICS);
        h.text(&cfg.to_json().to_string());
        for x in bound.identity {
            h.f64(x);
        }
        // Preserve old identities exactly when the two priors coincide.
        let (a, b) = bound.end.counts();
        if a.to_bits() != bound.identity[0].to_bits() || b.to_bits() != bound.identity[1].to_bits()
        {
            h.text("end_prior");
            h.f64(a);
            h.f64(b);
        }
        h.n(end as u64);
        h.n(u64::from(memory));
        // hashed only when present: a step without an address table keeps its id
        if let Some(a) = bound.value.columns.as_ref() {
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
            bound,
            kernel,
            spell,
            end,
            memory,
            id: h.finish(),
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
        self.bound.vocabulary.words.len()
    }

    /// Read the ordered word stream, refusing malformed Tokens or spellings.
    pub fn words(&self, g: &Graph) -> Result<Vec<String>, String> {
        Ok(self.stream(g)?.words)
    }

    fn stream(&self, g: &Graph) -> Result<Stream, String> {
        let nodes = sequence(g)?;
        self.read_nodes(g, nodes)
    }
    fn read_nodes(&self, g: &Graph, nodes: Vec<NodeId>) -> Result<Stream, String> {
        let mut words = Vec::with_capacity(nodes.len());
        for &n in &nodes {
            words.push(match self.spell.token_word(g, n)? {
                Some(word) => word,
                None => self.base_word(g, n)?.to_owned(),
            });
        }
        Ok(Stream { nodes, words })
    }

    fn base_word(&self, g: &Graph, n: NodeId) -> Result<&str, String> {
        let t = g
            .token(n)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or("missing numeric Token word")?;
        if t == self.end as usize {
            return Ok(&self.cfg.end_word);
        }
        self.bound
            .vocabulary
            .words
            .get(t)
            .map(String::as_str)
            .ok_or_else(|| format!("numeric Token word {t} outside vocabulary"))
    }

    fn surface_bytes(&self, g: &Graph, n: NodeId) -> Result<usize, String> {
        match self.spell.written_bytes(g, n)? {
            Some(bytes) => Ok(bytes),
            None => Ok(self.base_word(g, n)?.len()),
        }
    }

    /// The Boolean status consumer needs question text. Other applications
    /// only read the offer at the tail, but must still reject malformed words.
    fn needs_text(&self, g: &Graph) -> bool {
        self.bound.boolean.is_some() && self.spell.open(g).is_none()
    }

    fn projection_cost(&self, visited: u64, nodes: usize, text: usize, payload: usize) -> Physical {
        let bytes = nodes
            .saturating_mul(size_of::<NodeId>())
            .saturating_add(text.saturating_mul(size_of::<String>()))
            .saturating_add(payload);
        Physical {
            // Token membership and directed order, plus the offer and open Goal.
            nodes_read: 2 * visited + 2,
            // The kernel's four rows live alongside any retained question text.
            held: (4 * self.kernel.config().vocab.len() as u64)
                .saturating_add(bytes.div_ceil(size_of::<f64>()) as u64),
        }
    }

    /// The arithmetic resumed inside the spelled word at `goal`, with the read in force at its start.
    fn in_word(&self, g: &Graph, goal: NodeId, o: &Offer) -> Result<ValueReadState, String> {
        let (_, vals, _) = self
            .kernel
            .spelled_values(o.cont.as_ref().unwrap_or(&o.given))?;
        Ok(ValueReadState {
            cont: o.cont.clone(),
            spell: Some(self.spell.text(g, goal)?),
            num: one(g, goal, NUMERIC_POSTERIOR)
                .filter(|w| *w >= 0.0)
                .map(|w| (w, vals)),
            ..Default::default()
        })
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

    /// Advances by `tok` (before it is on the graph) ([`Operator::advance`]): `below` is the distribution below the
    /// step here (any row of the right width when [`NumericStep::needs_below`] says it is not read). The read of this
    /// word start must have been made (the step chain's read phase, [`Operator::read`]). Inside a spelled word the
    /// posterior on the word's Goal is the advance's word row; the rest is the settlement written on the word's Token
    /// ([`NumericStep::settlement`]). A value said by this id is added to `at.said`.
    pub fn advance(
        &self,
        g: &Graph,
        tok: u32,
        below: &[f64],
        at: &mut AdvanceAt<'_>,
    ) -> Result<Advance, String> {
        let words = self.stream(g)?;
        let n = words.len();
        let v = &self.kernel.config().vocab;
        let sign = self.kernel.config().base_words.get(&self.cfg.sign).copied();
        let o = (self.offer(g, words.nodes.last().copied())?)
            .ok_or("the numeric read of this word start has not been made")?;
        let newest = words.nodes.last().copied();
        // the newest word is the sign word, said where a read (not a continuation) stood
        let after_sign = if let Some(t) = newest {
            let nodes = &words.nodes;
            let before = nodes.len().checked_sub(2).map(|i| nodes[i]);
            g.token(t).map(|x| x as u32) == sign
                && sign.is_some()
                && self.spell.token_word(g, t)?.is_none()
                && !before.is_some_and(|b| flag(g, b, NUMERIC_CONTINUES))
        } else {
            false
        };
        let offer_at = |goal: NodeId| newest.map(|t| (goal, t));
        let mut out = Advance::default();
        if let Some(word) = self.spell.open(g) {
            let state = self.in_word(g, word, &o)?;
            let pre = state
                .spell
                .clone()
                .ok_or("missing numeric spelling prefix")?;
            let s = self.kernel.advance(state, tok, below, None, &o.given)?;
            if tok != v.eow_id() {
                if (g.types.get(NUMERIC_POSTERIOR)).is_some_and(|t| g.dense(word, t).is_some()) {
                    let w = s.num.map_or(-1.0, |x| x.0);
                    out.word_rows.push((NUMERIC_POSTERIOR.into(), vec![w]));
                }
                return Ok(out);
            }
            let answered = s.answered;
            let expire = o.goal.and_then(offer_at);
            let said = match after_sign {
                // after a sign word the read did not offer, nothing is said (the word is not the read's)
                true => (o.cont.is_some()).then(|| (n - 1, format!("{}{pre}", self.cfg.sign), 2)),
                false if answered => Some((n, pre, 1)),
                false => None,
            };
            let said = match said {
                Some((x, said, tokens)) => {
                    self.trace(g, &words, x, said, tokens, o.goal, at.said)?
                }
                None => None,
            };
            let ends = Ends {
                answered,
                continues: None,
                said,
                expire,
            };
            out.settlement = Some(self.settlement(g, &words.nodes, ends, at.author)?);
            return Ok(out);
        }
        let answer = self.answer(g, &words, &o)?;
        let state = ValueReadState {
            cont: o.cont.clone(),
            ..Default::default()
        };
        let s = self
            .kernel
            .advance(state, tok, below, answer.as_ref(), &o.given)?;
        if tok == v.spell_id() {
            // the read's posterior weight, kept on the Goal of the word SPELL opens
            let w = s.num.map_or(-1.0, |x| x.0);
            out.word_rows.push((NUMERIC_POSTERIOR.into(), vec![w]));
            return Ok(out);
        }
        let answered = s.answered;
        let (continues, expire) = match (s.cont, o.goal) {
            (Some(c), Some(goal)) => (Some((c.lam, goal)), None),
            _ => (None, o.goal.and_then(offer_at)),
        };
        let mut ends = Ends {
            answered,
            continues,
            said: None,
            expire,
        };
        if Some(tok) == sign && o.cont.is_none() {
            out.settlement = Some(self.settlement(g, &words.nodes, ends, at.author)?);
            return Ok(out);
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
            false if answered => (o.given.values.iter().map(|x| &x.0))
                .find(|v| base.get(v.as_str()) == Some(&tok))
                .cloned()
                .map(|v| (n, v, 1)),
            false => None,
        };
        if let Some((x, said, tokens)) = said {
            ends.said = self.trace(g, &words, x, said, tokens, o.goal, at.said)?;
        }
        out.settlement = Some(self.settlement(g, &words.nodes, ends, at.author)?);
        Ok(out)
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
    /// graph alone; the read of the word start must have been made (the step chain's read phase).
    fn apply(&self, g: &Graph, _: NodeId, _: NodeId, row: &[f64]) -> Result<Output, String> {
        let (out, counted) = self.mix_counted(g, row, |_, _, _| {})?;
        Ok(Output {
            row: out,
            work: self.work(),
            counted,
        })
    }
    /// Up to three mixtures over the extended vocabulary.
    fn work(&self) -> u64 {
        4 * self.kernel.config().vocab.len() as u64
    }
    fn physical(&self, g: &Graph) -> Physical {
        let tokens = g.token_nodes();
        if self.needs_text(g) {
            let bytes = tokens.iter().fold(0usize, |b, &n| {
                b.saturating_add(self.surface_bytes(g, n).unwrap_or_default())
            });
            self.projection_cost(tokens.len() as u64, tokens.len(), tokens.len(), bytes)
        } else {
            self.projection_cost(tokens.len() as u64, 0, 0, 0)
        }
    }
    fn reads_word_start(&self) -> bool {
        true
    }
    fn read(&self, g: &mut Graph, reads: &mut super::StepReads<'_>) -> Result<bool, String> {
        match reads.policy.as_deref_mut() {
            Some(policy) => self.read_with(g, policy, reads.every, &mut reads.written),
            // a session without a derivation policy makes no read
            None => Ok(false),
        }
    }
    fn room(&self, g: &Graph) -> Result<(), String> {
        NumericStep::room(self, g)
    }
    fn reads_below(&self, g: &Graph, word: u32) -> Result<bool, String> {
        Ok(self.needs_below(g, word))
    }
    fn advance(
        &self,
        g: &Graph,
        word: u32,
        below: &[f64],
        at: &mut AdvanceAt<'_>,
    ) -> Result<Advance, String> {
        NumericStep::advance(self, g, word, below, at)
    }
}

impl NumericStep {
    pub(crate) fn mix_recorded(
        &self,
        g: &Graph,
        row: &[f64],
        record: impl FnMut(
            crate::quantity::ReadStage,
            &crate::cycle::selection::Selection,
            &crate::cycle::selection::ReadProposal,
        ),
    ) -> Result<Vec<f64>, String> {
        self.mix_counted(g, row, record).map(|(row, _)| row)
    }

    fn mix_counted(
        &self,
        g: &Graph,
        row: &[f64],
        record: impl FnMut(
            crate::quantity::ReadStage,
            &crate::cycle::selection::Selection,
            &crate::cycle::selection::ReadProposal,
        ),
    ) -> Result<(Vec<f64>, Physical), String> {
        let mut visited = 0u64;
        let (newest, words) = if self.needs_text(g) {
            let words = self.stream(g)?;
            visited = words.nodes.len() as u64;
            (words.nodes.last().copied(), Some(words))
        } else {
            let newest = g
                .fold_tokens(Ok(None), |last, n| {
                    visited += 1;
                    if last.is_ok() {
                        *last = self.surface_bytes(g, n).map(|_| Some(n));
                    }
                })
                .map_err(|e| format!("numeric Token order: {e:?}"))??;
            (newest, None)
        };
        let counted = match &words {
            Some(w) => self.projection_cost(
                visited,
                w.nodes.capacity(),
                w.words.capacity(),
                w.words.iter().map(String::capacity).sum(),
            ),
            None => self.projection_cost(visited, 0, 0, 0),
        };
        let o = (self.offer(g, newest)?)
            .ok_or("the numeric read of this word start has not been made")?;
        let out = match self.spell.open(g) {
            Some(word) => {
                let state = self.in_word(g, word, &o)?;
                self.kernel
                    .next_recorded(&state, row, None, &o.given, record)?
            }
            None => {
                let answer = match &words {
                    Some(w) => self.answer(g, w, &o)?,
                    None => None,
                };
                let answered = newest.is_some_and(|t| flag(g, t, NUMERIC_ANSWERED));
                let state = ValueReadState {
                    answered,
                    cont: o.cont.clone(),
                    ..Default::default()
                };
                self.kernel
                    .next_recorded(&state, row, answer.as_ref(), &o.given, record)?
            }
        };
        Ok((out, counted))
    }
}
