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
use qlm_wgraph::{Graph, NodeKind};
use std::collections::HashMap;
use std::sync::Arc;

pub const NUMERIC_STEP_SEMANTICS: &str = "qlm-block/numeric-step/1";
pub const NUMERIC_READ: &str = "numeric.read";
pub const NUMERIC_OFFER: &str = "numeric.offer";
pub const NUMERIC_CONTINUES: &str = "numeric.continues";
pub const NUMERIC_POSTERIOR: &str = "numeric.posterior";
pub const NUMERIC_ANSWERED: &str = "numeric.answered";

/// The computation reads of a composition: configuration and tables, no document state.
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

/// A said value awaiting its Token node: the Goal it responds to, the exact value, the committed Results that
/// produced that value (with their probability in the read), and how many Token nodes the value spans.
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
        })
    }

    pub fn config(&self) -> &NumericReadConfig {
        &self.cfg
    }

    /// Dense values and edges one Token may carry for the step: the read's mark, the offer edge, and a
    /// saying (`responds_to`, and an `expresses` edge per committed Result of a derivation).
    pub fn token_room(&self) -> (usize, usize) {
        (1, 2 + self.cfg.derive.depth)
    }

    /// The word stream, read from the document's Token nodes: a base word by its text, a spelled word assembled,
    /// the end token as its configured word.
    pub fn words(&self, g: &Graph) -> Vec<String> {
        (g.token_nodes().iter())
            .map(|&n| match self.spell.token_word(g, n) {
                Some(w) => w,
                None => match g.token(n) {
                    Some(t) if t as u32 == self.end => self.cfg.end_word.clone(),
                    Some(t) => self.words[t as usize].clone(),
                    None => String::new(),
                },
            })
            .collect()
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

    /// The read in force at the word start after the newest Token, if it was made.
    fn offer(&self, g: &Graph, words: &[String]) -> Result<Option<Offer>, String> {
        let Some(&newest) = g.token_nodes().last() else {
            // before the first word: no frame, so no value; nothing to keep
            let lam = self.gate(words)?;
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
        let lam = self.gate(&words)?;
        let mut ran = false;
        let mut goal = None;
        if lam >= self.cfg.min_lam {
            let r = frame(&words, &self.data.lexicon);
            let text = frame_text(&words[r], &self.cfg.end_word);
            let toks = self.cfg.tokens.split(&text);
            let state = QuantityState::read(&toks, &self.data.lexicon, &self.alu)?;
            if !state.records.is_empty() {
                policy.begin(&text)?;
                ran = true;
                goal = offer_in_region(g, &state, policy, &self.cfg, &self.alu)?;
            }
        }
        g.set_dense(newest, read, &[lam]).map_err(e)?;
        if let Some(goal) = goal {
            g.add_edge(newest, offer, goal, 1.0).map_err(e)?;
        }
        Ok(ran)
    }

    /// The Boolean read at the current word start, if it applies.
    fn answer(&self, g: &Graph, words: &[String]) -> Result<Option<AnswerRead>, String> {
        let Some(b) = &self.data.boolean else {
            return Ok(None);
        };
        let lam = b
            .gate
            .lam(&gate_key(words, &self.cfg.question, self.cfg.bool_key))?;
        if lam < self.cfg.min_lam {
            return Ok(None);
        }
        if !self.memory {
            return Err("the Boolean read needs a slot memory below it".into());
        }
        let mem = SlotView::of(g);
        let index = &self.kernel.config().base_words;
        let q: Vec<u32> = (self.cfg.question.words(words).iter())
            .filter_map(|w| index.get(w).copied())
            .collect();
        let dist = b
            .comparison
            .status_in(&q, &mem)
            .and_then(|s| b.table.distribution(s));
        Ok(dist.map(|answers| AnswerRead { lam, answers }))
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

    /// The account of a value said at word `at` (said form `said`), if the read of that word start offered it:
    /// built from the read's Goal on the graph. Returns the saying to write once the value's last Token exists.
    #[allow(clippy::too_many_arguments)]
    fn trace(
        &self,
        g: &Graph,
        words: &[String],
        at: usize,
        said: String,
        tokens: usize,
        goal: Option<NodeId>,
        traces: &mut Vec<ValueTrace>,
    ) -> Result<Option<Said>, String> {
        let (Some(goal), Some(t)) = (goal, QuantityTypes::lookup(g)) else {
            return Ok(None);
        };
        let posterior = self.values(g, goal);
        if !posterior.iter().any(|(v, _)| *v == said) {
            return Ok(None);
        }
        let words = &words[..at.min(words.len())];
        let r = frame(words, &self.data.lexicon);
        let text = frame_text(&words[r], &self.cfg.end_word);
        let state =
            QuantityState::read(&self.cfg.tokens.split(&text), &self.data.lexicon, &self.alu)?;
        let caps: Vec<(Id, String)> = (self.cfg.derive.capabilities.iter())
            .map(|c| (c.id, c.name.clone()))
            .collect();
        let (derivations, nodes) = derivations_of(g, goal, &t, &state, &caps)?;
        let support = trace::support(&derivations, &said, &self.cfg.expression);
        let committed = |n: NodeId| g.attr(n, t.committed) == Some(&qlm_alu::Value::Bool(true));
        // what the selector kept: the selected Result and what it was derived from (records included)
        let mut retained: Vec<(usize, NodeId)> = Vec::new();
        let mut todo: Vec<NodeId> = g.edges(goal, t.asked).iter().map(|e| e.dst).collect();
        while let Some(x) = todo.pop() {
            if let Some(i) = nodes.iter().position(|&m| m == x) {
                if !retained.iter().any(|r| r.0 == i) {
                    retained.push((i, x));
                    todo.extend(g.edges(x, t.derived_from).iter().map(|e| e.dst));
                }
            }
        }
        retained.sort();
        let saying = support.first().map(|&first| Said {
            goal,
            value: derivations.items[first].value.clone(),
            results: (support.iter())
                .filter(|&&i| g.kind(nodes[i]) == Some(NodeKind::Result) && committed(nodes[i]))
                .map(|&i| (nodes[i], derivations.probs[i]))
                .collect(),
            tokens,
        });
        traces.push(ValueTrace {
            position: at,
            value: said,
            lam: self.gate(words)?,
            posterior,
            read: Arc::new(ReadRecord {
                frame: text,
                state,
                derivations,
                goal: Some(goal),
                retained,
            }),
            support,
        });
        Ok(saying)
    }

    /// Writes what the push left, now that the pushed word's Token is the graph's newest: the answered mark, the
    /// continuation after the sign word, a said value, and the expiry of the offer that ended. Room is checked
    /// first: a refusal writes nothing.
    pub fn settle(&self, g: &mut Graph, p: Pending) -> Result<(), String> {
        let e = |e: qlm_wgraph::StateError| format!("the numeric read's settlement: {e:?}");
        if !p.token
            || !(p.answered || p.continues.is_some() || p.said.is_some() || p.expire.is_some())
        {
            return Ok(());
        }
        let nodes = g.token_nodes();
        let &token = nodes.last().ok_or("a pushed word has no Token node")?;
        let t = QuantityTypes::intern(g);
        let offer = g.types.id(NUMERIC_OFFER);
        let answered = g.types.id(NUMERIC_ANSWERED);
        let continues = g.types.id(NUMERIC_CONTINUES);
        let nodes = g.token_nodes();
        let first = match &p.said {
            Some(s) => Some(
                *(nodes.len().checked_sub(s.tokens))
                    .and_then(|i| nodes.get(i))
                    .ok_or("a said value spans more Token nodes than the document holds")?,
            ),
            None => None,
        };
        // room for everything, before anything is written
        let mut edges = vec![(token, usize::from(p.continues.is_some()))];
        if let (Some(s), Some(f)) = (&p.said, first) {
            edges.push((f, 1 + s.results.len()));
        }
        g.room_for(0, &edges).map_err(e)?;
        if p.answered {
            g.set_attr(token, answered, Value::Bool(true)).map_err(e)?;
        }
        if let (Some(s), Some(f)) = (p.said, first) {
            write_said(g, &t, f, s.tokens, s.value, s.goal, &s.results).map_err(e)?;
        }
        if let Some((w, goal)) = p.continues {
            // the offer moves to the sign word's Token
            let before = nodes_before(g, token);
            if let Some(b) = before {
                g.remove_edges(b, offer).map_err(e)?;
            }
            g.set_attr(token, continues, Value::Bool(true)).map_err(e)?;
            g.add_edge(token, offer, goal, w).map_err(e)?;
        }
        if let Some((goal, holder)) = p.expire {
            self.expire(g, &t, goal, holder).map_err(e)?;
        }
        Ok(())
    }

    /// The offer of `goal` ends: its Results that were not committed are marked expired, the Goal's `candidate`
    /// edges are cut back to the Result it asked for (as the selector left it), and the Token `holder` no longer
    /// offers it.
    fn expire(
        &self,
        g: &mut Graph,
        t: &QuantityTypes,
        goal: NodeId,
        holder: NodeId,
    ) -> Result<(), qlm_wgraph::StateError> {
        let offer = g.types.id(NUMERIC_OFFER);
        let asked: Vec<NodeId> = g.edges(goal, t.asked).iter().map(|e| e.dst).collect();
        let candidates = g.edges(goal, t.candidate);
        for c in &candidates {
            expire_result(g, c.dst, t)?;
        }
        g.remove_edges(goal, t.candidate)?;
        for c in candidates.iter().filter(|c| asked.contains(&c.dst)) {
            g.add_edge(goal, t.candidate, c.dst, c.weight)?;
        }
        g.remove_edges(holder, offer)?;
        Ok(())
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

/// A read's derivation set, rebuilt from its Goal while the offer is active: one item per `candidate` edge, in
/// order (a Quantity node is its record; a Result its operation over the nodes it was derived from), with each
/// item's node. The scores are not on the graph (the probabilities are): `scores` is empty, `refused` zero.
fn derivations_of(
    g: &Graph,
    goal: NodeId,
    t: &QuantityTypes,
    state: &QuantityState,
    caps: &[(Id, String)],
) -> Result<(Derivations, Vec<NodeId>), String> {
    let edges = g.edges(goal, t.candidate);
    let nodes: Vec<NodeId> = edges.iter().map(|e| e.dst).collect();
    let mut items: Vec<Derivation> = Vec::with_capacity(nodes.len());
    let mut records = 0usize;
    for &n in &nodes {
        let value = (g.attr(n, t.value).cloned()).ok_or("a derivation's node has no value")?;
        if g.kind(n) == Some(NodeKind::Quantity) {
            let r = records;
            records += 1;
            let sentence = state.records.get(r).map_or(0, |x| x.sentence);
            items.push(Derivation {
                value,
                level: 0,
                op: None,
                operands: vec![Operand::Record(r)],
                used: vec![r],
                last_sentence: sentence,
            });
            continue;
        }
        let prov = g
            .provenance(n)
            .ok_or("a derivation's node has no provenance")?;
        let op = match &prov.by {
            Some(by) => (caps.iter())
                .find(|c| c.0.bytes() == by.0)
                .map(|c| Transform::Capability {
                    id: c.0,
                    name: prov.op.clone(),
                })
                .ok_or("a Result of a capability the read does not offer")?,
            None => Transform::Alu(prov.op.parse().map_err(|e| format!("{e:?}"))?),
        };
        let operands: Vec<Operand> = (g.edges(n, t.derived_from).iter())
            .map(|e| {
                let i = (nodes.iter().position(|&m| m == e.dst))
                    .ok_or("a derivation consumed a node outside its read")?;
                Ok(match items[i].op {
                    None => Operand::Record(items[i].used[0]),
                    Some(_) => Operand::Derived(i),
                })
            })
            .collect::<Result<_, String>>()?;
        let mut used: Vec<usize> = Vec::new();
        let mut last = 0;
        for o in &operands {
            let i = match *o {
                Operand::Record(r) => r,
                Operand::Derived(i) => i,
            };
            let (u, l) = match *o {
                Operand::Record(r) => (vec![r], state.records.get(r).map_or(0, |x| x.sentence)),
                Operand::Derived(_) => (items[i].used.clone(), items[i].last_sentence),
            };
            used.extend(u);
            last = last.max(l);
        }
        used.sort_unstable();
        used.dedup();
        let level = match g.attr(n, t.level) {
            Some(qlm_alu::Value::Int(i)) => num_traits::ToPrimitive::to_usize(i).unwrap_or(0),
            _ => 0,
        };
        items.push(Derivation {
            value,
            level,
            op: Some(op),
            operands,
            used,
            last_sentence: last,
        });
    }
    let d = Derivations {
        items,
        scores: Vec::new(),
        probs: edges.iter().map(|e| e.weight).collect(),
        refused: 0,
    };
    Ok((d, nodes))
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
