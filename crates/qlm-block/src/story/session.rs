//! **Story execution.** A [`StorySession`] runs a story one token at a time: the sentence block
//! through a sentence [`Session`] (restarted at START after every END, as the block is
//! sentence-level), the story's [`StoryState`], and the model's [`StoryMemory`] corrections.
//! [`score_story`] is the full path: each sentence run whole ([`Model::run`]) and corrected
//! position by position from the same states; a session reproduces it bit for bit.
//!
//! A model without story memory runs the same way with no corrections: each sentence then has
//! the block's own distribution, so the two can be compared on the same stories.
//!
//! On [`ReadPath::Graph`] one token graph spans the story: every token, END included, becomes a
//! Token node, every sentence begins with a Sentence node, and each sentence's attention is
//! addressed over its own token nodes and its reads take their value rows from them
//! ([`crate::token_graph`]). [`StorySession::on_graph`] writes them into a caller's working graph
//! (a composed session's document graph: one graph per document).

use super::admission::AdmittedStory;
use super::{SentenceTerms, StoryAdmission, StoryContext, StoryError, StoryLimits, StoryState};
use crate::model::Model;
use crate::read_parts::ReadSource;
use crate::readout::logsumexp;
use crate::readout::rows::DecayState;
use crate::route::Policy;
use crate::session::{Inspection, Session};
use crate::token_graph::{ReadPath, TokenGraph};
use qlm_wgraph::{Mode, Provenance};
use std::cell::RefCell;
use std::ops::Deref;

/// In a session's record: something the caller gave that has no identity here.
pub const UNTRACKED: &str = "untracked";

pub struct StorySession<M: Deref<Target = Model> + Clone> {
    model: M,
    policy: Policy,
    state: StoryState,
    sentence: Session<M>,
    /// The current sentence's corrections (`None` without story memory).
    terms: Option<SentenceTerms>,
    /// Log-probability (nats) of every scored token, `None` where appended unscored.
    history: Vec<Option<f64>>,
    path: ReadPath,
    /// Whether the token graph is the caller's ([`StorySession::on_graph`]), not the story's own.
    shared: bool,
    /// What the story's readers see under an admission policy (`None`: the whole story, `state`).
    admitted: Option<AdmittedStory>,
    /// The mode of the sentence in progress: of its last token that was not observed, else
    /// observed; unknown (`None`) if a token came without its origin and none was otherwise.
    mode: Option<Mode>,
    /// The readout rows' decayed-mean sums over the story's Token nodes (derived, rebuilt when the nodes are
    /// not an extension of those seen); `None` without decayed-mean parts.
    decay: Option<RefCell<StoryDecay>>,
    /// The composition's exact memory, for readout terms filtered to the ids unattested after the previous token
    /// ([`crate::readout::rows::Target::UnattestedAfterPrev`]): the composition's own tables, shared, not a copy.
    exact: Option<std::sync::Arc<crate::exact::ExactMemory>>,
}

/// The decayed-mean sums of a story session, with the Token nodes and tokens they were advanced over, and, when a
/// part has an origin policy, each node's recorded origin (read once, when the node is first seen: a token's
/// origin is recorded as it is pushed, and the debug check re-reads it from the graph).
struct StoryDecay {
    nodes: Vec<qlm_wgraph::basics::NodeId>,
    tokens: Vec<usize>,
    origins: Vec<Option<Mode>>,
    state: DecayState,
}

/// The recorded origins of Token nodes `nodes` (`None`: a node with no provenance).
fn origins_of(tg: &TokenGraph, nodes: &[qlm_wgraph::basics::NodeId]) -> Vec<Option<Mode>> {
    let g = tg.graph();
    let g = g.borrow();
    nodes
        .iter()
        .map(|&n| g.provenance(n).map(|p| p.mode))
        .collect()
}

fn terms_of(m: &Model, st: &StoryState) -> Option<SentenceTerms> {
    m.story.as_ref().map(|s| s.sentence_terms(st))
}

impl<M: Deref<Target = Model> + Clone> StorySession<M> {
    /// An empty story under a threshold or matched policy, bounded by `limits`, its attention
    /// addressed over the story's token graph ([`ReadPath::Graph`] with the story's own token
    /// limit; [`StorySession::on_path`] chooses the path).
    pub fn new(model: M, policy: Policy, limits: StoryLimits) -> Result<Self, String> {
        let path = ReadPath::Graph {
            max_tokens: limits.max_tokens,
        };
        Self::on_path(model, policy, limits, path)
    }

    /// As [`StorySession::new`], addressing the attention on `path`: over token arrays, or over
    /// a token graph of the whole story, whose `max_tokens` must cover `limits.max_tokens` (the
    /// story refuses a token before its graph would).
    pub fn on_path(
        model: M,
        policy: Policy,
        limits: StoryLimits,
        path: ReadPath,
    ) -> Result<Self, String> {
        if let ReadPath::Graph { max_tokens } = path {
            if max_tokens < limits.max_tokens {
                return Err(format!(
                    "a token graph of {max_tokens} tokens for a story of up to {}",
                    limits.max_tokens
                ));
            }
        }
        let tg = Self::token_graph(&model, path)?;
        Self::with_graph(model, policy, limits, path, tg, false, None)
    }

    /// As [`StorySession::new`], writing the story's Token and Sentence nodes and their rows into
    /// the caller's working graph `graph` (a composed session's document graph), whose budgets
    /// must cover them ([`crate::token_graph::budgets`] of `limits.max_tokens`). Refused: a graph
    /// without room for the first sentence, or with a region open. A token the graph refuses is
    /// refused by the story with nothing changed ([`StoryError::Graph`]).
    pub fn on_graph(
        model: M,
        policy: Policy,
        limits: StoryLimits,
        graph: qlm_wgraph::SharedGraph,
    ) -> Result<Self, String> {
        let tg = TokenGraph::on(&model, graph, limits.max_tokens).map_err(|e| format!("{e:?}"))?;
        let path = ReadPath::Graph {
            max_tokens: limits.max_tokens,
        };
        Self::with_graph(model, policy, limits, path, Some(tg), true, None)
    }

    /// As [`StorySession::on_graph`], with a composition's exact memory for readout terms filtered by what it
    /// attests ([`crate::readout::rows::Target::UnattestedAfterPrev`]; [`crate::compose::Composition::session`]).
    pub fn on_graph_with(
        model: M,
        policy: Policy,
        limits: StoryLimits,
        graph: qlm_wgraph::SharedGraph,
        exact: Option<std::sync::Arc<crate::exact::ExactMemory>>,
    ) -> Result<Self, String> {
        let tg = TokenGraph::on(&model, graph, limits.max_tokens).map_err(|e| format!("{e:?}"))?;
        let path = ReadPath::Graph {
            max_tokens: limits.max_tokens,
        };
        Self::with_graph(model, policy, limits, path, Some(tg), true, exact)
    }

    fn with_graph(
        model: M,
        policy: Policy,
        limits: StoryLimits,
        path: ReadPath,
        tg: Option<TokenGraph>,
        shared: bool,
        exact: Option<std::sync::Arc<crate::exact::ExactMemory>>,
    ) -> Result<Self, String> {
        if model.readout_rows.is_some() && tg.is_none() {
            return Err("readout terms over named rows read the story's Token nodes: they run on the token graph".into());
        }
        // a term filtered by exact memory's attestation reads a composition's exact memory: without one it is
        // refused, never run unfiltered
        let attests = (model.readout_rows.as_ref())
            .is_some_and(|r| r.has_target(crate::readout::rows::Target::UnattestedAfterPrev));
        match &exact {
            None if attests => {
                return Err("a readout term filtered to ids unattested after the previous token needs the composition's exact memory (a composed session)".into())
            }
            Some(e) if attests && e.vocab() != model.v1() => {
                return Err(format!(
                    "the exact memory covers {} ids, the model {}",
                    e.vocab(),
                    model.v1()
                ))
            }
            _ => {}
        }
        let exact = exact.filter(|_| attests);
        let state = StoryState::new(model.end(), limits)
            .keeping(model.story_read.as_ref().map_or(0, |r| r.window()));
        let sentence = Session::new(model.clone(), policy.clone())?
            .in_story(model.story_context(state.recent()))
            .with_token_graph(tg);
        let terms = terms_of(&model, &state);
        let decay = (model.readout_rows.as_ref())
            .filter(|r| r.has_decay())
            .map(|r| {
                RefCell::new(StoryDecay {
                    nodes: Vec::new(),
                    tokens: Vec::new(),
                    origins: Vec::new(),
                    state: r.decay_state(),
                })
            });
        let s = StorySession {
            model,
            policy,
            state,
            sentence,
            terms,
            history: Vec::new(),
            path,
            shared,
            admitted: None,
            mode: Some(Mode::Observed),
            decay,
            exact,
        };
        // the first position's rows (its sentence node's); the node's room covers them ([`TokenGraph`]'s row width)
        s.write_readout();
        Ok(s)
    }

    fn token_graph(model: &Model, path: ReadPath) -> Result<Option<TokenGraph>, String> {
        match path {
            ReadPath::Array => Ok(None),
            ReadPath::Graph { max_tokens } => TokenGraph::new(model, max_tokens)
                .map(Some)
                .map_err(|e| format!("{e:?}")),
        }
    }

    /// The same (empty) story whose readers see only the sentences `admission` admits. Every token
    /// must then be taken with its origin ([`StorySession::push_from`],
    /// [`StorySession::push_unscored_from`]): one without is refused, never assumed observed.
    pub fn with_admission(mut self, admission: StoryAdmission) -> Self {
        assert_eq!(self.state.tokens(), 0, "set before the story begins");
        let window = self.model.story_read.as_ref().map_or(0, |r| r.window());
        let (end, limits) = (self.model.end(), self.state.limits());
        self.admitted = Some(AdmittedStory::new(admission, end, limits, window));
        self
    }

    /// The admission policy, if any.
    pub fn admission(&self) -> Option<&StoryAdmission> {
        self.admitted.as_ref().map(AdmittedStory::policy)
    }

    /// What produced this session's results, for a run's record: the model's id and what was
    /// changed since its checkpoint (`null`: nothing), this build of the engine, the admission
    /// policy or `"off"`, and where the attention's routes come from: `"model"`, or `"untracked"`
    /// for a policy the caller gave, which nothing here identifies.
    pub fn record(&self) -> serde_json::Value {
        serde_json::json!({
            "model_id": self.model.id,
            "derivation": self.model.derivation.as_ref().map(|d| d.to_json()),
            "engine_revision": qlm_format::ENGINE_REVISION,
            "admission": self.admission().map_or("off".into(), |a| a.to_json()),
            "routes": match self.policy {
                Policy::Threshold => "model",
                Policy::Matched(_) | Policy::Explicit(_) => UNTRACKED,
            },
        })
    }

    /// Whether every token must come with its origin (the session has an admission policy).
    pub fn needs_origin(&self) -> bool {
        self.admitted.is_some()
    }

    /// The story as its memory sees it: [`StorySession::state`], or the sentences admitted to the
    /// memory.
    pub fn memory_state(&self) -> &StoryState {
        (self.admitted.as_ref()).map_or(&self.state, AdmittedStory::memory)
    }

    /// The story read's candidates for the next sentence, on the token graph `tg` (graph path).
    fn story_context(&self, tg: Option<&TokenGraph>) -> Option<StoryContext> {
        match &self.admitted {
            None => self.model.story_context(self.state.recent()),
            Some(a) => {
                let recent = a.recent(tg);
                self.model.story_context(recent.iter().map(Vec::as_slice))
            }
        }
    }

    /// Checks that what the story keeps beside its token graph is an index of it (graph path; on the array path
    /// the arrays are the story and there is nothing to check). Rebuilt from the graph and compared whole:
    /// - the story's counts, current sentence and kept sentences ([`StoryState`]), from the Token nodes in order;
    /// - under an admission policy, the story memory, from the folded sentences' nodes and the current words;
    /// - the sentence terms, from the memory;
    /// - the sentence's story-read candidates, from the admitted or kept sentences.
    ///
    /// The error names the first that differs.
    pub fn check_indexes(&self) -> Result<(), String> {
        let Some(tg) = self.sentence.token_graph() else {
            return Ok(());
        };
        {
            let shared = tg.graph();
            let g = shared.borrow();
            let toks =
                (g.token_nodes().iter()).map(|&n| g.token(n).expect("a token node") as usize);
            let (limits, keep) = (self.state.limits(), self.state.kept());
            let state = StoryState::of_tokens(self.model.end(), limits, keep, toks)
                .map_err(|e| format!("the Token nodes are not a story: {e}"))?;
            if state != self.state {
                return Err("the story's counts are not its Token nodes'".into());
            }
            if let Some(a) = &self.admitted {
                let memory = (a.rebuilt_memory(&g, self.state.current()))
                    .map_err(|e| format!("the admitted sentences are not a story: {e}"))?;
                if !memory.same_story(a.memory()) {
                    return Err("the story memory is not its admitted sentences' nodes'".into());
                }
            }
        }
        if terms_of(&self.model, self.memory_state()) != self.terms {
            return Err("the sentence terms are not the story memory's".into());
        }
        if self.story_context(Some(tg)).as_ref() != self.sentence.story_context() {
            return Err("the story read's candidates are not the story's sentences'".into());
        }
        Ok(())
    }

    /// The read path in use.
    pub fn read_path(&self) -> ReadPath {
        self.path
    }

    /// The story's token graph (graph path only).
    pub fn token_graph_ref(&self) -> Option<&TokenGraph> {
        self.sentence.token_graph()
    }

    pub fn model(&self) -> &Model {
        &self.model
    }
    pub fn state(&self) -> &StoryState {
        &self.state
    }
    pub fn history(&self) -> &[Option<f64>] {
        &self.history
    }

    /// The summed log-probability (nats) of the appended tokens; `None` if any was unscored.
    pub fn total_logp(&self) -> Option<f64> {
        self.history.iter().copied().sum()
    }

    /// The next token's log-probabilities over words and END, story corrections applied.
    pub fn next_log_probs(&self) -> Vec<f64> {
        self.corrected(self.base_logits())
    }

    /// The story corrections applied to caller-supplied sentence logits `z` (one per word and
    /// END, V1) at the current position: what [`StorySession::next_log_probs`] does with the
    /// block's own logits, so `next_log_probs()` equals `log_probs_from(base_logits())`. For
    /// research sentence models evaluated outside the engine. Refused (nothing changes): logits
    /// over another vocabulary, or any value that is not finite (NaN or infinite; a masked
    /// outcome is a large negative logit, not minus infinity).
    pub fn log_probs_from(&self, z: Vec<f64>) -> Result<Vec<f64>, StoryError> {
        if z.len() != self.model.v1() {
            return Err(StoryError::Logits {
                len: z.len(),
                v1: self.model.v1(),
            });
        }
        if let Some(index) = z.iter().position(|x| !x.is_finite()) {
            return Err(StoryError::NonFinite { index });
        }
        Ok(self.corrected(z))
    }

    fn corrected(&self, z: Vec<f64>) -> Vec<f64> {
        match (&self.model.story, &self.terms) {
            (Some(mem), Some(t)) => mem.log_probs(z, t, self.memory_state()),
            _ => {
                let s = logsumexp(&z);
                z.into_iter().map(|x| x - s).collect()
            }
        }
    }

    /// The block's own next-token logits (before the story corrections): the readout of the block state, plus
    /// the model's readout terms over named rows if it has them ([`crate::readout::rows`]), read from the story's
    /// last Token nodes.
    pub fn base_logits(&self) -> Vec<f64> {
        let mut z = self.sentence.next_logits().0;
        let v1 = z.len();
        if let Some(rows) = self.readout_rows() {
            let rr = self.model.readout_rows.as_ref().expect("rows were read");
            self.with_filters(v1, |filters| rr.add_rows_to(&mut z, &rows, filters));
        }
        z
    }

    /// The model's readout terms over named rows at the next position, in list order: each term's row and what it
    /// adds to the logits ([`crate::readout::rows::ReadoutRows::readings`]). The block's readout plus these
    /// contributions, added in order, is [`StorySession::base_logits`] bit for bit. Empty without readout terms.
    /// The rows are the ones on the position's node ([`crate::token_graph::READOUT_TERM`]).
    pub fn readout_terms(&self) -> Vec<crate::readout::rows::TermReading> {
        let Some(rows) = self.readout_rows() else {
            return Vec::new();
        };
        let rr = self.model.readout_rows.as_ref().expect("rows were read");
        let v1 = self.model.v1();
        self.with_filters(v1, |filters| rr.readings_of(rows, filters))
    }

    /// The readout terms' rows at the next position, as the readout reads them: from the position's query node
    /// ([`crate::token_graph::READOUT_TERM`]). None without readout terms.
    pub fn readout_rows(&self) -> Option<Vec<Vec<f64>>> {
        self.model.readout_rows.as_ref()?;
        let tg = (self.sentence.token_graph())
            .expect("readout rows run on the token graph (checked at the start)");
        Some(
            tg.readout()
                .expect("written when the position was completed"),
        )
    }

    /// An intervention: replaces the readout terms' rows at the next position on its query node (`rows[i]`: term
    /// `i`'s), so the readout, the inspection and any read of the node see them. The position's later reads use
    /// them; the next token's position is computed afresh from the story. Refused (nothing changes): a model
    /// without readout terms, a count or width that is not the terms', a value that is not finite, or an open
    /// region.
    pub fn set_readout_rows(&mut self, rows: &[Vec<f64>]) -> Result<(), StoryError> {
        if self.model.readout_rows.is_none() {
            return Err(StoryError::Unsupported("a model without readout terms"));
        }
        let tg = (self.sentence.token_graph())
            .expect("readout rows run on the token graph (checked at the start)");
        tg.set_readout(rows)
            .map_err(|e| StoryError::Graph(format!("{e:?}")))
    }

    /// Computes the readout terms' rows at the next position from the story (its last Token nodes and the decayed
    /// sums brought up to date) and writes them on its query node: called once the position is complete (at the
    /// start, after each token with its origin, and on a reset). Nothing without readout terms.
    fn write_readout(&self) {
        let Some(rr) = self.model.readout_rows.as_ref() else {
            return;
        };
        let tg = (self.sentence.token_graph())
            .expect("readout rows run on the token graph (checked at the start)");
        let recent = tg.last_tokens(rr.reach());
        let rows = match &self.decay {
            None => rr.rows(&recent, &rr.decay_state()),
            Some(d) => {
                let d = &mut *d.borrow_mut();
                if tg.sync_tokens(&mut d.nodes, &mut d.tokens) {
                    d.state = rr.decay_state();
                    d.origins.clear();
                }
                let origins = if rr.has_origin_policy() {
                    let new = origins_of(tg, &d.nodes[d.origins.len()..]);
                    d.origins.extend(new);
                    Some(d.origins.as_slice())
                } else {
                    None
                };
                rr.advance(&mut d.state, &d.tokens, origins);
                debug_assert!(decay_is_direct(
                    rr,
                    &d.state,
                    &d.tokens,
                    origins.map(|_| origins_of(tg, &d.nodes)).as_deref()
                ));
                rr.rows(&recent, &d.state)
            }
        };
        tg.set_readout(&rows)
            .expect("the room was checked with the node; written outside regions");
    }

    /// Runs `f` on the outcome sets the readout terms' filters read at the next position, for logits of length
    /// `v1`: the story's seen set, the ids attested after the previous token, the last pushed ids.
    fn with_filters<R>(&self, v1: usize, f: impl FnOnce(&crate::readout::rows::Filters) -> R) -> R {
        let rr = self.model.readout_rows.as_ref().expect("readout terms");
        let tg = (self.sentence.token_graph())
            .expect("readout rows run on the token graph (checked at the start)");
        // the seen set, for terms filtered to the story's unseen outcomes (engine requirement 34)
        let seen =
            (rr.has_target(crate::readout::rows::Target::UnseenInStory)).then(|| tg.seen(v1));
        // the ids attested after the previous pushed token (END included; none at the story's start)
        let attested =
            (self.exact.as_ref()).map(|e| e.attested_after(tg.last_tokens(1).first().copied(), v1));
        // the last pushed ids, for terms excluding recent ids (END included, no reset at sentence ends)
        let last = tg.last_tokens(rr.exclude_reach());
        f(&crate::readout::rows::Filters {
            seen: seen.as_deref(),
            attested: attested.as_deref(),
            last: &last,
            pushed: last.len(),
        })
    }

    /// The readout input at the next position (engine requirement 13): the vector the readout
    /// multiplies to give [`StorySession::base_logits`] (before any readout terms over named rows), i.e. the block state with this story's read
    /// added and the interaction block applied. The story corrections (cache, opening prior) come
    /// after the readout and are not in it.
    pub fn readout_input(&self) -> Vec<f64> {
        self.sentence.next_state()
    }

    /// The next position inspected ([`Session::inspect`]): every read's candidates, scores, route,
    /// retrieved values and contribution. On the graph path the story read's candidates name
    /// their Token nodes too.
    pub fn inspect(&self) -> Inspection {
        let mut out = self.sentence.inspect();
        let Some(tg) = self.sentence.token_graph() else {
            return out;
        };
        let g = tg.graph();
        let g = g.borrow();
        let toks = g.token_nodes();
        let nodes: Vec<_> = match &self.admitted {
            Some(a) => a.nodes(&g),
            None => {
                // the kept sentences' tokens (each followed by its END) stand just before the
                // current sentence's
                let kept: usize = self.state.recent().map(|s| s.len() + 1).sum();
                let mut at = toks.partition_point(|&n| n < tg.sentence()) - kept;
                let mut nodes = Vec::new();
                for s in self.state.recent() {
                    nodes.extend_from_slice(&toks[at..at + s.len()]);
                    at += s.len() + 1;
                }
                nodes
            }
        };
        for a in &mut out.addressed {
            if a.source == ReadSource::Story {
                (a.candidates.iter_mut().zip(&nodes)).for_each(|(c, &n)| c.node = Some(n));
            }
        }
        out
    }

    /// A session for the next sentence, reading the story's recent sentences (if the model has a
    /// story read), on the token graph `tg` (graph path).
    fn new_sentence(&self, tg: Option<TokenGraph>) -> Session<M> {
        Session::new(self.model.clone(), self.policy.clone())
            .expect("the policy was accepted at the start")
            .in_story(self.story_context(tg.as_ref()))
            .with_token_graph(tg)
    }

    /// Whether `tok` would be accepted now, without changing anything: in range, within the
    /// story's limit, and with room in the token graph (a document graph's budgets, no open
    /// region). [`StorySession::push`] and [`StorySession::push_unscored`] refuse exactly when
    /// this does, so a caller can check before changing state of its own.
    pub fn check_push(&self, tok: usize) -> Result<(), StoryError> {
        if tok > self.model.end() {
            return Err(StoryError::Token {
                tok,
                end: self.model.end(),
            });
        }
        let max_tokens = self.state.limits().max_tokens;
        if self.state.tokens() >= max_tokens {
            return Err(StoryError::Full { max_tokens });
        }
        if let Some(g) = self.sentence.token_graph() {
            let room = match tok == self.model.end() {
                true => g.check_token_then_sentence(),
                false => g.check_token(),
            };
            room.map_err(|e| StoryError::Graph(format!("{e:?}")))?;
        }
        // END closes the sentence and is not read by the sentence's role filters
        if tok != self.model.end() {
            self.sentence.check_token(tok).map_err(|_| {
                StoryError::Graph(format!(
                    "token {tok} cannot be read: no role state the filter predicts emits it"
                ))
            })?;
        }
        Ok(())
    }

    fn append(&mut self, tok: usize, origin: Option<Mode>) -> Result<(), StoryError> {
        if self.admitted.is_some() && origin.is_none() {
            return Err(StoryError::Unsupported(
                "a token without its origin under an admission policy",
            ));
        }
        // checked first, so a token refused (out of range, past the limit, or by the token
        // graph: a document graph's budgets or an open region) changes nothing
        self.check_push(tok)?;
        let closed = self.state.push(tok)?;
        self.mode = match origin {
            Some(Mode::Observed) => self.mode,
            Some(m) => Some(m),
            None => self.mode.filter(|&m| m != Mode::Observed),
        };
        if !closed {
            self.sentence.push_unscored(tok);
            self.record_origin(self.sentence.token_graph(), origin);
            if let Some(a) = &mut self.admitted {
                a.word(tok);
            }
            self.write_readout();
            return Ok(());
        }
        let mut tg = self.sentence.take_token_graph();
        if let Some(g) = &mut tg {
            g.push(&self.model, tok).expect("within the story's limit");
        }
        self.record_origin(tg.as_ref(), origin);
        let mode = self.mode.replace(Mode::Observed);
        let refold = match (&mut self.admitted, mode) {
            (Some(a), Some(mode)) => a.close(mode, tg.as_ref()),
            _ => true,
        };
        if let Some(g) = &mut tg {
            g.begin_sentence(&self.model)
                .expect("within the story's limit");
        }
        self.sentence = self.new_sentence(tg);
        if refold {
            self.terms = terms_of(&self.model, self.memory_state());
        }
        self.write_readout();
        Ok(())
    }

    /// Records the last token's origin, if given, on its node, and the sentence's mode so far on
    /// the sentence's, where it is known.
    fn record_origin(&self, tg: Option<&TokenGraph>, origin: Option<Mode>) {
        let (Some(tg), Some(origin)) = (tg, origin) else {
            return;
        };
        let by = |mode| Provenance {
            mode,
            by: None,
            op: "story.push".into(),
        };
        let g = tg.graph();
        let mut g = g.borrow_mut();
        let n = *g.token_nodes().last().expect("just written");
        g.set_provenance(n, by(origin)).expect("a token node");
        if let Some(mode) = self.mode {
            g.set_provenance(tg.sentence(), by(mode))
                .expect("a sentence node");
        }
    }

    /// Append a token (a word, or END to close the sentence); returns its log-probability.
    /// A refused token (out of range, or past the story's limit) changes nothing.
    pub fn push(&mut self, tok: usize) -> Result<f64, StoryError> {
        self.scored(tok, None)
    }

    /// [`StorySession::push`] of a token `origin` produced, recorded as the provenance of its
    /// Token node (graph path) and used by the admission policy, if any.
    pub fn push_from(&mut self, tok: usize, origin: Mode) -> Result<f64, StoryError> {
        self.scored(tok, Some(origin))
    }

    fn scored(&mut self, tok: usize, origin: Option<Mode>) -> Result<f64, StoryError> {
        if tok > self.model.end() {
            return Err(StoryError::Token {
                tok,
                end: self.model.end(),
            });
        }
        let lp = self.next_log_probs()[tok];
        self.append(tok, origin)?;
        self.history.push(Some(lp));
        Ok(lp)
    }

    /// Append a token without scoring it (a prompt).
    pub fn push_unscored(&mut self, tok: usize) -> Result<(), StoryError> {
        self.append(tok, None)?;
        self.history.push(None);
        Ok(())
    }

    /// [`StorySession::push_unscored`] of a token `origin` produced.
    pub fn push_unscored_from(&mut self, tok: usize, origin: Mode) -> Result<(), StoryError> {
        self.append(tok, Some(origin))?;
        self.history.push(None);
        Ok(())
    }

    /// The next token by inverse-CDF sampling with a uniform draw u in [0, 1): the first token
    /// whose cumulative probability exceeds u (the last if rounding leaves u above the total).
    pub fn sample(&self, u: f64) -> usize {
        crate::sample::inverse_cdf(&self.next_log_probs(), u)
    }

    /// Begin a new story (the limits are kept), on a new token graph of the story's own.
    /// Refused (nothing changes) for a story writing into a caller's graph
    /// ([`StorySession::on_graph`]): a document's graph holds one story.
    pub fn reset(&mut self) -> Result<(), StoryError> {
        if self.shared {
            return Err(StoryError::Graph(
                "a story on a document's graph cannot begin a new story".into(),
            ));
        }
        self.state.reset();
        self.mode = Some(Mode::Observed);
        if let Some(a) = &mut self.admitted {
            a.reset();
        }
        let tg = Self::token_graph(&self.model, self.path).expect("accepted at the start");
        self.sentence = self.new_sentence(tg);
        self.terms = terms_of(&self.model, self.memory_state());
        self.history.clear();
        if let Some(d) = &self.decay {
            let rr = self
                .model
                .readout_rows
                .as_ref()
                .expect("decay comes with the rows");
            *d.borrow_mut() = StoryDecay {
                nodes: Vec::new(),
                tokens: Vec::new(),
                origins: Vec::new(),
                state: rr.decay_state(),
            };
        }
        self.write_readout();
        Ok(())
    }
}

/// Whether the sums give the direct sums' decayed means (within rounding): the debug check of the derived sums.
fn decay_is_direct(
    rr: &crate::readout::rows::ReadoutRows,
    st: &DecayState,
    story: &[usize],
    origins: Option<&[Option<Mode>]>,
) -> bool {
    use crate::readout::rows::{decayed_means_direct, RowPart};
    let rows = rr.rows(&vec![rr.before; rr.reach()], st);
    let mut at = rows.iter().flatten();
    for t in &rr.terms {
        for p in &t.parts {
            match p {
                RowPart::Lookup { table, .. } => {
                    at.by_ref().take(rr.tables[*table].width).for_each(drop);
                }
                RowPart::DecayedMean {
                    table,
                    min_offset,
                    decays,
                    origins: policy,
                } => {
                    let wts: Option<Vec<f64>> = policy.as_ref().map(|p| match origins {
                        Some(o) => o.iter().map(|&m| p.of(m)).collect(),
                        None => vec![p.of(Some(Mode::Observed)); story.len()],
                    });
                    let want = decayed_means_direct(
                        &rr.tables[*table],
                        *min_offset,
                        decays,
                        story,
                        wts.as_deref(),
                    );
                    for b in want {
                        let a = *at.next().expect("a row as wide as its parts");
                        if (a - b).abs() > 1e-9 * (1.0 + b.abs()) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    true
}

/// Every token's log-probability (nats) in a story of sentences (each ending in END), by the
/// full path: each sentence run whole, corrected from the story state before each token.
pub fn score_story(
    m: &Model,
    story: &[Vec<usize>],
    policy: &Policy,
    limits: StoryLimits,
) -> Result<Vec<f64>, StoryError> {
    let mut st =
        StoryState::new(m.end(), limits).keeping(m.story_read.as_ref().map_or(0, |r| r.window()));
    let mut out = Vec::new();
    // the story's tokens so far, for readout terms over named rows
    let mut seen: Vec<usize> = Vec::new();
    let mut decay = m.readout_rows.as_ref().map(|r| r.decay_state());
    // the same tokens as flags over the outcomes, for terms filtered to the unseen ones (engine requirement 34)
    use crate::readout::rows::Target;
    if (m.readout_rows.as_ref()).is_some_and(|r| r.has_target(Target::UnattestedAfterPrev)) {
        return Err(StoryError::Unsupported(
            "a readout term filtered to ids unattested after the previous token reads a composition's exact memory: score through a composed session",
        ));
    }
    let filtered = (m.readout_rows.as_ref()).is_some_and(|r| r.has_target(Target::UnseenInStory));
    let mut seen_set = vec![false; if filtered { m.v1() } else { 0 }];
    // the story is checked whole first, so a refusal scores nothing
    for (k, s) in story.iter().enumerate() {
        if let Some(&y) = s.iter().find(|&&y| y > m.end()) {
            return Err(StoryError::Token {
                tok: y,
                end: m.end(),
            });
        }
        // END closes a sentence, as in a session and in story features: one inside a sentence is refused,
        // not scored as a mid-sentence token
        if let Some(position) = (s.iter().position(|&y| y == m.end())).filter(|&p| p + 1 < s.len())
        {
            return Err(StoryError::EndInside {
                sentence: k,
                position,
            });
        }
    }
    for s in story {
        let terms = terms_of(m, &st);
        let pv = m.run_in_story(s, policy, m.story_context(st.recent()).as_ref());
        let v1 = m.v1();
        for (t, &y) in s.iter().enumerate() {
            let mut z = pv.z[t * v1..(t + 1) * v1].to_vec();
            if let Some(rr) = &m.readout_rows {
                let recent: Vec<usize> = seen.iter().rev().take(rr.reach()).copied().collect();
                let d = decay.as_mut().expect("made with the rows");
                // token ids alone: observed text (an origin policy reads them as observed)
                rr.advance(d, &seen, None);
                let last: Vec<usize> = seen
                    .iter()
                    .rev()
                    .take(rr.exclude_reach())
                    .copied()
                    .collect();
                let f = crate::readout::rows::Filters {
                    seen: filtered.then_some(seen_set.as_slice()),
                    attested: None,
                    last: &last,
                    pushed: seen.len(),
                };
                rr.add_to(&mut z, &recent, d, &f);
            }
            seen.push(y);
            if let Some(f) = seen_set.get_mut(y) {
                *f = true;
            }
            let lp = match (&m.story, &terms) {
                (Some(mem), Some(tm)) => mem.log_probs(z, tm, &st)[y],
                _ => z[y] - logsumexp(&z),
            };
            st.push(y)?;
            out.push(lp);
        }
    }
    Ok(out)
}
