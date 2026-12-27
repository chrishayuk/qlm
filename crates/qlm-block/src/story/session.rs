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
use super::{SentenceTerms, StoryAdmission, StoryError, StoryLimits, StoryState};
use crate::model::Model;
use crate::route::Policy;
use crate::session::{Inspection, Session};
use crate::token_graph::{Appended, ReadPath, TokenGraph};
use qlm_wgraph::linalg::logsumexp;
use qlm_wgraph::{Mode, Provenance};
use std::ops::Deref;

/// In a session's record: something the caller gave that has no identity here.
pub const UNTRACKED: &str = "untracked";

mod index;
mod split;

pub use index::IndexMismatch;
pub use split::StorySplit;

/// The store names [`IndexMismatch::store`] reports.
pub mod index_names {
    pub use super::index::{STORE_COUNTS, STORE_MEMORY, STORE_TERMS};
}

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

    /// The token budget must cover the entire story, including END.
    pub fn on_path(
        model: M,
        policy: Policy,
        limits: StoryLimits,
        path: ReadPath,
    ) -> Result<Self, String> {
        match path {
            ReadPath::Graph { max_tokens } if max_tokens < limits.max_tokens => {
                return Err(format!(
                    "a token graph of {max_tokens} tokens for a story of up to {}",
                    limits.max_tokens
                ));
            }
            _ => {}
        }
        let sentence = Session::on_path(model.clone(), policy.clone(), path)?;
        Self::with_graph(model, policy, limits, sentence, false)
    }

    /// As [`StorySession::new`], writing the story's Token and Sentence nodes and their rows into
    /// the caller's working graph `graph` (a composed session's document graph), whose budgets
    /// must cover them ([`crate::token_graph::budgets`] of `limits.max_tokens`). Refused: a graph
    /// without room for the first sentence, or with a region open. A token the graph refuses is
    /// refused by the story with nothing changed ([`StoryError::Graph`]).
    ///
    /// Rewriting origins or ordering through a retained graph handle does not replay
    /// the story. Reconstruct before reading or appending after such changes.
    /// [`Self::check_indexes`] checks memory admission without repairing them.
    pub fn on_graph(
        model: M,
        policy: Policy,
        limits: StoryLimits,
        graph: qlm_wgraph::SharedGraph,
    ) -> Result<Self, String> {
        let tg = TokenGraph::on(&model, graph, limits.max_tokens).map_err(|e| format!("{e:?}"))?;
        let sentence = Session::on_tokens(model.clone(), policy.clone(), tg)?;
        Self::with_graph(model, policy, limits, sentence, true)
    }

    fn with_graph(
        model: M,
        policy: Policy,
        limits: StoryLimits,
        sentence: Session<M>,
        shared: bool,
    ) -> Result<Self, String> {
        let state = StoryState::new(model.end(), limits);
        let path = sentence.read_path();
        let terms = terms_of(&model, &state);
        Ok(StorySession {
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
        })
    }

    /// The same (empty) story whose readers see only the sentences `admission` admits. Every token
    /// must then be taken with its origin ([`StorySession::push_from`],
    /// [`StorySession::push_unscored_from`]): one without is refused, never assumed observed.
    pub fn with_admission(mut self, admission: StoryAdmission) -> Self {
        assert_eq!(self.state.tokens(), 0, "set before the story begins");
        let (end, limits) = (self.model.end(), self.state.limits());
        self.admitted = Some(AdmittedStory::new(admission, end, limits));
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

    /// Takes `history` as the session's record of scored tokens: a reconstruction keeps the history of the session it
    /// replaces (the scores given then are a record, never re-scored).
    pub(crate) fn set_history(&mut self, history: Vec<Option<f64>>) {
        self.history = history;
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

    fn corrected(&self, mut z: Vec<f64>) -> Vec<f64> {
        match (&self.model.story, &self.terms) {
            (Some(mem), Some(t)) => mem.log_probs(z, t, self.memory_state()),
            _ => {
                crate::cycle::selection::normalise_log(&mut z);
                z
            }
        }
    }

    /// The block's own next-token logits (before the story corrections): the readout of the block state.
    pub fn base_logits(&self) -> Vec<f64> {
        self.sentence.next_logits().0
    }

    /// The readout input at the next position (engine requirement 13): the vector the readout
    /// multiplies to give [`StorySession::base_logits`], i.e. the block state. The story corrections (cache, opening prior) come
    /// after the readout and are not in it.
    pub fn readout_input(&self) -> Vec<f64> {
        self.sentence.next_state()
    }

    /// The next position inspected ([`Session::inspect`]): every read's candidates, scores, route,
    /// retrieved values and contribution.
    pub fn inspect(&self) -> Inspection {
        self.sentence.inspect()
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
        Ok(())
    }

    fn append(&mut self, tok: usize, origin: Option<Mode>) -> Result<Option<Appended>, StoryError> {
        crate::token_graph::token_origin(origin).map_err(StoryError::Unsupported)?;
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
            let node = self
                .sentence
                .append_unscored(tok)
                .expect("checked story token");
            self.record_origin(self.sentence.token_graph(), origin);
            if let Some(a) = &mut self.admitted {
                a.word(tok);
            }
            debug_assert_eq!(
                self.check_indexes(),
                Ok(()),
                "a push left the story's indexes"
            );
            return Ok(node);
        }
        let node = self.sentence.append_end(tok);
        let tg = self.sentence.token_graph();
        self.record_origin(tg, origin);
        let mode = self.mode.replace(Mode::Observed);
        let refold = match (&mut self.admitted, mode) {
            (Some(a), Some(mode)) => a.close(mode, tg),
            _ => true,
        };
        self.sentence.begin_sentence();
        if refold {
            self.terms = terms_of(&self.model, self.memory_state());
        }
        debug_assert_eq!(
            self.check_indexes(),
            Ok(()),
            "a push left the story's indexes"
        );
        Ok(node)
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
        if let Some(node) = self.append(tok, origin)? {
            node.without_text();
        }
        self.history.push(Some(lp));
        Ok(lp)
    }

    /// Append a token without scoring it (a prompt).
    pub fn push_unscored(&mut self, tok: usize) -> Result<(), StoryError> {
        if let Some(node) = self.append_unscored(tok, None)? {
            node.without_text();
        }
        Ok(())
    }

    /// [`StorySession::push_unscored`] of a token `origin` produced.
    pub fn push_unscored_from(&mut self, tok: usize, origin: Mode) -> Result<(), StoryError> {
        if let Some(node) = self.append_unscored(tok, Some(origin))? {
            node.without_text();
        }
        Ok(())
    }

    pub(crate) fn append_unscored(
        &mut self,
        tok: usize,
        origin: Option<Mode>,
    ) -> Result<Option<Appended>, StoryError> {
        let node = self.append(tok, origin)?;
        self.history.push(None);
        Ok(node)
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
        self.sentence = Session::on_path(self.model.clone(), self.policy.clone(), self.path)
            .expect("accepted at the start");
        self.terms = terms_of(&self.model, self.memory_state());
        self.history.clear();
        Ok(())
    }
}

/// Every token's log-probability (nats) in a story of sentences (each ending in END), by the
/// full path: each sentence run whole, corrected from the story state before each token.
pub fn score_story(
    m: &Model,
    story: &[Vec<usize>],
    policy: &Policy,
    limits: StoryLimits,
) -> Result<Vec<f64>, StoryError> {
    let mut st = StoryState::new(m.end(), limits);
    let mut out = Vec::new();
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
        let pv = m.run(s, policy);
        let v1 = m.v1();
        for (t, &y) in s.iter().enumerate() {
            let z = pv.z[t * v1..(t + 1) * v1].to_vec();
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
