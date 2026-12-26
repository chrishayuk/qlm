//! The one construction path ([`Recipe::assemble`]), the replay of a session's committed transitions on a new
//! session built by it, the check of the result against the live session's authoritative state, and its adoption.

use super::authority::{node_is_authoritative, AUTHORITATIVE_TYPES};
use super::identity::{KeyMap, LogicalKey};
use super::{request_of, LoggedEdit, ReadKind, ReconstructError, Transition};
use crate::compose::graph_edit::{GraphEdit, NODE_MARK};
use crate::compose::numeric::ReadPolicy;
use crate::compose::numeric_step::NumericStep;
use crate::compose::session::Sources;
use crate::compose::steps::PlacedStep;
use crate::compose::{ComposedSession, Document, SpellStep};
use crate::exact::ExactMemory;
use crate::model::Model;
use crate::model_library::ModelLibrary;
use crate::route::Policy;
use crate::story::{StoryAdmission, StoryLimits, StorySession};
use crate::token_graph;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, StateBudgets};
use std::ops::Deref;
use std::sync::Arc;

/// How a composition builds a session over a model ([`crate::compose::Composition::session`]): the first
/// session and every reconstruction of it are made by [`Recipe::assemble`] from the same recipe. It keeps the read
/// policy as it was at construction (a fork), so a reconstruction starts from the policy's initial state.
pub struct Recipe<M: Deref<Target = Model> + Clone> {
    pub(crate) model: M,
    pub(crate) policy: Policy,
    pub(crate) max_tokens: usize,
    pub(crate) budgets: StateBudgets,
    pub(crate) lexicon: crate::lexical::Lexicon,
    pub(crate) form_limits: crate::lexical::FormLimits,
    pub(crate) capabilities: Option<Arc<ModelLibrary>>,
    pub(crate) exact: Option<Arc<ExactMemory>>,
    pub(crate) stages: Vec<PlacedStep>,
    pub(crate) complete: Vec<PlacedStep>,
    pub(crate) spell: Option<Arc<SpellStep>>,
    /// The numeric read, with its policy's initial state.
    pub(crate) numeric: Option<(Arc<NumericStep>, Box<dyn ReadPolicy>)>,
    pub(crate) sources: Sources,
    /// The story's admission policy (stateless configuration), when the session was given one after construction
    /// ([`ComposedSession::with_admission`]): part of how every reconstruction is made.
    pub(crate) admission: std::cell::RefCell<Option<StoryAdmission>>,
}

impl<M: Deref<Target = Model> + Clone> Recipe<M> {
    /// A session as the recipe makes it, with the numeric read's policy `policy` (its own step's state is new).
    pub(crate) fn assemble(
        self: &std::rc::Rc<Self>,
        numeric: Option<(Arc<NumericStep>, Box<dyn ReadPolicy>)>,
    ) -> Result<ComposedSession<M>, String> {
        let graph = token_graph::model_graph(&self.model, self.budgets);
        // the relations the stages declare enter the type table here, before anything is written: a session and
        // every reconstruction of it intern them in the same order
        for s in &self.stages {
            if let super::super::steps::StepOperator::Slots(step) = &s.op {
                crate::slots::versions::declare_in(
                    &mut qlm_wgraph::TypedWrite::direct(&mut graph.borrow_mut()),
                    &[step.declared()],
                )
                .map_err(|e| format!("slot declaration: {e:?}"))?;
            }
        }
        if let Some(l) = &self.capabilities {
            l.write_nodes(&mut graph.borrow_mut())?;
        }
        let limits = StoryLimits {
            max_tokens: self.max_tokens,
        };
        let base = StorySession::on_graph_with(
            self.model.clone(),
            self.policy.clone(),
            limits,
            graph.clone(),
            self.exact.clone(),
        )?;
        let doc = Document::with_token_nodes(graph);
        let s = ComposedSession::with_order(
            base,
            self.stages.clone(),
            self.spell.clone(),
            self.max_tokens,
            doc,
            self.clone(),
        )?;
        let s = match numeric {
            Some((step, p)) => s.with_numeric(step, p)?,
            None => s,
        };
        let admission = self.admission.borrow().clone();
        let s = match admission {
            Some(a) => s.with_admission(a).map_err(|e| e.to_string())?,
            None => s,
        };
        Ok(s.with_complete(self.complete.clone())?
            .with_sources(self.sources.clone()))
    }

    /// The numeric read for a reconstruction: the immutable step and the policy's initial state.
    fn numeric_again(&self) -> Option<(Arc<NumericStep>, Box<dyn ReadPolicy>)> {
        self.numeric
            .as_ref()
            .map(|(step, initial)| (step.clone(), initial.initial()))
    }
}

/// One transition a replay runs: a committed one, or the pending one after them.
enum Step<'a> {
    Committed(&'a Transition),
    Pending(&'a Pending),
}

impl Step<'_> {
    // TokenSet may change the pushed word, but never the occurrence or its origin.
    fn check_alignment(&self, at: usize, actual: &Transition) -> Result<(), ReconstructError> {
        let aligned = match (self, actual) {
            (Step::Pending(_), Transition::Intervention { .. }) => true,
            (
                Step::Committed(Transition::Push { origin, token, .. }),
                Transition::Push {
                    origin: replay_origin,
                    token: replay_token,
                    ..
                },
            ) => origin == replay_origin && token == replay_token,
            (Step::Committed(expected), actual) => *expected == actual,
            _ => false,
        };
        if !aligned {
            return Err(ReconstructError::Replay {
                at,
                message: "transition kind or anchor changed during reconstruction".into(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "alignment_tests.rs"]
mod alignment_tests;

/// A transition still to be committed with the replay: a Token edit (logged, its word folded into its push).
pub(crate) struct Pending {
    pub edit: LoggedEdit,
    pub record: GraphEdit,
}

impl<M: Deref<Target = Model> + Clone> ComposedSession<M> {
    /// The Token words the replay pushes, from the log alone (never the live graph, so a word written outside the
    /// logged route is not taken as the session's): each Token pushed from a word holds that push's id, then the
    /// word of every committed Token edit of it in order, then `pending`'s. A Token not pushed from a word (a spelled
    /// word's) has none: the replay spells it.
    fn logged_words(&self, end: usize, pending: Option<&Pending>) -> Vec<Option<u32>> {
        let mut words: Vec<Option<u32>> = Vec::new();
        let mut set = |token: usize, word: u32| {
            if words.len() <= token {
                words.resize(token + 1, None);
            }
            words[token] = Some(word);
        };
        for c in &self.log[..end] {
            match &c.transition {
                &Transition::Push {
                    id, token: Some(k), ..
                } => set(k, id),
                Transition::Intervention {
                    edit: LoggedEdit::TokenSet { token, word, .. },
                    ..
                } => set(*token, *word),
                _ => {}
            }
        }
        if let Some(Pending {
            edit: LoggedEdit::TokenSet { token, word, .. },
            ..
        }) = pending
        {
            set(*token, *word);
        }
        words
    }

    /// The words the reconstruction must hold: every Token's word on the live graph, and `pending`'s (what the
    /// adoption check compares the replay's Tokens with: a live word the log does not give is refused there).
    fn expected_words(&self, pending: Option<&Pending>) -> Vec<u32> {
        let g = self.document().graph();
        let mut words: Vec<u32> = (g.token_nodes().iter())
            .map(|&n| g.token(n).unwrap_or_default() as u32)
            .collect();
        if let Some(Pending {
            edit: LoggedEdit::TokenSet { token, word, .. },
            ..
        }) = pending
        {
            words[*token] = *word;
        }
        words
    }

    /// The session the committed transitions (then `pending`) make when run from construction through the public
    /// read, push and edit path. The live session is only read.
    pub(crate) fn replay(
        &self,
        pending: Option<&Pending>,
    ) -> Result<ComposedSession<M>, ReconstructError> {
        self.replay_prefix(self.log.len(), pending)
    }

    /// Historical evidence uses exactly the same replay as adoption. Bound *both* passes
    /// by the same transition because token edits are folded into earlier pushes.
    pub(in crate::compose) fn replay_prefix(
        &self,
        end: usize,
        pending: Option<&Pending>,
    ) -> Result<Self, ReconstructError> {
        #[cfg(feature = "reconstruct-fault")]
        self.replays.set(self.replays.get() + 1);
        let recipe = self.recipe.clone();
        let numeric = recipe.numeric_again();
        let mut side = recipe
            .assemble(numeric)
            .map_err(|message| ReconstructError::Replay { at: 0, message })?;

        // A failed side reconstruction is discarded as a whole. Do not run
        // another rollback recursively while evaluating its transitions.
        side.depth = 1;
        let words = self.logged_words(end, pending);
        let live = KeyMap::of(&self.document().graph(), &self.log);
        let total = end + usize::from(pending.is_some());
        // the committed transitions, then the pending one
        let steps = (self.log[..end]
            .iter()
            .map(|c| Step::Committed(&c.transition)))
        .chain(pending.map(Step::Pending));
        for (at, step) in steps.enumerate() {
            side = side.with_allowance(
                self.log[..end]
                    .get(at)
                    .map_or(self.allowance(), |c| c.allowance),
            );
            self.inject(at)?;
            let rep = |message: String| ReconstructError::Replay { at, message };
            match step {
                Step::Committed(Transition::Read(k)) => match k {
                    ReadKind::Next => side.next_log_probs().map(drop),
                    ReadKind::Base => side.base_log_probs().map(drop),
                    ReadKind::Row(name) => side.position_row(name).map(drop),
                    &ReadKind::WordStart { refused } => match side.word_start_read() {
                        Ok(_) if !refused => Ok(()),
                        Err(_) if refused => Ok(()),
                        Ok(_) => {
                            Err("the word start's read was refused, and is not on replay".into())
                        }
                        Err(e) => Err(format!(
                            "the word start's read was made, and refused on replay: {e}"
                        )),
                    },
                }
                .map_err(rep)?,
                Step::Committed(&Transition::Push { id, origin, token }) => {
                    // a Token pushed from a word has its word in the log (its push sets it): never a fallback
                    let id = match token {
                        None => id,
                        Some(k) => words.get(k).copied().flatten().ok_or_else(|| {
                            rep(format!("the pushed Token {k} has no word in the log"))
                        })?,
                    };
                    match origin {
                        None => side.push_unscored(id),
                        Some(m) => side.push_unscored_from(id, m),
                    }
                    .map_err(rep)?
                }
                Step::Committed(Transition::Intervention { edit, record }) => {
                    side.reapply(at, edit, &self.graph_edits[*record], &live)?
                }
                Step::Committed(&Transition::DeriveEvery(every)) => side.set_derive_every(every),
                Step::Pending(p) => side.reapply(at, &p.edit, &p.record, &live)?,
            }
            // A word edit may introduce or suppress a productive WordStart.
            // Check while aligned, before any subsequent record is replayed.
            let Some(entry) = side.log.get(at).filter(|_| side.log.len() == at + 1) else {
                return Err(rep("transition count changed during reconstruction".into()));
            };
            step.check_alignment(at, &entry.transition)?;
        }
        side.depth = 0;
        side = side.with_allowance(self.allowance());
        self.inject(total)?;
        // history is never rewritten: the log keeps the transitions as they were committed (a push's original
        // word), with the node ids the replay gave them
        for (s, l) in side.log[..end].iter_mut().zip(&self.log[..end]) {
            s.transition = l.transition.clone();
        }
        Ok(side)
    }

    /// Re-applies the intervention committed at `at` (logged as `edit`, recorded as `record`) to this replay, through
    /// the edit route. A Token edit is logged and marked only (its word was pushed). The target must exist and hold
    /// what it held when the intervention was made.
    fn reapply(
        &mut self,
        at: usize,
        edit: &LoggedEdit,
        record: &GraphEdit,
        live: &KeyMap,
    ) -> Result<(), ReconstructError> {
        let here = KeyMap::of(&self.document().graph(), &self.log);
        let resolve = |k: &LogicalKey| match live.same_anchor(&here, k) {
            true => here.node(k),
            false => None,
        };
        if let LoggedEdit::TokenSet { token, .. } = edit {
            let node = (here.node(&LogicalKey::Token(*token))).ok_or_else(|| {
                ReconstructError::TargetGone {
                    at,
                    key: LogicalKey::Token(*token).to_string(),
                }
            })?;
            let record = match record {
                &GraphEdit::TokenSet { old, new, .. } => GraphEdit::TokenSet { node, old, new },
                other => other.clone(),
            };
            return self.log_token_edit(edit.clone(), record).map_err(|e| {
                ReconstructError::Replay {
                    at,
                    message: e.to_string(),
                }
            });
        }
        let req = request_of(edit, &resolve).map_err(|k| match live.same_anchor(&here, &k) {
            true => ReconstructError::TargetGone {
                at,
                key: k.to_string(),
            },
            false => ReconstructError::AmbiguousIdentity { key: k.to_string() },
        })?;
        let changed = |key: String| ReconstructError::TargetChanged { at, key };
        let Some(req) = req else {
            return Ok(());
        };
        if let LoggedEdit::SlotSet { at: tick, .. } = edit {
            let now = crate::compose::slot_edit::clock(&self.document().graph())
                .map_err(|e| changed(format!("the slot memory's clock: {e}")))?;
            if now != *tick {
                return Err(changed(format!(
                    "the slot memory's clock ({now}, was {tick})"
                )));
            }
        }
        self.apply_graph_edit(req)
            .map_err(|e| changed(e.to_string()))?;
        let again = (self.graph_edits.last()).ok_or_else(|| changed(format!("{edit:?}")))?;
        let same_key = |was: Option<NodeId>, now: Option<NodeId>| match (was, now) {
            (Some(w), Some(n)) => live.key(w).is_some_and(|k| here.key(n) == Some(k)),
            (w, n) => w.is_none() && n.is_none(),
        };
        if !same_outcome(again, record, &same_key) {
            return Err(changed(format!("{edit:?}")));
        }
        Ok(())
    }
}

impl<M: Deref<Target = Model> + Clone> ComposedSession<M> {
    /// Checks that `side`, this session's reconstruction with `pending`, keeps its authoritative state
    /// ([`check_adoption`]).
    pub(crate) fn check_reconstruction(
        &self,
        side: &Self,
        pending: Option<&Pending>,
    ) -> Result<(), ReconstructError> {
        let words = self.expected_words(pending);
        let (lg, sg) = (self.document().graph(), side.document().graph());
        let (lk, sk) = (KeyMap::of(&lg, &self.log), KeyMap::of(&sg, &side.log));
        check_adoption((&lg, &lk), (&sg, &sk), &words)
    }

    /// Whether this session is its own reconstruction: its committed transitions run again from construction give
    /// the same graph (every node, row and edge, bit for bit, at the same ids) and the same story stores. The check
    /// that the incremental machinery is a faithful cache of the graph and the log; `Err`: the reconstruction itself
    /// refused.
    pub fn replay_difference(&self) -> Result<Option<ReplayDifference>, ReconstructError> {
        let side = self.replay(None)?;
        let (lg, sg) = (self.document().graph(), side.document().graph());
        if let Some(d) = lg.first_difference(&sg, &|_| false) {
            return Ok(Some(ReplayDifference::Graph(d)));
        }
        // the type table itself, in order: a version's relation is an interned type id (C2), so the same graph
        // under another table would name other relations
        let names = |g: &Graph| {
            (0..g.types.len())
                .map(|t| g.types.name(t as _).to_string())
                .collect::<Vec<_>>()
        };
        if names(&lg) != names(&sg) {
            let d = qlm_wgraph::GraphDifference::Structure("type tables");
            return Ok(Some(ReplayDifference::Graph(d)));
        }
        Ok((self.base().first_store_difference(side.base())).map(ReplayDifference::Store))
    }
}

/// Where a session differs from its own reconstruction ([`ComposedSession::replay_difference`]).
#[derive(Clone, Debug, PartialEq)]
pub enum ReplayDifference {
    Graph(qlm_wgraph::GraphDifference),
    Store(crate::story::IndexMismatch),
}

impl std::fmt::Display for ReplayDifference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReplayDifference::Graph(d) => write!(f, "the graph: {d}"),
            ReplayDifference::Store(s) => write!(f, "the story's {}: {s}", s.store()),
        }
    }
}

/// Whether two records of one intervention found the same state (their old values), whatever node ids they name:
/// a re-point's earlier identification by the logical key of the Result it named (`same_key`: replayed, original).
fn same_outcome(
    a: &GraphEdit,
    b: &GraphEdit,
    same_key: &dyn Fn(Option<NodeId>, Option<NodeId>) -> bool,
) -> bool {
    use GraphEdit as E;
    match (a, b) {
        (E::MentionValue { old: x, new: y, .. }, E::MentionValue { old: p, new: q, .. }) => {
            x == p && y == q
        }
        (E::Repoint { from: x, .. }, E::Repoint { from: p, .. }) => same_key(*p, *x),
        (E::SlotSet { old: x, new: y, .. }, E::SlotSet { old: p, new: q, .. }) => x == p && y == q,
        (
            E::SlotMove {
                value: x,
                replaced: y,
                ..
            },
            E::SlotMove {
                value: p,
                replaced: q,
                ..
            },
        ) => x == p && y == q,
        (E::SlotClear { old: x, .. }, E::SlotClear { old: p, .. }) => x == p,
        // the same two Tokens, by key: the edge itself carries nothing else
        (
            E::OccurrenceLinks {
                distance: d,
                changes: x,
            },
            E::OccurrenceLinks {
                distance: e,
                changes: y,
            },
        ) => {
            d == e
                && x.len() == y.len()
                && x.iter().zip(y).all(|(a, b)| {
                    same_key(Some(b.source), Some(a.source))
                        && same_key(b.old, a.old)
                        && same_key(b.new, a.new)
                })
        }
        (
            E::FormLink {
                token: x,
                attached: a,
            },
            E::FormLink {
                token: y,
                attached: b,
            },
        ) => a == b && same_key(Some(*y), Some(*x)),
        (
            E::Holders {
                mention: x,
                old: a,
                holders: s,
            },
            E::Holders {
                mention: y,
                old: b,
                holders: t,
            },
        ) => {
            same_key(Some(*y), Some(*x))
                && a.len() == b.len()
                && a.iter().zip(b).all(|(&p, &q)| same_key(Some(q), Some(p)))
                && s.len() == t.len()
                && s.iter().zip(t).all(|(l, r)| {
                    l.asserted_word() == r.asserted_word()
                        && same_key(Some(*r.token()), Some(*l.token()))
                })
        }
        (E::ControlEdge { from: x, to: y }, E::ControlEdge { from: p, to: q }) => {
            same_key(Some(*p), Some(*x)) && same_key(Some(*q), Some(*y))
        }
        (E::Selects { token: x, to: a }, E::Selects { token: y, to: b }) => {
            same_key(Some(*y), Some(*x))
                && a.len() == b.len()
                && (a.iter().zip(b))
                    .all(|(p, q)| p.1.to_bits() == q.1.to_bits() && same_key(Some(q.0), Some(p.0)))
        }
        _ => false,
    }
}

/// Checks that `side` keeps `live`'s authoritative state: every authoritative node of either maps to one of the
/// other by key (not by node id: an id of an earlier epoch resolves through [`super::Epochs`]), with the same kind,
/// provenance, word (`words`: the live words with the change), authoritative attributes and authoritative edges (by
/// their targets' keys). A key more than one node has on either side is ambiguous, never paired by position.
pub(crate) fn check_adoption(
    live: (&Graph, &KeyMap),
    side: (&Graph, &KeyMap),
    words: &[u32],
) -> Result<(), ReconstructError> {
    let ((lg, lk), (sg, sk)) = (live, side);
    if lg.token_nodes().len() != sg.token_nodes().len() {
        return Err(ReconstructError::AuthoritativeStateDiffers {
            key: "the Token nodes".into(),
            what: "their number",
        });
    }
    let differs = |k: &LogicalKey, what| ReconstructError::AuthoritativeStateDiffers {
        key: k.to_string(),
        what,
    };
    fn auth(g: &Graph) -> impl Iterator<Item = NodeId> + '_ {
        (0..g.len()).filter(move |&n| node_is_authoritative(g, n))
    }
    for n in auth(lg) {
        let k = lk.key(n).ok_or(ReconstructError::Unkeyed { node: n })?;
        if !lk.same_anchor(sk, k) || sk.is_ambiguous(k) {
            return Err(ReconstructError::AmbiguousIdentity { key: k.to_string() });
        }
        // compared by logical key: the node may take another id (an earlier epoch's id resolves: Epochs)
        let m = sk
            .node(k)
            .ok_or_else(|| differs(k, "missing after the change"))?;
        if !node_is_authoritative(sg, m) || lg.kind(n) != sg.kind(m) {
            return Err(differs(k, "kind or commitment"));
        }
        if lg.provenance(n) != sg.provenance(m) {
            return Err(differs(k, "provenance"));
        }
        if let LogicalKey::Token(i) = k {
            if sg.token(m).map(|t| t as u32) != Some(words[*i]) {
                return Err(differs(k, "word"));
            }
        }
        let attr =
            |g: &Graph, x: NodeId, t: &str| g.types.get(t).and_then(|id| g.attr(x, id)).cloned();
        for t in AUTHORITATIVE_TYPES.iter().filter(|t| **t != NODE_MARK) {
            if attr(lg, n, t) != attr(sg, m, t) {
                return Err(differs(k, t));
            }
        }
        let edges = |g: &Graph, keys: &KeyMap, x: NodeId| {
            let mut v: Vec<(String, Option<LogicalKey>, u64)> = (g.out_edges(x).iter())
                // an authoritative relation joins authoritative nodes: one into a derived node (a slot version a
                // read depended on) is rebuilt with that node
                .filter(|e| {
                    AUTHORITATIVE_TYPES.contains(&g.types.name(e.rel))
                        && node_is_authoritative(g, e.dst)
                })
                .map(|e| {
                    (
                        g.types.name(e.rel).to_string(),
                        keys.key(e.dst).cloned(),
                        e.weight.to_bits(),
                    )
                })
                .collect();
            v.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
            v
        };
        if edges(lg, lk, n) != edges(sg, sk, m) {
            return Err(differs(k, "an authoritative relation"));
        }
    }
    // no authoritative node the live session does not have
    for m in auth(sg) {
        let k = sk.key(m).ok_or(ReconstructError::Unkeyed { node: m })?;
        if lk.node(k).is_none_or(|n| !node_is_authoritative(lg, n)) {
            return Err(differs(k, "new after the change"));
        }
    }
    Ok(())
}
