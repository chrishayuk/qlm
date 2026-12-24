//! The one generic graph-edit entry point, [`ComposedSession::apply_graph_edit`]: a typed request
//! ([`GraphEditRequest`]) applied through the session's logged edit route ([`super::graph_edit`]: checked whole before
//! anything is written, logged under the record's interventions with Mode::Intervention provenance, the edited node
//! marked, the session's caches at the position dropped), refused with a typed [`GraphEditError`] that leaves the
//! graph, the caches and the edit log as they were.
//!
//! Every graph edit is a request of this entry point: a Token's word ([`GraphEditRequest::TokenSet`]), a mention's
//! value or identity ([`GraphEditRequest::MentionValue`], [`GraphEditRequest::MentionRepoint`]: [`super::graph_edit`])
//! and a slot of the slot memory ([`GraphEditRequest::SlotSet`], [`GraphEditRequest::SlotMove`],
//! [`GraphEditRequest::SlotClear`]: [`super::slot_edit`]), and the control edge ([`GraphEditRequest::ControlEdge`]: [`super::control_edit`]), a
//! relation no read addresses. Each family's refusals are typed variants of
//! [`GraphEditError`] (the Token edit's own, [`GraphEditError::Mention`], [`GraphEditError::Slot`]), and the route's
//! own refusals, whatever the edit, are [`GraphEditError::Route`].
//!
//! A Token edit changes authoritative state: the Token's word. It is answered by reconstruction
//! ([`super::reconstruct`]): the session's committed transitions are run again on a new session with the edited word
//! folded into the push that made its Token, and the result is checked against the live session's authoritative state
//! and swapped in whole, or refused ([`GraphEditError::Reconstruct`]) with the live session unchanged. Everything
//! derived from the word downstream (the story's stores, the slot memory, the copy read's rows, the numeric read's
//! state, every cache) is then what a session given the edited text from the start derives. The live graph is never
//! edited in place: there is no other way a Token's word changes.
//!
//! The mention and slot edits are applied to the live graph through the edit route and committed to the session's
//! log by logical key ([`super::reconstruct::LoggedEdit`]), at the push they were made at, so a later reconstruction
//! re-applies them in order.
use super::control_edit::{add_control_edge, ControlEditError};
use super::edit_route::EditRouteError;
use super::form_edit::{link_form, FormEditError};
use super::graph_edit::{
    repoint_charged, set_value_charged, token_held, GraphEdit, MentionEditError, OpenRead,
};
use super::numeric_step::MentionTypes;
use super::reconstruct::{
    Epoch, EpochError, KeyMap, LoggedEdit, LogicalKey, ReconstructError, Transition,
};
use super::slot_edit::{clear_slot, move_slot, set_slot, SlotEditError};
use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;

/// Work inside a mention re-point, reported even after refusal. Writer
/// dependency visits are included in admitted_reads. Inverse mutations
/// are separate. Neither changes committed costs on failure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RepointWork {
    /// Successful node reservations for the entire edit, including wake and
    /// writer dependency visits. Adding `writer.nodes_read` would count them twice.
    pub admitted_reads: u64,
    /// Writer dependency visits and peak scratch including prior undo.
    pub writer: crate::cycle::Physical,
    /// Reversible changes to the live graph. Excludes later log marking.
    pub writes: qlm_wgraph::WriteWork,
}

/// A graph edit, as a caller asks for it.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphEditRequest {
    /// Token node `node`, of a completed sentence, takes word `token` (a word of the base vocabulary).
    TokenSet { node: NodeId, token: u32 },
    /// Mention `mention` takes value `value` (a number) ([`super::graph_edit::set_mention_value`]).
    MentionValue { mention: NodeId, value: Value },
    /// Mention `mention` is identified with `to` alone ([`super::graph_edit::repoint`]): a quantity mention with an earlier held Result,
    /// a slot mention (a Token identified with Entities) with an Entity.
    MentionRepoint { mention: NodeId, to: NodeId },
    /// Slot `class` of entity `key` is set to the word `value`, at the memory's clock ([`set_slot`]).
    SlotSet { key: u32, class: u32, value: u32 },
    /// The value in slot `class` of entity `key` moves to the same slot of entity `to_key`, keeping its write time
    /// ([`move_slot`]).
    SlotMove { key: u32, class: u32, to_key: u32 },
    /// Slot `class` of entity `key` is emptied ([`clear_slot`]).
    SlotClear { key: u32, class: u32 },
    /// Replace the joint supplied holder list in order. Empty removes all holder edges.
    Holders {
        mention: NodeId,
        holders: Vec<super::holder_edit::HolderRef>,
    },
    /// The control edge `from --control.unused--> to` between two Token nodes, a relation no read addresses
    /// ([`add_control_edge`]): the control arm of a graph-dependence comparison.
    ControlEdge { from: NodeId, to: NodeId },
    /// The selects edges of Token `token` replaced by `to` (Clause, weight) ([`set_selects`]).
    Selects {
        token: NodeId,
        to: Vec<(NodeId, f64)>,
    },
    /// Token `token` loses its word identity (`attached` false) or gets back the one it lost ([`link_form`]).
    FormLink { token: NodeId, attached: bool },
    OccurrenceLinks {
        distance: usize,
        changes: Vec<crate::occurrence::Change<NodeId>>,
    },
}

/// Why a graph edit was refused. Nothing was changed.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphEditError {
    /// Cancelled before committing a transition.
    Cancelled,
    /// The node is not a Token node.
    NotAToken(NodeId),
    /// The Token is in the open sentence (a Token edit is of a completed sentence only).
    OpenSentence {
        node: NodeId,
    },
    /// END on either side: it closes a sentence, so the edit would change the sentence structure.
    End,
    /// The open vocabulary's stand-in for a spelled word, on either side (the word's spelling is document state the
    /// edit would leave behind).
    SpelledWord {
        token: u32,
    },
    /// A token outside the base vocabulary.
    OutsideVocabulary {
        token: u32,
    },
    /// The Token mentions a quantity (its value is the mention's: edit the mention instead).
    MentionsQuantity {
        node: NodeId,
    },
    /// An open read holds every Token: an active offer, or the read of the current word start (as a mention edit's
    /// [`super::graph_edit::HeldByOpenRead`]). The same edit is accepted once no read holds it.
    Held {
        node: NodeId,
        by: OpenRead,
    },
    /// A region is open on the graph.
    RegionOpen,
    /// The session has no token graph (a Token edit needs one).
    NoTokenGraph,
    /// The reconstruction that answers a Token edit refused (nothing was changed).
    Reconstruct(ReconstructError),
    /// A node id of an earlier reconstruction epoch that no longer names a node: the node it named then is derived
    /// (rebuilt, not carried). An authoritative node's id of an earlier epoch resolves to the same node
    /// ([`super::reconstruct::Epochs`]).
    StaleNodeId {
        node: NodeId,
        epoch: Epoch,
    },
    /// A request stamped with an epoch the session has not reached.
    UnknownEpoch {
        epoch: Epoch,
    },
    /// A bare node id (no epoch) once the session has adopted a reconstruction (`epoch`, the current one): it could
    /// name whatever node holds that number now, so it is refused rather than read as current. A bare id is read
    /// only in epoch 0.
    UnstampedId {
        node: NodeId,
        epoch: Epoch,
    },
    /// An applied edit names a node that has no logical key (the edit cannot be committed by key).
    Unkeyed {
        node: NodeId,
    },
    /// A mention edit's refusal ([`GraphEditRequest::MentionValue`], [`GraphEditRequest::MentionRepoint`]).
    Mention(MentionEditError),
    /// A slot edit's refusal ([`GraphEditRequest::SlotSet`], [`GraphEditRequest::SlotMove`],
    /// [`GraphEditRequest::SlotClear`]).
    Slot(SlotEditError),
    Occurrence(crate::occurrence::Refusal),

    /// Invalid supplied quantity holder or refused atomic write.
    Holder(super::holder_edit::HolderError),
    /// A control edge was refused.
    Control(ControlEditError),
    /// A selects edit's refusal ([`GraphEditRequest::Selects`]).
    Selects(super::selects_edit::SelectsEditError),
    /// An identity edit's refusal ([`GraphEditRequest::FormLink`]).
    Form(FormEditError),
    /// The edit route's own refusal, whatever the edit (after a failed push, during a push or a read, a graph without
    /// budgets; or an applied edit that could not be marked).
    Route(EditRouteError),
}

impl From<EditRouteError> for GraphEditError {
    fn from(e: EditRouteError) -> Self {
        GraphEditError::Route(e)
    }
}

impl std::fmt::Display for GraphEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GraphEditError::Cancelled => f.write_str("graph edit cancelled"),
            GraphEditError::NotAToken(n) => write!(f, "node {n} is not a Token node"),
            GraphEditError::OpenSentence { node } => write!(
                f,
                "Token {node} is in the open sentence: only a completed sentence's Tokens are edited"
            ),
            GraphEditError::End => {
                f.write_str("END closes a sentence: a Token edit cannot write or replace it")
            }
            GraphEditError::SpelledWord { token } => write!(
                f,
                "token {token} stands for a spelled word: its spelling is not a Token edit's"
            ),
            GraphEditError::OutsideVocabulary { token } => {
                write!(f, "token {token} is not a word of the base vocabulary")
            }
            GraphEditError::MentionsQuantity { node } => write!(
                f,
                "Token {node} mentions a quantity: edit the mention's value instead"
            ),
            GraphEditError::Held { node, by } => write!(
                f,
                "Token {node} is {}: {by:?}; edit it once no read is open",
                super::graph_edit::HELD_BY_OPEN_READ
            ),
            GraphEditError::RegionOpen => f.write_str("a Token edit while a region is open"),
            GraphEditError::NoTokenGraph => f.write_str("a Token edit needs the token graph"),
            GraphEditError::Reconstruct(e) => write!(f, "the Token edit's reconstruction refused: {e}"),
            GraphEditError::StaleNodeId { node, epoch } => write!(
                f,
                "node id {node} of {epoch} names a derived node (rebuilt, not carried): take it again"
            ),
            GraphEditError::UnstampedId { node, epoch } => write!(
                f,
                "node id {node} has no epoch, and the session is at {epoch}: take the id again (stamped)"
            ),
            GraphEditError::UnknownEpoch { epoch } => {
                write!(f, "the session has not reached {epoch}")
            }
            GraphEditError::Unkeyed { node } => {
                write!(f, "node {node} has no logical key: the edit cannot be committed")
            }
            GraphEditError::Mention(e) => e.fmt(f),
            GraphEditError::Slot(e) => e.fmt(f),
            GraphEditError::Occurrence(e) => write!(f, "occurrence edit {e:?}"),
            GraphEditError::Holder(e)=> write!(f,"quantity holders {e:?}"),
            GraphEditError::Control(e) => e.fmt(f),
            GraphEditError::Selects(e) => e.fmt(f),
            GraphEditError::Form(e) => e.fmt(f),
            GraphEditError::Route(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for GraphEditError {}

/// What a Token edit is checked against: the end token, the open vocabulary's stand-in for a spelled word (none
/// without one), and the open sentence's node (Tokens after it are the open sentence's).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TokenBounds {
    pub(crate) end: u32,
    pub(crate) spelled: Option<u32>,
    pub(crate) open_from: NodeId,
}

impl TokenBounds {
    /// `token` as a word a Token edit may write or replace.
    fn word(&self, token: u32) -> Result<(), GraphEditError> {
        if token == self.end {
            return Err(GraphEditError::End);
        }
        if token > self.end {
            return Err(GraphEditError::OutsideVocabulary { token });
        }
        if Some(token) == self.spelled {
            return Err(GraphEditError::SpelledWord { token });
        }
        Ok(())
    }
}

/// Token node `node` may take word `token`: its old word, or why not. Checked on the graph as it stands; nothing is
/// written (the edit is a reconstruction).
fn token_set_checked(
    g: &Graph,
    bounds: TokenBounds,
    node: NodeId,
    token: u32,
) -> Result<u32, GraphEditError> {
    bounds.word(token)?;
    let is_token = g.token_nodes().binary_search(&node).is_ok();
    let old = (g.token(node).filter(|_| is_token)).ok_or(GraphEditError::NotAToken(node))?;
    let old = u32::try_from(old).map_err(|_| GraphEditError::NotAToken(node))?;
    bounds.word(old)?;
    if node >= bounds.open_from {
        return Err(GraphEditError::OpenSentence { node });
    }
    if let Some(m) = MentionTypes::lookup(g) {
        if g.out_edges(node).iter().any(|e| e.rel == m.mentions) {
            return Err(GraphEditError::MentionsQuantity { node });
        }
    }
    if g.open_regions() > 0 {
        return Err(GraphEditError::RegionOpen);
    }
    if let Some(by) = token_held(g) {
        return Err(GraphEditError::Held { node, by });
    }
    Ok(old)
}

/// Refuses, before it is applied, a mention edit naming a node of the graph (of `len` nodes) that has no logical key:
/// its record could not be committed to the log. A node not on the graph is left to the edit's own refusal.
fn keyed(
    mut found: impl FnMut(NodeId) -> bool,
    edit: &GraphEditRequest,
    len: usize,
) -> Result<(), GraphEditError> {
    if let GraphEditRequest::OccurrenceLinks { changes, .. } = edit {
        for &node in changes.iter().flat_map(|c| c.nodes()) {
            if node < len && !found(node) {
                return Err(GraphEditError::Unkeyed { node });
            }
        }
    }
    let nodes: &[NodeId] = match edit {
        GraphEditRequest::MentionValue { mention, .. } => &[*mention],
        GraphEditRequest::MentionRepoint { mention, to } => &[*mention, *to],
        GraphEditRequest::Holders { mention, holders } => {
            for h in holders {
                let node = *h.token();
                if node < len && !found(node) {
                    return Err(GraphEditError::Unkeyed { node });
                }
            }
            &[*mention]
        }
        GraphEditRequest::ControlEdge { from, to } => &[*from, *to],
        GraphEditRequest::FormLink { token, .. } => &[*token],
        GraphEditRequest::Selects { token, to } => {
            let all = std::iter::once(*token).chain(to.iter().map(|t| t.0));
            if let Some(node) = all.into_iter().find(|&n| n < len && !found(n)) {
                return Err(GraphEditError::Unkeyed { node });
            }
            &[]
        }
        _ => &[],
    };
    match nodes.iter().find(|&&n| n < len && !found(n)) {
        Some(&node) => Err(GraphEditError::Unkeyed { node }),
        None => Ok(()),
    }
}

/// An applied edit's record as a logged intervention, by the logical keys of the nodes it names (`keys`); a slot
/// set's write time is `at`.
fn logged(
    record: &GraphEdit,
    keys: &std::collections::BTreeMap<NodeId, LogicalKey>,
    at: u64,
) -> Result<LoggedEdit, GraphEditError> {
    let key = |n: NodeId| (keys.get(&n).cloned()).ok_or(GraphEditError::Unkeyed { node: n });
    Ok(match record {
        GraphEdit::MentionValue {
            mention, old, new, ..
        } => LoggedEdit::MentionValue {
            mention: key(*mention)?,
            value: new.clone(),
            old: old.clone(),
        },
        GraphEdit::Repoint { mention, to, .. } => LoggedEdit::MentionRepoint {
            mention: key(*mention)?,
            to: key(*to)?,
        },
        &GraphEdit::SlotSet {
            key: k,
            class,
            old,
            new,
            ..
        } => LoggedEdit::SlotSet {
            key: k,
            class,
            value: new,
            old,
            at,
        },
        &GraphEdit::SlotMove {
            key: k,
            to_key,
            class,
            ..
        } => LoggedEdit::SlotMove {
            key: k,
            class,
            to_key,
        },
        &GraphEdit::SlotClear { key: k, class, .. } => LoggedEdit::SlotClear { key: k, class },
        GraphEdit::OccurrenceLinks { distance, changes } => LoggedEdit::OccurrenceLinks {
            distance: *distance,
            changes: changes
                .iter()
                .map(|c| c.by(|&n| key(n)))
                .collect::<Result<_, _>>()?,
        },
        GraphEdit::Holders {
            mention, holders, ..
        } => LoggedEdit::Holders {
            mention: key(*mention)?,
            holders: holders
                .iter()
                .map(|h| h.by(|&n| key(n)))
                .collect::<Result<_, _>>()?,
        },
        &GraphEdit::ControlEdge { from, to } => LoggedEdit::ControlEdge {
            from: key(from)?,
            to: key(to)?,
        },
        GraphEdit::Selects { token, to } => LoggedEdit::Selects {
            token: key(*token)?,
            to: (to.iter())
                .map(|&(c, w)| Ok::<_, GraphEditError>((key(c)?, w)))
                .collect::<Result<_, _>>()?,
        },
        &GraphEdit::FormLink { token, attached } => LoggedEdit::FormLink {
            token: key(token)?,
            attached,
        },
        &GraphEdit::TokenSet { node, old, new } => LoggedEdit::TokenSet {
            token: match key(node)? {
                LogicalKey::Token(i) => i,
                _ => return Err(GraphEditError::NotAToken(node)),
            },
            old,
            word: new,
        },
    })
}

/// A graph edit request with the reconstruction epoch each of its node ids was taken in (`None`: a bare id, read only
/// while the session is at epoch 0).
#[derive(Clone, Debug, PartialEq)]
pub struct EditAt {
    pub request: GraphEditRequest,
    pub stamps: Stamps,
}

/// The epochs of a request's node ids: `node` for its first (a Token edit's Token, a mention edit's mention, a control
/// edge's `from`), `to` for a re-point's target and a control edge's `to`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stamps {
    pub node: Option<Epoch>,
    pub to: Option<Epoch>,
}

impl From<GraphEditRequest> for EditAt {
    fn from(request: GraphEditRequest) -> EditAt {
        EditAt {
            request,
            stamps: Stamps::default(),
        }
    }
}

impl GraphEditRequest {
    /// This request, its node ids taken in `epoch` ([`super::ComposedSession::epoch`]).
    pub fn at(self, epoch: Epoch) -> EditAt {
        EditAt {
            request: self,
            stamps: Stamps {
                node: Some(epoch),
                to: Some(epoch),
            },
        }
    }
}

impl<M: std::ops::Deref<Target = crate::Model> + Clone> super::ComposedSession<M> {
    /// Applies graph edit `edit` through the logged edit route; refused, typed, with nothing changed. Its node ids are
    /// read in the epoch it names ([`EditAt`]; a bare request: the current epoch).
    pub fn apply_graph_edit(&mut self, edit: impl Into<EditAt>) -> Result<(), GraphEditError> {
        self.apply_graph_edit_cancellable(edit, &|| false)
    }

    /// Check cancellation before the request and during binding wake-up.
    /// A cancelled edit leaves no transition. Replay of a successful edit
    /// reads the original request alone and has no cancellation dependency.
    pub fn apply_graph_edit_cancellable(
        &mut self,
        edit: impl Into<EditAt>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(), GraphEditError> {
        self.apply_graph_edit_observed(edit, cancel, &mut None)
    }

    /// The same transition, optionally reporting observed work before
    /// rollback. Only mention re-points currently supply a report.
    pub fn apply_graph_edit_observed(
        &mut self,
        edit: impl Into<EditAt>,
        cancel: &dyn Fn() -> bool,
        attempt: &mut Option<RepointWork>,
    ) -> Result<(), GraphEditError> {
        *attempt = None;
        if cancel() {
            return Err(GraphEditError::Cancelled);
        }
        let edit = self.resolve_epoch(edit.into())?;
        self.transition(|s| s.apply_request(edit, cancel, attempt))
    }

    /// Applies `edit`, one request ([`super::ComposedSession::transition`]: a refusal after the graph was changed is
    /// rolled back). A Token edit is a reconstruction ([`Self::apply_token_set`]); a mention or slot edit goes through
    /// the edit route and is committed to the log.
    fn apply_request(
        &mut self,
        edit: GraphEditRequest,
        cancel: &dyn Fn() -> bool,
        attempt: &mut Option<RepointWork>,
    ) -> Result<(), GraphEditError> {
        use GraphEditError::{Control, Form, Mention, Slot};
        // the logical keys of the nodes it names, taken before anything is written: a node without one is refused
        // here, with nothing changed (the edit could not be committed to the log by key)
        let keys = {
            let g = self.document().graph();
            let mut project = KeyMap::projection(&g, &self.log);
            let mut keys = std::collections::BTreeMap::new();
            keyed(
                |n| {
                    if let std::collections::btree_map::Entry::Vacant(entry) = keys.entry(n) {
                        let Some(key) = project(n) else { return false };
                        entry.insert(key);
                    }
                    true
                },
                &edit,
                g.len(),
            )?;
            keys
        };
        let start = (
            self.document().graph().len(),
            self.document().graph().token_nodes().len(),
        );
        let at = super::slot_edit::clock(&self.document().graph()).map_err(GraphEditError::Slot)?;
        let mut costs = self.step_costs();
        // Mention edits including supplied holder lists use the cumulative read ceiling. Reject an
        // unrepresentable ceiling before entering the graph transaction.
        let limits = || {
            let mut limits = self
                .position_limits(0, 0)
                .map_err(|_| Mention(MentionEditError::Budget))?;
            limits.max_nodes_read = limits
                .max_nodes_read
                .checked_add(self.step_costs().nodes_read_bound)
                .ok_or(Mention(MentionEditError::Budget))?;
            Ok::<_, GraphEditError>(limits)
        };
        let charge = |limits, c: &mut super::StepCosts, nodes_read, held| {
            if !c.reserve_within(limits, crate::cycle::Physical { nodes_read, held }) {
                return Err(MentionEditError::Budget);
            }
            Ok(())
        };
        match edit {
            GraphEditRequest::TokenSet { node, token } => return self.apply_token_set(node, token),
            GraphEditRequest::MentionValue { mention, value } => {
                let limits = limits()?;
                self.edit_graph(|g| {
                    set_value_charged(g, mention, value, &mut |held| {
                        charge(limits, &mut costs, 1, held)
                    })
                    .map_err(Mention)
                })?;
                self.record_costs(costs);
                Ok(())
            }
            GraphEditRequest::MentionRepoint { mention, to } => {
                let limits = limits()?;
                let max = self.slot_step().map(|step| step.max_versions());
                let before = costs.nodes_read_bound;
                self.edit_graph(|g| {
                    // Scope undo to the exclusive graph mutation. Nothing
                    // else in the session has changed until it succeeds.
                    let work = attempt.insert(RepointWork::default());
                    let result = g.try_typed(limits.max_held, &mut work.writes, |mut graph| {
                        if let Some(max) = max {
                            crate::slots::deferred::repoint(
                                &mut graph,
                                &mut work.writer,
                                &mut work.admitted_reads,
                                (mention, to),
                                max as usize,
                                limits,
                                &mut costs,
                                cancel,
                                |costs, reads, held| charge(limits, costs, reads, held),
                            )
                        } else {
                            repoint_charged(
                                &mut graph,
                                mention,
                                to,
                                &mut |reads, held| charge(limits, &mut costs, reads, held),
                                &mut work.writer,
                            )
                            .map_err(Mention)
                        }
                    });
                    work.admitted_reads = work.admitted_reads.max(costs.nodes_read_bound - before);
                    costs.held_bound_peak = costs
                        .held_bound_peak
                        .max(work.writes.peak_values)
                        .max(work.writer.held);
                    result
                })?;
                self.record_costs(costs);
                Ok(())
            }
            GraphEditRequest::SlotSet { key, class, value } => {
                let (cfg, limits) = self.slots_to_edit()?;
                self.edit_graph(|g| {
                    set_slot(g, &cfg, (limits.0, &limits.1), key, class, value).map_err(Slot)
                })
            }
            GraphEditRequest::SlotMove { key, class, to_key } => {
                let (cfg, limits) = self.slots_to_edit()?;
                self.edit_graph(|g| {
                    move_slot(g, &cfg, (limits.0, &limits.1), key, class, to_key).map_err(Slot)
                })
            }
            GraphEditRequest::SlotClear { key, class } => {
                let (cfg, _) = self.slots_to_edit()?;
                self.edit_graph(|g| clear_slot(g, &cfg, key, class).map_err(Slot))
            }
            GraphEditRequest::OccurrenceLinks { distance, changes } => {
                let read = self
                    .occurrence_read()
                    .ok_or(GraphEditError::Occurrence(
                        crate::occurrence::Refusal::Undeclared,
                    ))?
                    .clone();
                self.edit_graph(|g| {
                    read.edit(g, distance, &changes)
                        .map_err(GraphEditError::Occurrence)?;
                    Ok(GraphEdit::OccurrenceLinks { distance, changes })
                })
            }
            GraphEditRequest::Holders { mention, holders } => {
                let limits = limits()?;
                let bounds = self
                    .token_edit_bounds()
                    .ok_or(Mention(MentionEditError::Refused("no token graph".into())))?;
                let slot_model = self.slot_step().is_some();
                self.edit_graph(|g| {
                    use crate::cycle::selection::EligibilityError;
                    super::holder_edit::replace(
                        g,
                        mention,
                        holders,
                        bounds,
                        slot_model,
                        &mut |nodes_read, held| {
                            if cancel() {
                                return Err(EligibilityError::Cancelled);
                            }
                            costs
                                .reserve_within(limits, crate::cycle::Physical { nodes_read, held })
                                .then_some(())
                                .ok_or(EligibilityError::Budget)
                        },
                    )
                })?;
                self.record_costs(costs);
                Ok(())
            }
            GraphEditRequest::ControlEdge { from, to } => {
                self.edit_graph(|g| add_control_edge(g, from, to).map_err(Control))
            }
            GraphEditRequest::Selects { token, to } => self.edit_graph(|g| {
                super::selects_edit::set_selects(g, token, &to).map_err(GraphEditError::Selects)
            }),
            GraphEditRequest::FormLink { token, attached } => {
                self.edit_graph(|g| link_form(g, token, attached).map_err(Form))
            }
        }?;
        // committed to the log by the logical keys taken before it was applied (checked then)
        let record = self.graph_edits.len() - 1;
        let edit = match logged(&self.graph_edits[record], &keys, at) {
            Ok(edit) => edit,
            Err(e) => {
                // unreachable: `keyed` checked every node the record names. Were it reached, the graph would no
                // longer be its log's, and the transition rolls it back
                self.incomplete = true;
                return Err(e);
            }
        };
        self.commit(Transition::Intervention { edit, record }, start);
        Ok(())
    }

    /// `edit`'s request with every node id it names read in the epoch it was stamped with
    /// ([`super::reconstruct::Epochs`]); refused, typed, when one names a derived node of an earlier epoch, the epoch
    /// is unknown, or a bare id is given once the session has adopted a reconstruction.
    fn resolve_epoch(&self, edit: EditAt) -> Result<GraphEditRequest, GraphEditError> {
        let current = self.epochs.current();
        let resolve = |n: NodeId, stamp: Option<Epoch>| match stamp {
            None if current == Epoch::default() => Ok(n),
            None => Err(GraphEditError::UnstampedId {
                node: n,
                epoch: current,
            }),
            Some(epoch) => self.epochs.resolve(n, epoch).map_err(|e| match e {
                EpochError::Stale { node } => GraphEditError::StaleNodeId { node, epoch },
                EpochError::Unknown { epoch } => GraphEditError::UnknownEpoch { epoch },
            }),
        };
        let s = edit.stamps;
        Ok(match edit.request {
            GraphEditRequest::TokenSet { node, token } => GraphEditRequest::TokenSet {
                node: resolve(node, s.node)?,
                token,
            },
            GraphEditRequest::MentionValue { mention, value } => GraphEditRequest::MentionValue {
                mention: resolve(mention, s.node)?,
                value,
            },
            GraphEditRequest::MentionRepoint { mention, to } => GraphEditRequest::MentionRepoint {
                mention: resolve(mention, s.node)?,
                to: resolve(to, s.to)?,
            },
            GraphEditRequest::OccurrenceLinks { distance, changes } => {
                GraphEditRequest::OccurrenceLinks {
                    distance,
                    changes: changes
                        .iter()
                        .map(|c| c.by(|&n| resolve(n, s.node)))
                        .collect::<Result<_, _>>()?,
                }
            }
            GraphEditRequest::Holders { mention, holders } => GraphEditRequest::Holders {
                mention: resolve(mention, s.node)?,
                holders: holders
                    .iter()
                    .map(|h| h.by(|&t| resolve(t, s.to)))
                    .collect::<Result<_, _>>()?,
            },
            GraphEditRequest::ControlEdge { from, to } => GraphEditRequest::ControlEdge {
                from: resolve(from, s.node)?,
                to: resolve(to, s.to)?,
            },
            GraphEditRequest::Selects { token, to } => GraphEditRequest::Selects {
                token: resolve(token, s.node)?,
                to: (to.into_iter())
                    .map(|(c, w)| Ok((resolve(c, s.to)?, w)))
                    .collect::<Result<_, GraphEditError>>()?,
            },
            GraphEditRequest::FormLink { token, attached } => GraphEditRequest::FormLink {
                token: resolve(token, s.node)?,
                attached,
            },
            slot => slot,
        })
    }

    /// A Token edit, answered by reconstruction: checked on the live graph, then the committed transitions are run with
    /// the edited word on a new session, which is checked against the live session's authoritative state and swapped
    /// in whole. Refused, typed, with nothing changed.
    fn apply_token_set(&mut self, node: NodeId, token: u32) -> Result<(), GraphEditError> {
        self.editable()?;
        let bounds = self
            .token_edit_bounds()
            .ok_or(GraphEditError::NoTokenGraph)?;
        let (old, keys) = {
            let shared = self.document().shared();
            let g = (shared.try_borrow()).map_err(|_| EditRouteError::GraphBorrowed)?;
            let old = token_set_checked(&g, bounds, node, token)?;
            let key =
                KeyMap::projection(&g, &self.log)(node).ok_or(GraphEditError::Unkeyed { node })?;
            (old, std::collections::BTreeMap::from([(node, key)]))
        };
        let record = GraphEdit::TokenSet {
            node,
            old,
            new: token,
        };
        let edit = logged(&record, &keys, 0)?;
        let pending = super::reconstruct::Pending { edit, record };
        let side = (self.replay(Some(&pending))).map_err(GraphEditError::Reconstruct)?;
        self.check_reconstruction(&side, Some(&pending))
            .map_err(GraphEditError::Reconstruct)?;
        self.adopt(side);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlm_wgraph::Predict;

    /// "0 1 END 2": the open sentence's node past them.
    fn graph() -> (Graph, TokenBounds) {
        let mut g = Graph::new(&[], vec![], vec![0; 4], 3, true, Predict::Final);
        for tok in [0, 1, 3, 2] {
            g.add(tok);
        }
        let bounds = TokenBounds {
            end: 3,
            spelled: None,
            open_from: 3,
        };
        (g, bounds)
    }

    #[test]
    fn a_token_edit_is_checked_without_writing() {
        let (g, bounds) = graph();
        assert_eq!(token_set_checked(&g, bounds, 0, 1), Ok(0));
        assert_eq!(g.token(0), Some(0), "the check writes nothing");
    }

    #[test]
    fn a_token_edit_refuses_end_the_open_sentence_and_non_tokens() {
        let (g, bounds) = graph();
        assert_eq!(
            token_set_checked(&g, bounds, 0, 3),
            Err(GraphEditError::End)
        );
        assert_eq!(
            token_set_checked(&g, bounds, 2, 1),
            Err(GraphEditError::End)
        );
        assert_eq!(
            token_set_checked(&g, bounds, 3, 1),
            Err(GraphEditError::OpenSentence { node: 3 })
        );
        assert_eq!(
            token_set_checked(&g, bounds, 0, 9),
            Err(GraphEditError::OutsideVocabulary { token: 9 })
        );
        assert_eq!(
            token_set_checked(&g, bounds, 9, 1),
            Err(GraphEditError::NotAToken(9))
        );
    }

    /// A mention edit naming a node of the graph with no logical key is refused before anything is written; a node
    /// not on the graph is left to the edit's own refusal; slot edits name no node.
    #[test]
    fn an_unkeyed_node_is_refused_before_the_edit() {
        use super::super::reconstruct::KeyMap;
        let keys = KeyMap::default();
        let value = qlm_alu::Value::int(1);
        let mention = |mention| GraphEditRequest::MentionValue {
            mention,
            value: value.clone(),
        };
        assert_eq!(
            keyed(|n| keys.key(n).is_some(), &mention(0), 1),
            Err(GraphEditError::Unkeyed { node: 0 })
        );
        assert_eq!(keyed(|n| keys.key(n).is_some(), &mention(5), 1), Ok(()));
        let repoint = GraphEditRequest::MentionRepoint { mention: 3, to: 0 };
        assert_eq!(
            keyed(|n| keys.key(n).is_some(), &repoint, 2),
            Err(GraphEditError::Unkeyed { node: 0 })
        );
        let slot = GraphEditRequest::SlotClear { key: 0, class: 0 };
        assert_eq!(keyed(|n| keys.key(n).is_some(), &slot, 9), Ok(()));
    }
}
