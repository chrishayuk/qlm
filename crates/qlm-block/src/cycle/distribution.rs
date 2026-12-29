//! **Distribution-valued steps.** A probability distribution is a computational value like any other: a dense row
//! on a node. A distribution step reads the row of its input type on the derivation's newest node and writes a
//! NEW Result node carrying the row of its output type, `derived_from` the node it read, with provenance naming
//! its model data. What it computes in between is an [`Operator`]: model data that may read evidence from other
//! graph nodes (never from anything outside the graph).
//!
//! **Order is model data, and the driver is [`super::run_cycle`].** Each step names its input and output types.
//! A step is proposed only on the derivation's newest node, only if that node carries its input type, and only
//! if its output type is not yet in the derivation. A well-formed sequence therefore has exactly one proposal at
//! every depth: the cycle runs it with a beam of one and nothing to choose, under the same regions, budgets, work
//! accounts and provenance as every other step. A fixed order needs no search, and gets none.
//!
//! These are steps of the existing Dense kind ([`super::DenseTransform`] is the special case whose operator is a
//! matrix): the step vocabulary shared with acquisition is unchanged.

mod traversal;
use super::selection::Visit;
use super::template::Hasher;
use super::types::*;
use super::{
    DefinitionError, PolicyIdentity, Scored, Scorer, ScorerError, StepScore, TransformError,
};
use crate::state::NodeId;
use crate::state::{Graph, Mode, ModelRef, NodeKind, Provenance};
use qlm_program::capability::Id;
pub(crate) use traversal::Traversal;

/// The version of what a distribution step's identity means. Part of every step id.
pub const DISTRIBUTION_STEP_SEMANTICS: &str = "qlm-cycle/distribution-step/1";

/// What one application of an operator touches besides its arithmetic: the **physical** cost, kept apart from the
/// logical work ([`Operator::work`], multiply-adds) so that neither stands in for the other. Two figures of this
/// shape exist and are never mixed: the **bound** an operator declares before it runs ([`Operator::physical`]),
/// and what an application **counted** as it ran ([`Output::counted`]). Counted figures are the operator's own
/// tally of the nodes it visited and the values it held, not a reading from the allocator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Physical {
    /// Graph nodes traversed.
    pub nodes_read: u64,
    /// Temporary values held at once (numbers, in units of one f64), beyond the output row.
    pub held: u64,
}

/// What one application returns: the output row, the work it did (multiply-adds), and the physical cost it
/// counted. Work above the declared bound, or a counted cost above the declared physical bound, is a broken
/// contract: the step is refused and nothing is written.
#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    pub row: Vec<f64>,
    pub work: u64,
    pub counted: Physical,
}

/// What a distribution step computes: model data mapping the input row to the output row.
pub trait Operator {
    /// Minimum traversal and storage coefficients and extra persistent nodes per Token.
    /// Session budgets take the maximum across reads plus all persistent growth.
    fn requirements(&self) -> (crate::compose::StepAllowance, u64) {
        (crate::compose::StepAllowance::STANDARD, 0)
    }

    fn occurrences(&self) -> Option<crate::state::runs::Demand> {
        None
    }

    /// The content id of the operator's model data.
    fn content(&self) -> Id;
    /// The output row for input row `row`, read on the derivation's `newest` node; `position` is the cycle's
    /// first input (the node the sequence started from, which carries what the position offers as dense rows).
    /// Evidence is read from `g` only. The work returned is what the driver charges. An error refuses the step:
    /// nothing is written.
    fn apply(
        &self,
        g: &Graph,
        position: NodeId,
        newest: NodeId,
        row: &[f64],
    ) -> Result<Output, String>;
    /// Charge dependency walks above the operator's admitted static
    /// reservation. Operators without nested visits use only that reservation.
    fn apply_metered(
        &self,
        g: &Graph,
        position: NodeId,
        newest: NodeId,
        row: &[f64],
        _visit: &mut Visit<'_>,
    ) -> Result<Output, String> {
        self.apply(g, position, newest, row)
    }

    /// The width of the output row for an input row of `width` values (the same, unless the operator maps one
    /// vocabulary to another).
    fn out_width(&self, width: usize) -> usize {
        width
    }
    /// An upper bound on the work of one application (checked against the allowance before it runs).
    fn work(&self) -> u64;
    /// An upper bound on the physical cost of one application on graph `g` as it stands. The caller checks it
    /// against its own limits before the step runs: traversal and temporary storage are bounded, not implied.
    fn physical(&self, g: &Graph) -> Physical;
    /// The names of the types (dense rows, attributes, edge relations) this operator writes on the graph: all derived
    /// state, regenerated by a reconstruction ([`crate::compose::reconstruct`]). A name the operator writes and does
    /// not declare, and no category covers, fails the authority check.
    fn derived_types(&self) -> Vec<String> {
        Vec::new()
    }
    /// Whether a word of origin `origin` may enter the document this operator reads (asked before the word is
    /// pushed, so a refusal changes nothing). An operator that reads no origins accepts everything.
    fn accepts(&self, _origin: Option<crate::state::Mode>) -> Result<(), String> {
        Ok(())
    }
    /// The position's row that [`Self::prepare`] makes rows of the Token from. `None`: it makes none.
    fn prepares_from(&self) -> Option<&str> {
        None
    }
    /// Dense rows this operator needs on the document's newest Token node before it reads, derived from the
    /// position's rows `rows` (type name, values): the caller writes them on that Token. Empty when it needs
    /// none or they are already there. They are graph state that later positions address.
    fn prepare(
        &self,
        _g: &Graph,
        _rows: &[(String, Vec<f64>)],
    ) -> Result<Vec<(String, Vec<f64>)>, String> {
        Ok(Vec::new())
    }
    /// What this operator writes on the Token node of the next word once that word is known to be `word`: asked
    /// before the word is pushed, with `position` the pending position's node, and written by the caller on the
    /// new Token. `None`: nothing.
    fn settle(
        &self,
        _g: &Graph,
        _position: NodeId,
        _word: u32,
    ) -> Result<Option<Settlement>, String> {
        Ok(None)
    }
    /// The same physical contract for a settlement without a prediction.
    fn settle_metered(
        &self,
        g: &Graph,
        position: NodeId,
        word: u32,
        _visit: &mut Visit<'_>,
    ) -> Result<Option<Settlement>, String> {
        self.settle(g, position, word)
    }

    /// A generated word need not be eligible as a new observation.
    fn accepts_evidence(
        &self,
        _g: &Graph,
        _origin: Option<crate::state::Mode>,
        _word: u32,
        _width: usize,
        _v: &mut Visit<'_>,
    ) -> Result<bool, String> {
        Ok(true)
    }

    /// An operator copied from model data may require its original graph.
    fn needs_declaration(&self) -> bool {
        false
    }

    /// React to this settlement's accepted graph writes in model order,
    /// within the same rollback boundary. No second push or session.
    fn react(
        &self,
        _g: &Graph,
        _token: NodeId,
        _writes: &super::AppliedWrites,
        _charge: &mut Visit<'_>,
        _cancel: &dyn Fn() -> bool,
    ) -> Result<Option<(Settlement, u64)>, String> {
        Ok(None)
    }

    /// The room one Token node needs for what [`Operator::prepare`] and [`Operator::settle`] write on it:
    /// (dense values, edges).
    fn token_room(&self) -> (usize, usize) {
        (0, 0)
    }

    // The word-start lifecycle, the same for every operator: [`Operator::read`] at a word start, [`Operator::apply`]
    // for the distribution, and at each pushed id [`Operator::room`], [`Operator::advance`] and the settlement it
    // returns, written by the one write routine ([`super::apply_writes`]) once the word's Token exists.

    /// Whether the operator makes a read at a word start ([`Operator::read`]).
    fn reads_word_start(&self) -> bool {
        false
    }
    /// The read of the current word start (address, select, write), made at most once per word start, before any
    /// step transforms the distribution there. True when it was made by this call.
    fn read(
        &self,
        _g: &mut Graph,
        _reads: &mut crate::compose::StepReads<'_>,
    ) -> Result<bool, String> {
        Ok(false)
    }
    /// Refused, by name, unless `g` has room for what a push may make this operator write: asked before the push
    /// changes anything.
    fn room(&self, _g: &Graph) -> Result<(), String> {
        Ok(())
    }
    /// Whether advancing by id `word` reads the distribution below this step ([`Operator::advance`]'s `below`).
    fn reads_below(&self, _g: &Graph, _word: u32) -> Result<bool, String> {
        Ok(false)
    }
    /// The operator's transition by pushed id `word`, before the id is on the graph, as data: rows for the Goal of
    /// the word being spelled, and what to write once the word's Token exists (`None`: the id ends no word).
    /// `below` is the distribution below the step when [`Operator::reads_below`] said so (otherwise any row of
    /// the right width).
    fn advance(
        &self,
        _g: &Graph,
        _word: u32,
        _below: &[f64],
        _at: &mut AdvanceAt<'_>,
    ) -> Result<Advance, String> {
        Ok(Advance::default())
    }
}

/// What a pushed id is, for [`Operator::advance`]: the author of the word it ends (if it ends one), and the
/// session's account of values said, which an operator that says values adds to.
pub struct AdvanceAt<'a> {
    pub author: Option<crate::state::Mode>,
    pub said: &'a mut Vec<crate::compose::ValueTrace>,
}

/// An operator's transition by a pushed id ([`Operator::advance`]): rows to write on the Goal of the spelled word
/// the id is part of (declared before that word's region opens, written once it is open), and the settlement to
/// write on the word's Token once it exists.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Advance {
    pub word_rows: Vec<(String, Vec<f64>)>,
    pub settlement: Option<Settlement>,
}

/// What an operator writes when a word is accepted ([`Operator::settle`]): dense rows (type name, values) on the
/// word's Token node, and a list of graph writes ([`super::writes`]: Entity nodes and edges, applied all or
/// nothing through the one shared routine).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settlement {
    pub rows: Vec<(String, Vec<f64>)>,
    pub writes: Vec<super::GraphWrite>,
}

/// One step of a sequence: operator `op` from dense type `from` to dense type `to`.
pub struct DistributionStep<'a> {
    pub name: &'a str,
    pub from: &'a str,
    pub to: &'a str,
    pub op: &'a dyn Operator,
}

impl DistributionStep<'_> {
    /// The step's content id: the semantics version, its two type names and its operator's content id. The name
    /// is a label and not part of it.
    pub fn id(&self) -> Id {
        let mut h = Hasher::new(DISTRIBUTION_STEP_SEMANTICS);
        h.text(self.from);
        h.text(self.to);
        self.op
            .content()
            .bytes()
            .iter()
            .for_each(|&b| h.n(b as u64));
        h.finish()
    }
}

/// A sequence of distribution steps as a transform of the cycle.
pub struct DistributionSteps<'a> {
    pub steps: &'a [DistributionStep<'a>],
    /// Each step's content id ([`DistributionStep::id`]), taken once: a proposal names its step by it.
    ids: Vec<Id>,
    /// Why a step of this sequence was last refused by its operator or for a broken cost contract. The cycle's
    /// outcome counts refusals; this keeps the reason, so the caller can report the fault and not only a count.
    fault: std::cell::RefCell<Option<String>>,
    pub(crate) traversal: Option<&'a Traversal<'a>>,
}

impl<'a> DistributionSteps<'a> {
    pub fn new(steps: &'a [DistributionStep<'a>]) -> Self {
        DistributionSteps {
            steps,
            ids: steps.iter().map(DistributionStep::id).collect(),
            fault: Default::default(),
            traversal: None,
        }
    }

    /// The reason of the last refusal by an operator or a broken cost contract (none: no such refusal).
    pub fn fault(&self) -> Option<String> {
        self.fault.borrow().clone()
    }

    /// Checks the sequence is a chain: every step's input type is the output type of the one before it, and no
    /// type is written twice. (The first step's input type is whatever the cycle's input node carries.)
    pub fn check(&self) -> Result<(), DefinitionError> {
        for (i, s) in self.steps.iter().enumerate() {
            if i > 0 && self.steps[i - 1].to != s.from {
                return Err(DefinitionError::ChainBreak {
                    step: s.name.to_string(),
                    reads: s.from.to_string(),
                    previous_writes: self.steps[i - 1].to.to_string(),
                });
            }
            if s.from == s.to
                || self.steps[..i]
                    .iter()
                    .any(|p| p.to == s.to || p.from == s.to)
            {
                return Err(DefinitionError::TypeRewritten {
                    step: s.name.to_string(),
                    writes: s.to.to_string(),
                });
            }
        }
        Ok(())
    }

    /// The last step's output type (`None` for an empty sequence).
    pub fn last(&self) -> Option<&str> {
        self.steps.last().map(|s| s.to)
    }
}

/// The derivation's newest node: its last Result, else its first input.
fn newest(at: &Partial) -> Option<(Ref, NodeId)> {
    (at.results().last().copied()).or_else(|| at.inputs.first().map(|&n| (Ref::Input(0), n)))
}

/// Whether any node of the derivation (inputs and Results) carries dense type `t`.
fn has(g: &Graph, at: &Partial, t: u16) -> bool {
    (at.inputs.iter().copied())
        .chain(at.results().into_iter().map(|r| r.1))
        .any(|n| g.dense(n, t).is_some())
}

/// The chain offers at most one fixed next step: nothing is fitted, so every offered op scores 0. It is called like
/// every scorer, through the one check ([`super::score_checked`]), at each proposal.
impl Scorer for DistributionSteps<'_> {
    fn when(&self) -> StepScore {
        StepScore::Proposal
    }

    fn score(
        &self,
        _g: &Graph,
        _t: &CycleTypes,
        what: Scored<'_>,
    ) -> Result<Vec<f64>, ScorerError> {
        match what {
            Scored::Proposal { ops, .. } => Ok(vec![0.0; ops]),
            Scored::Executed { .. } => Err(ScorerError::WrongCall {
                scores: StepScore::Proposal,
                called: StepScore::Executed,
            }),
        }
    }

    fn identity(&self) -> PolicyIdentity {
        PolicyIdentity::Fixed
    }
}

impl Transform for DistributionSteps<'_> {
    fn kind(&self) -> Kind {
        Kind::Dense
    }

    fn scorer(&self) -> &dyn Scorer {
        self
    }

    fn propose(
        &self,
        g: &Graph,
        t: &CycleTypes,
        at: &Partial,
        _b: &StepBounds,
        _allowance: u64,
    ) -> Result<Proposed, TransformError> {
        self.check()?;
        let Some((r, n)) = newest(at) else {
            return Ok(Proposed::free(Vec::new()));
        };
        let next = (self.steps.iter().zip(&self.ids)).find(|(s, _)| {
            let from = g.types.get(s.from).filter(|&t| g.dense(n, t).is_some());
            let written = g.types.get(s.to).is_some_and(|t| has(g, at, t));
            from.is_some() && !written
        });
        let mut proposals: Vec<Proposal> = (next.iter())
            .map(|&(_, &id)| Proposal {
                offer: None,
                kind: Kind::Dense,
                op: id,
                operands: vec![r],
                log_prob: 0.0,
            })
            .collect();
        // scored like every transform's proposals, through the one check (this scorer's scores are 0)
        let what = Scored::Proposal {
            at,
            ops: proposals.len(),
        };
        let scores = super::score_checked(self, g, t, what)?;
        for (p, s) in proposals.iter_mut().zip(scores) {
            p.log_prob = s;
        }
        Ok(Proposed::free(proposals))
    }

    fn apply(
        &self,
        g: &mut Graph,
        t: &CycleTypes,
        at: &Partial,
        p: &Proposal,
        _b: &StepBounds,
        allowance: u64,
    ) -> Result<Applied, StepRefusal> {
        let invalid = |e: &str| {
            *self.fault.borrow_mut() = Some(e.to_string());
            StepRefusal::invalid(e)
        };
        let step = (self.steps.iter().zip(&self.ids))
            .find(|(_, &id)| id == p.op)
            .map(|(s, _)| s)
            .ok_or_else(|| invalid("no distribution step with the proposal's id"))?;
        let [r] = p.operands[..] else {
            return Err(invalid("a distribution step reads one operand"));
        };
        let src =
            (at.node(&r)).ok_or_else(|| invalid("an operand the derivation does not have"))?;
        let position =
            *(at.inputs.first()).ok_or_else(|| invalid("a cycle without an input node"))?;
        let (from, to) = (g.types.get(step.from))
            .zip(g.types.get(step.to))
            .filter(|&(_, to)| g.dense_width(to).is_some())
            .ok_or_else(|| invalid("the step's dense types are not declared"))?;
        // the operand's row is read in place: the operator only reads the graph
        let row = (g.dense(src, from))
            .ok_or_else(|| invalid("an operand without the step's input type"))?;
        if step.op.work() > allowance {
            return Err(StepRefusal::new(RefusalReason::Spent));
        }
        let bound = step.op.physical(g);
        let Output {
            row: out,
            work,
            counted,
        } = match self.traversal {
            Some(t) => step
                .op
                .apply_metered(g, position, src, row, &mut t.visitor(bound)),
            None => step.op.apply(g, position, src, row),
        }
        .map_err(|e| invalid(&e))?;
        // a broken cost contract is an error, never an adjusted figure: nothing has been written yet
        if work > step.op.work() || work > allowance {
            return Err(invalid(&format!(
                "step '{}' did {work} work; it declared at most {} and was allowed {allowance}",
                step.name,
                step.op.work()
            )));
        }
        if counted.nodes_read > bound.nodes_read || counted.held > bound.held {
            return Err(invalid(&format!(
                "step '{}' counted {counted:?}, above its declared bound {bound:?}",
                step.name
            )));
        }
        let state = |e| StepRefusal::new(RefusalReason::State(e));
        let prov = Provenance {
            mode: Mode::Statistical,
            by: Some(ModelRef(step.op.content().bytes())),
            op: step.name.to_string(),
        };
        let n = g.add_node(NodeKind::Result, prov).map_err(state)?;
        g.add_edge(n, t.quantity.derived_from, src, 1.0)
            .map_err(state)?;
        g.set_dense(n, to, &out).map_err(state)?;
        Ok(Applied {
            results: vec![n],
            event: None,
            work,
            reused: false,
        })
    }
}
