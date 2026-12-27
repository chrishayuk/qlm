//! **Selection: the one contract a gated read is applied through** (S2.2, 17 December). A read family proposes; this
//! module decides whether the proposal applies, mixes it into the row, and commits or expires what a read chose.
//!
//! - A family supplies a [`ReadProposal`]: its gate, its weights (merged per outcome) and the arithmetic form of its
//!   additions ([`Scale`]). A family with nothing to propose (no reading, no values, no positive mass) proposes
//!   nothing. The proposal's weights are what the read knows; everything after them is here.
//! - [`Selection`] holds the model data of the decision: when the gate opens ([`Opens`], read from the family's
//!   existing configuration field) and how a probability is kept from zero ([`Floor`]).
//! - Probability and log-score proposals pass through one ordered application.
//!   Closed offers leave the parent untouched and consume no terms.
//! - [`commit`] and [`expire`] are what a read that chose a Result leaves on the graph, as [`GraphWrite`] data
//!   written by [`super::apply_writes`].
//!
//! The two senses of the floor and the three arithmetic forms are each what its checkpoints were qualified with
//! (see [`crate::mix`]): they are declared data, never a branch on the family. Folding them into one sense and one
//! form changes the last bits of every checkpoint qualified on them: a qualification change, not this contract's.
//!
//! **Policies kept for parity.** One implementation is not yet one policy. A family's selection has four parts:
//! - its open test's SENSE: `Above` (strict), `AtLeast` (inclusive) or `Always`;
//! - its floor KIND (`None`, `Add`, `Max`);
//! - its `Empty` policy;
//! - its proposal's `Scale` form.
//!
//! Only some VALUES are model data today. The rest are set in code for bit-identical parity with the delivered models.
//!
//! What is still code, by family (values that are data in parentheses):
//! - copy read (`copy_read::compute::selection`, `proposal`): `Above` (threshold: `CopyParams`), floor `Add`
//!   (tiny: `CopyParams`), `Empty::Scale`, `Scale::Gate`.
//! - value and Boolean reads (`quantity::read`: `selection`, `value_proposal`, `answer_proposal`): `AtLeast` (min_lam:
//!   the numeric-read configuration), floor `None`, `Empty::Scale`, `Scale::Gate`.
//! - after an answer (`quantity::read::AFTER_ANSWER`): `Above(0)`, floor `None`, `Empty::Scale`, `Scale::Gate`,
//!   all code (the END weight post_mu is derived from data).
//! - inside a spelled value (`quantity::read::IN_WORD`): `Always`, floor `None`, `Empty::Scale`,
//!   `Scale::ShareOfGated`, all code.
//! - slot reads (`slots::read::SELECTION`, `SLOT_FLOOR`, `proposal`, `post`): `Always`, floor `Max(SLOT_FLOOR)`,
//!   `Empty::Scale`; `Scale::GateOfShare` (`proposal`) and `Scale::ShareOfGated` (`post`); all code (the read's weights
//!   are data).
//!
//! All proposals reduce through the same ordered contributions. Log scores (exact, mask, evidence),
//! alternative log masses (spelling), linear probability additions and pairwise softmax
//! (derivations) keep the arithmetic of their checkpoints. Gated proposals use the same
//! reduction after opening. A policy says how weights combine, never which family called it.
//!
//! **Migration:** each family's four parts (and SLOT_FLOOR's value) become fields of its checkpoint section, read into a
//! [`Selection`] and its proposal's `Scale` (T8, model-defined parameters).
//! **Deletion condition:** a family's code constants are deleted in the commit that reads those fields, once every
//! delivered checkpoint carries them (written by an identity migration) and the zero-difference gate passes on them.
//!
//! Dead parameters kept for identity (hashed, never deciding):
//! - the counted gate section's `min_lam` (`GateParams::min_lam`);
//! - the address table's `AddressEstimator::min_lam`.
//!
//! **Migration:** a section format version without them, with an identity migration mapping old step ids to new.
//! **Deletion condition:** that format version is the one written, and every delivered checkpoint has been migrated
//! and passes the zero-difference gate.

mod lifetime;
pub(crate) use lifetime::committed_dependant;
mod membership;
pub use membership::Admission;
pub(crate) use membership::Members;
mod rank;
mod uses;
pub(super) use uses::Uses;
mod reduction;
pub(crate) use reduction::OutcomeMass;
mod eligibility;
mod two_step;
use super::{GraphWrite, Place};
use crate::mix::Floor;
use crate::slots::NotCurrentCause;
use eligibility::is_true;
#[cfg(test)]
pub(super) use eligibility::verify_writes;
pub(crate) use eligibility::{apply_verified, checked_value};
pub use eligibility::{ineligibility, is_eligible, is_held, EligibilityError, Ineligible, Visit};
pub(crate) use eligibility::{ineligibility_charged, Eligibility};
use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind};
pub(crate) use reduction::{
    add_dense, normalise_log, normalise_masked, normalise_with_prior, Reduction,
};
pub(crate) use two_step::{log_shares, Branches, Partition};

/// The names of the selection's graph types (the strings the quantity graph has always used).
pub mod names {
    /// Goal → each item the read offered, by its probability.
    pub const CANDIDATE: &str = "candidate";
    /// Goal → the item the selector chose.
    pub const ASKED: &str = "asked";
    /// Boolean attribute of a Result: the selector accepted it into the computational state.
    pub const COMMITTED: &str = "status/committed";
    /// Boolean attribute of a Result: it was offered and the offer ended without its commitment.
    pub const EXPIRED: &str = "status/expired";
    /// Result → each node it was derived from.
    pub const DERIVED_FROM: &str = "derived_from";
    /// A saying's support: Token `--expresses-->` each Result that produced the said value. An observation holds
    /// its explanations: a Result it expresses does not expire with the offer that made it.
    pub const EXPRESSES: &str = "expresses";
    /// The identity relation (C3): a mention `--identity-->` each node it may be, by its evidence weight, qualified by
    /// the evidence's kind. Written only by C1's `GraphWrite::Identity` ([`crate::cycle::identity`]).
    pub const IDENTITY: &str = "identity";
    /// Node → the scope it waits in, qualified by the role still to be supplied (written only by a pending write).
    /// Not `pending`: the deferred-selection fixture already names its weighted retained alternatives that.
    pub const AWAITS: &str = "awaits";
    /// The relations a node depends on its sources through: what it was derived from, and through a mention, every
    /// node the mention may be. The one list the eligibility rule ([`super::is_eligible`]) and the lifetime traversal read (and,
    /// as they migrate, the commit closure and the write plan's cycle check: plan #218, Q3 and C6).
    pub const DEPENDENCY: [&str; 3] =
        [super::super::identity::IDENTITY_USE, DERIVED_FROM, IDENTITY];

    /// What a node's eligibility requires of its edges over one [`DEPENDENCY`] relation (None: not a dependency
    /// relation). Defined for every entry of [`DEPENDENCY`], and the only place each relation's rule is stated.
    pub fn requires(relation: &str) -> Option<super::Requires> {
        match relation {
            // a derivation is no better than its sources: every one current and eligible, and read under what it
            // is now (an identified source pinned, crate::cycle::identity::read_under_identity)
            DERIVED_FROM => Some(super::Requires::Every),
            // an explanation needs one eligible witness; a mention with no identity is an observation
            IDENTITY => Some(super::Requires::Any),
            super::super::identity::IDENTITY_USE => Some(super::Requires::Revision),
            _ => None,
        }
    }
}

/// What a node's eligibility requires of its edges over one dependency relation ([`names::requires`]); a node
/// with no edges of the relation is unconstrained by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Requires {
    /// Only the identity was used. The revision pin, not an unrelated
    /// prediction made before observing this Token, is a value dependency.
    Revision,
    /// Every target is current ([`crate::slots::is_current`]) and eligible.
    Every,
    /// At least one target is eligible.
    Any,
}

/// When a read's gate opens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Opens {
    /// Whatever the gate.
    Always,
    /// Where the gate is at least the floor.
    AtLeast(f64),
    /// Where the gate is above the floor.
    Above(f64),
}

impl Opens {
    /// Admission is independent of the units of the offered weights.
    pub(crate) const fn selection(self, empty: Empty) -> Selection {
        Selection {
            opens: self,
            empty,
            floor: Floor::None,
        }
    }

    /// Whether `gate` opens.
    pub fn at(&self, gate: f64) -> bool {
        match *self {
            Opens::Always => true,
            Opens::AtLeast(f) => gate >= f,
            Opens::Above(f) => gate > f,
        }
    }
}

/// How an addition is formed from the gate `g` and a weight `x`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scale {
    /// `g * x`.
    Gate,
    /// `g * (x / s)`.
    GateOfShare(f64),
    /// `g * x / s`, that is `(g * x) / s`.
    ShareOfGated(f64),
}

impl Scale {
    fn of(&self, g: f64, x: f64) -> f64 {
        match *self {
            Scale::Gate => g * x,
            Scale::GateOfShare(s) => g * (x / s),
            Scale::ShareOfGated(s) => g * x / s,
        }
    }
}

/// What a read family proposes at a position: checked on construction, which refuses a gate that is not
/// finite. A family with no reading at all (no answers, no values, no continuation counts) proposes nothing (None); a
/// proposal whose weights are empty is decided by the selection's [`Empty`] policy.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadProposal<W = Vec<(usize, f64)>> {
    gate: f64,
    weights: W,
    scale: Scale,
}

impl ReadProposal {
    /// A proposal: the read's weight in the mixture, (outcome, weight) per outcome in the order the additions are
    /// made, and the arithmetic form of the additions. A gate that is not finite is refused.
    pub fn new(
        gate: f64,
        weights: Vec<(usize, f64)>,
        scale: Scale,
    ) -> Result<Self, SelectionError> {
        Self::ordered(gate, weights, scale)
    }
    /// The read's weight in the mixture.
    pub fn gate(&self) -> f64 {
        self.gate
    }
    /// (outcome, weight), in the order the additions are made.
    pub fn weights(&self) -> &[(usize, f64)] {
        &self.weights
    }
}

impl<W> ReadProposal<W> {
    // An owned proposal and a borrowed stream have the same admission
    // contract. Dense terms need no parallel list of vocabulary ids.
    pub(crate) fn ordered(gate: f64, weights: W, scale: Scale) -> Result<Self, SelectionError> {
        if !gate.is_finite() {
            return Err(SelectionError::Gate { gate });
        }
        Ok(ReadProposal {
            gate,
            weights,
            scale,
        })
    }
}

/// A refused selection.
#[derive(Clone, Debug, PartialEq)]
pub enum SelectionError {
    /// No finite mass remains for the proposed selection.
    NoMass,
    /// Two proposals attempted to share the same outcome twice.
    Duplicate { outcome: usize },
    /// An outcome outside the row.
    OutOfRow { outcome: usize, width: usize },
    /// A gate that is not a finite number.
    Gate { gate: f64 },
}

impl std::fmt::Display for SelectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SelectionError::NoMass => f.write_str("selection: no finite mass"),
            SelectionError::Duplicate { outcome } => write!(f, "repeated outcome {outcome}"),
            SelectionError::OutOfRow { outcome, width } => {
                write!(f, "selection: outcome {outcome} outside a row of {width}")
            }
            SelectionError::Gate { gate } => {
                write!(f, "selection: a gate of {gate}, not a finite number")
            }
        }
    }
}

/// What an open proposal with no weights does (model data, as its checkpoints were qualified).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Empty {
    /// Leave the row as it is.
    Skip,
    /// Apply the base transformation with no additions. Probability
    /// mixtures scale by 1 − g. Log scores still normalise the row.
    Scale,
}

impl std::error::Error for SelectionError {}

/// Model data for admitting an ordered proposal. The floor is in the
/// row's units. Probability additions use [`Floor`] after addition.
/// Log scores use an optional lower bound before scaling the input row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Selection {
    pub opens: Opens,
    pub floor: Floor,
    pub empty: Empty,
}

impl Selection {
    /// Whether a read with gate `gate` is considered at all, before its weights exist (the numeric read decides
    /// whether to run its derivations here): the gate test of [`Self::applies`] alone. A gate that is not finite is
    /// refused.
    pub fn opens(&self, gate: f64) -> Result<bool, SelectionError> {
        if !gate.is_finite() {
            return Err(SelectionError::Gate { gate });
        }
        Ok(self.opens.at(gate))
    }

    /// Whether `p` applies: its gate opens, and it has weights or the selection scales on none ([`Empty`]). The one
    /// test of whether a read applies.
    pub fn applies(&self, p: &ReadProposal) -> bool {
        self.admits(p.gate, || p.weights.is_empty())
    }

    pub(crate) fn admits(&self, gate: f64, is_empty: impl FnOnce() -> bool) -> bool {
        self.opens.at(gate) && (self.empty == Empty::Scale || !is_empty())
    }
}

impl Selection {
    /// The read's weight after an id whose probability below the read was `p_tok` and under the read `mass`: the
    /// Bayes update of this selection's mixture, `g·mass / ((1 − g)·p_tok + g·mass)`. None where the gate does not
    /// open, the read gave the id no mass, or the mixture gave it none: the read leaves the mixture.
    pub fn posterior(&self, gate: f64, mass: f64, p_tok: f64) -> Option<f64> {
        if !self.opens.at(gate) || mass <= 0.0 {
            return None;
        }
        let mix = (1.0 - gate) * p_tok + gate * mass;
        if mix > 0.0 {
            Some(gate * mass / mix)
        } else {
            None
        }
    }

    /// The row after `p`: (1 − g) p_row + the additions, floored and logged; `row` as it is when there is no
    /// proposal or it does not apply.
    pub fn apply(&self, row: &[f64], p: Option<&ReadProposal>) -> Result<Vec<f64>, SelectionError> {
        self.apply_recorded(row, p, |_| {})
    }

    pub(crate) fn apply_recorded(
        &self,
        row: &[f64],
        p: Option<&ReadProposal>,
        mut record: impl FnMut(&(usize, f64)),
    ) -> Result<Vec<f64>, SelectionError> {
        let Some(p) = p else { return Ok(row.to_vec()) };
        // Preserve the typed error before emitting any trace. A closed
        // gate must not inspect even an invalid outcome.
        if self.opens.at(p.gate) {
            if let Some(&(outcome, _)) = p.weights.iter().find(|w| w.0 >= row.len()) {
                return Err(SelectionError::OutOfRow {
                    outcome,
                    width: row.len(),
                });
            }
        }
        let proposal = ReadProposal {
            gate: p.gate,
            weights: p.weights.iter().copied(),
            scale: p.scale,
        };
        self.apply_ordered(row.to_vec(), 1., proposal, Reduction::Mass, |i, _, term| {
            record(&(i, term))
        })
        .ok_or(SelectionError::NoMass)
    }
}

/// The selector's choice, as one list: `goal` asked for Result `chosen` (an [`names::ASKED`] edge), and `chosen`
/// and every Result it was derived from are committed: each is marked committed (one marked rejected is first
/// unmarked), in the order of a depth-first walk that takes a node's sources last first. A node already committed is
/// passed over. Nothing but Results is marked.
pub fn commit(g: &Graph, goal: NodeId, chosen: NodeId) -> Vec<GraphWrite> {
    use knotrail::walk::{walk, Order, Step};
    let mut writes = vec![GraphWrite::Edge {
        from: Place::Node(goal),
        relation: names::ASKED.into(),
        to: Place::Node(chosen),
        weight: 1.0,
    }];
    let from = g.types.get(names::DERIVED_FROM);
    let Ok(None::<()>) = walk(
        Order::Depth,
        [chosen],
        |_| Ok::<_, std::convert::Infallible>(()),
        |n| {
            if g.kind(n) != Some(NodeKind::Result) || is_true(g, n, names::COMMITTED) {
                return Ok(Step::Past);
            }
            let mut mark = |name: &str, value| {
                writes.push(GraphWrite::Attr {
                    at: Place::Node(n),
                    name: name.into(),
                    value: Value::Bool(value),
                });
            };
            if is_true(g, n, super::REJECTED) {
                mark(super::REJECTED, false);
            }
            mark(names::COMMITTED, true);
            Ok(Step::Into(from.into_iter().flat_map(move |t| {
                g.edges(n, t).into_iter().map(|e| e.dst)
            })))
        },
    ) else {
        unreachable!("the walk is never told to stop")
    };
    writes
}

/// Close this Goal's occurrences while preserving other offers on the
/// holder. An uncommitted Result expires only after the last Goal using it
/// or a dependent has closed. A missing holder link is already closed.
/// One occurrence is (relation, holder, goal). Apply one closure at a time
/// on the snapshot used to plan it. Never concatenate independently planned
/// expiries. The next closure must observe the preceding writes.
pub fn expire(
    g: &Graph,
    goal: NodeId,
    holder: NodeId,
    relation: &str,
    kept: &[NodeId],
) -> Vec<GraphWrite> {
    let Some(rel) = g.types.get(relation) else {
        return vec![];
    };
    let held = g.edges(holder, rel);
    if !held.iter().any(|e| e.dst == goal) {
        return vec![];
    }
    let mut detach = vec![GraphWrite::RemoveEdges {
        from: Place::Node(holder),
        relation: relation.into(),
    }];
    for e in held.into_iter().filter(|e| e.dst != goal) {
        detach.push(GraphWrite::Edge {
            from: Place::Node(holder),
            relation: relation.into(),
            to: Place::Node(e.dst),
            weight: e.weight,
        });
    }
    if g.incoming(goal, rel).into_iter().any(|h| h != holder) {
        return detach;
    }
    let mut w = Vec::new();
    if let Some(candidate) = g.types.get(names::CANDIDATE) {
        let asked: std::collections::HashSet<_> = g
            .types
            .get(names::ASKED)
            .into_iter()
            .flat_map(|r| g.edges(goal, r))
            .map(|e| e.dst)
            .collect();
        let candidates = g.edges(goal, candidate);
        // Position references belong to the complete ordered offer. Once
        // the last holder releases it only the asked subset may survive.
        let parents = crate::quantity::graph::uses::PARENTS;
        if g.types
            .get(parents)
            .is_some_and(|r| g.attr(goal, r).is_some())
        {
            w.push(GraphWrite::Attr {
                at: Place::Node(goal),
                name: parents.into(),
                value: Value::Bool(false),
            });
        }
        for n in lifetime::retiring(g, goal, candidate, &candidates, kept) {
            w.push(GraphWrite::Attr {
                at: Place::Node(n),
                name: names::EXPIRED.into(),
                value: Value::Bool(true),
            });
        }
        w.push(GraphWrite::RemoveEdges {
            from: Place::Node(goal),
            relation: names::CANDIDATE.into(),
        });
        for c in candidates.iter().filter(|c| asked.contains(&c.dst)) {
            w.push(GraphWrite::Edge {
                from: Place::Node(goal),
                relation: names::CANDIDATE.into(),
                to: Place::Node(c.dst),
                weight: c.weight,
            });
        }
    }
    w.extend(detach);
    w
}

#[cfg(test)]
#[path = "selection_tests.rs"]
mod tests;

impl Selection {
    /// The additions in exactly the order and scale used by apply, before flooring.
    pub(crate) fn evidence(
        &self,
        p: &ReadProposal,
        additions: &[(usize, f64)],
    ) -> serde_json::Value {
        use serde_json::json;
        let open = self.applies(p);
        let opens = match self.opens {
            Opens::Always => json!("always"),
            Opens::Above(x) => json!({"above":x}),
            Opens::AtLeast(x) => json!({"at_least":x}),
        };
        let floor = match self.floor {
            Floor::None => json!("none"),
            Floor::Max(x) => json!({"max":x}),
            Floor::Add(x) => json!({"add":x}),
        };
        let scale = match p.scale {
            Scale::Gate => json!("gate"),
            Scale::GateOfShare(x) => json!({"gate_of_share":x}),
            Scale::ShareOfGated(x) => json!({"share_of_gated":x}),
        };
        let empty = match self.empty {
            Empty::Skip => "skip",
            Empty::Scale => "scale",
        };
        json!({"gate":p.gate,"applied":open,"opens":opens,"floor":floor,"scale":scale,"empty":empty,"weights":p.weights,"additions":additions})
    }
}

#[cfg(test)]
mod deferred;
