//! The invoke transform: an operation of the capability library (a supplied operation or an acquired capability,
//! one identity: its content id) called on bound operands, executed exactly, its value written as a Result node.
//! How operands are bound is the transform's data ([`Binding`]): counted binding ([`crate::invoke::invoke_step`]'s
//! logic: address, arity/domain/definedness filter, a bind table) or exhaustive binding (the numeric read's
//! derivations).

use super::types::*;
use super::{is_rejected, score_checked, Scored, Scorer};
use super::{DefinitionError, LimitError, TransformError};
use crate::invoke::enumerate::{candidates, Enumerate};
use crate::invoke::{feature_operands, BindTable, Classified, Invocable, Operand};
use crate::state::Graph;
use crate::state::NodeId;
use qlm_alu::{Alu, Value};

/// The library's operations as a step kind: `caps` (supplied operations and acquired capabilities alike), bound as
/// `binding` says, executed under `alu`.
pub struct InvokeTransform<'a> {
    pub caps: &'a [Invocable],
    pub binding: Binding<'a>,
    pub alu: &'a Alu,
}

/// How an invoke step binds its operands and is scored: declared data on the one transform.
pub enum Binding<'a> {
    /// `address` scores `caps` (one log-score each, −∞ masks); `bind` is indexed by position in `caps`, as for
    /// `invoke_step`; `extra` adds binding features to an operand node. Scored at proposal
    /// ([`StepScore::Proposal`]).
    Counted {
        address: &'a dyn Scorer,
        bind: &'a BindTable,
        extra: Option<&'a dyn Fn(NodeId) -> Vec<String>>,
    },
    /// Every binary operation on every binding, in this order: at the first step, each ordered pair (i, k) of
    /// distinct inputs × each operation; after it, the derivation's last Result with each input no step of it has
    /// used (ascending) × each operation × (the Result first, then the input first). Every input must carry a value.
    /// A value beyond `bound` is not a Result. Scored after execution by `scorer` ([`StepScore::Executed`]); each
    /// Result records its depth (`level`).
    Exhaustive {
        bound: Option<ResultBound>,
        scorer: &'a dyn Scorer,
    },
}

/// The Result the graph already holds for this application, if any (constitution rule 4: evaluate equivalent
/// computations once): produced as `prov` says, derived from exactly `operands` in order, at `level` (None: no
/// level), retained (held by a saying or committed, [`super::selection::is_held`]) and eligible for current
/// computation (C6); the provenance carries the operation's content id (a supplied entry's or a capability's), so two
/// operations with one name are never equivalent. Two distinct such Results, or eligibility the graph cannot decide,
/// are refused, typed ([`RefusalReason::Undecided`], a cut), never one picked; a repeated operand is one Result. A
/// Result without a value is not a computation to reuse, so it never matches. Addressed through the graph's own reverse `derived_from` index on the first operand; nothing is
/// cached. A read's own fresh candidates are not retained until a saying or a commit holds them, so two derivations
/// within one read are never merged, and the derivation set (its items, scores and probabilities) is unchanged.
fn equivalent_where(
    accepts: impl Fn(NodeId, &Value) -> bool,
    g: &Graph,
    t: &CycleTypes,
    prov: &crate::state::Provenance,
    operands: &[NodeId],
    level: Option<&Value>,
) -> Result<Option<NodeId>, StepRefusal> {
    let Some(&first) = operands.first() else {
        return Ok(None);
    };
    let from = t.quantity.derived_from;
    let mut found: Option<NodeId> = None;
    // the reverse index lists a Result once per edge, so a repeated operand ([a, a]) meets the same Result twice:
    // ambiguity is decided on distinct Result nodes, the operands' order and multiplicity by the exact match below
    for r in g.incoming(first, from) {
        if found == Some(r) {
            continue;
        }
        if g.kind(r) != Some(crate::state::NodeKind::Result)
            || g.provenance(r) != Some(prov)
            || g.attr(r, t.quantity.level) != level
            || !super::selection::is_held(g, r)
            || g.attr(r, t.quantity.value).is_none_or(|v| !accepts(r, v))
        {
            continue;
        }
        // Match the exact C1 write order including every current revision.
        // A committed result remains historically valid even when it can
        // no longer serve a fresh application under a different identity.
        let edges = g.edges(r, from);
        let mut dependencies = edges.iter().map(|e| e.dst);
        let mut same = true;
        for &operand in operands {
            if dependencies.next() != Some(operand) || super::identity::is_revision(g, operand) {
                same = false;
                break;
            }
            let pin = super::identity::revision(g, operand).map_err(|e| {
                StepRefusal::new(RefusalReason::Undecided(Undecided::Eligibility(
                    super::selection::EligibilityError::Identity(e),
                )))
            })?;
            if let Some(pin) = pin {
                if dependencies.next() != Some(pin) {
                    same = false;
                    break;
                }
            }
        }
        let same = same && dependencies.next().is_none();
        let undecided = |u| StepRefusal::new(RefusalReason::Undecided(u));
        if same
            && super::selection::is_eligible(g, r)
                .map_err(|e| undecided(Undecided::Eligibility(e)))?
        {
            // two retained Results that are one computation: which one this application is cannot be chosen here
            if let Some(first) = found {
                return Err(undecided(Undecided::Ambiguous { first, second: r }));
            }
            found = Some(r);
        }
    }
    Ok(found)
}

/// The largest magnitude a Result may have, from a depth on (a caller's bound on derived values).
#[derive(Clone, Debug, PartialEq)]
pub struct ResultBound {
    /// |v| above it is not a Result.
    pub max_abs: Value,
    /// The first depth (1: the first step) the bound applies at.
    pub from_depth: usize,
}

impl ResultBound {
    /// Whether `v`, made at `depth`, is beyond the bound.
    fn exceeds(&self, v: &Value, depth: usize) -> bool {
        if depth < self.from_depth {
            return false;
        }
        match (self.max_abs.as_rational(), v.as_rational()) {
            (Some(m), Some(r)) => num_traits::Signed::abs(&r) > m,
            _ => false,
        }
    }
}

/// Whether node `n`, given to an application, may still supply it: a Result must be eligible
/// ([`super::selection::is_eligible`]), a problem quantity current ([`crate::slots::is_current`]). An entity's state
/// version is read as of its step, so a later version does not refuse it. The one check of operands a caller kept
/// (a derivation's, a saved proposal's, [`crate::invoke::invoke_step`]'s).
pub(crate) fn check_operand(g: &Graph, node: NodeId) -> Result<(), super::ScorerError> {
    use crate::state::NodeKind;
    match g.kind(node) {
        Some(NodeKind::Result)
            if !super::selection::is_eligible(g, node)
                .map_err(super::ScorerError::Eligibility)? =>
        {
            Err(super::ScorerError::IneligibleResult { node })
        }
        Some(NodeKind::Quantity) if !crate::effects::is_state_node(g, node) => {
            match crate::slots::not_current(g, node) {
                Some(cause) => Err(super::ScorerError::NotCurrent { node, cause }),
                None => Ok(()),
            }
        }
        _ => Ok(()),
    }
}

impl Partial {
    /// The scorer sees the whole derivation. Keep positions intact and refuse
    /// a stale branch before scoring, and again before applying a saved proposal.
    pub(crate) fn check_operands(&self, g: &Graph) -> Result<(), super::ScorerError> {
        for &node in self
            .inputs
            .iter()
            .chain(&self.constants)
            .chain(self.steps.iter().flat_map(|s| &s.results))
        {
            check_operand(g, node)?;
        }
        Ok(())
    }
}

impl InvokeTransform<'_> {
    /// The derivation's operands with a value, as `invoke::operands` features them: inputs (`kind:quantity`,
    /// `rank:<i>` among the inputs with a value), constants (`kind:constant`, `constant:<v>`), its own Results
    /// (`kind:result`, `rank:result`); each with its reference and value.
    fn operands(&self, g: &Graph, t: &CycleTypes, at: &Partial) -> Vec<(Ref, Operand, Value)> {
        let extra = match &self.binding {
            Binding::Counted { extra, .. } => *extra,
            Binding::Exhaustive { .. } => None,
        };
        feature_operands(
            g,
            &t.quantity,
            at.inputs
                .iter()
                .enumerate()
                .map(|(k, &n)| (Ref::Input(k), n)),
            at.constants
                .iter()
                .enumerate()
                .map(|(k, &n)| (Ref::Constant(k), n)),
            at.results(),
            |r, mut operand, value| {
                if is_rejected(g, operand.node) {
                    return None;
                }
                if let Some(x) = extra {
                    operand.feats.extend(x(operand.node));
                }
                Some((r, operand, value.clone()))
            },
        )
    }
}

impl Transform for InvokeTransform<'_> {
    fn kind(&self) -> Kind {
        Kind::Invoke
    }

    fn scorer(&self) -> &dyn Scorer {
        match &self.binding {
            Binding::Counted { address, .. } => *address,
            Binding::Exhaustive { scorer, .. } => *scorer,
        }
    }

    fn propose(
        &self,
        g: &Graph,
        t: &CycleTypes,
        at: &Partial,
        b: &StepBounds,
        allowance: u64,
    ) -> Result<Proposed, TransformError> {
        // A binding can produce many operand tuples for the same offer.
        // Validate and identify it once before consulting any scorer.
        let offers: Vec<_> = self
            .caps
            .iter()
            .map(Invocable::checked_offer)
            .collect::<Result<_, _>>()?;
        at.check_operands(g)?;
        let (address, bind) = match &self.binding {
            Binding::Counted { address, bind, .. } => (address, *bind),
            Binding::Exhaustive { .. } => return self.exhaustive(g, t, at, &offers),
        };
        let what = Scored::Proposal {
            at,
            ops: self.caps.len(),
        };
        let address = score_checked(*address, g, t, what)?;
        let ops = self.operands(g, t, at);
        if ops.len() > b.invoke.max_operands {
            return Err(LimitError::Operands {
                found: ops.len(),
                limit: b.invoke.max_operands,
            }
            .into());
        }
        let e = Enumerate {
            top_caps: b.invoke.top_caps,
            max_bindings: b.invoke.max_bindings,
            bindings: b.invoke.bindings,
            require: None,
            allowance,
        };
        let operands: Vec<Operand> = ops.iter().map(|(_, o, _)| o.clone()).collect();
        let values: Vec<Value> = ops.iter().map(|(_, _, v)| v.clone()).collect();
        let found = candidates(&offers, &address, bind, &operands, &values, &e, self.alu)?;
        let refs = |n: NodeId| {
            (ops.iter())
                .find(|(_, o, _)| o.node == n)
                .map(|(r, _, _)| *r)
                .expect("an operand node")
        };
        let proposals = (found.found.into_iter())
            .map(|(c, log_prob)| Proposal {
                kind: Kind::Invoke,
                op: self.caps[c.cap].id,
                offer: Some(offers[c.cap].id()),
                operands: c.operands.iter().map(|&n| refs(n)).collect(),
                log_prob,
            })
            .collect();
        Ok(Proposed {
            proposals,
            work: found.work,
            spent: found.spent,
            unexamined: found.unexamined,
        })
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
        let invalid = StepRefusal::invalid;
        at.check_operands(g).map_err(|err| match err {
            super::ScorerError::Eligibility(e) => {
                StepRefusal::new(RefusalReason::Undecided(Undecided::Eligibility(e)))
            }
            super::ScorerError::IneligibleResult { node } => {
                StepRefusal::new(RefusalReason::Undecided(Undecided::IneligibleResult {
                    node,
                }))
            }
            super::ScorerError::NotCurrent { node, cause } => {
                StepRefusal::new(RefusalReason::Undecided(Undecided::NotCurrent {
                    node,
                    cause,
                }))
            }
            other => invalid(&other.to_string()),
        })?;
        let offer = p
            .offer
            .ok_or_else(|| invalid("missing or changed capability offer"))?;
        let cap = self
            .caps
            .iter()
            .find(|c| c.id == p.op && c.offer_id() == Some(offer))
            .ok_or_else(|| invalid("missing or changed capability offer"))?;
        let validated = cap.validated().map_err(|e| invalid(&e.to_string()))?;
        if p.kind != Kind::Invoke || p.operands.len() != cap.arity() {
            return Err(invalid("invalid invocation proposal"));
        }
        let nodes: Vec<NodeId> = (p.operands.iter())
            .map(|r| {
                at.node(r)
                    .ok_or_else(|| invalid("an operand the derivation does not have"))
            })
            .collect::<Result<_, _>>()?;
        let depth = at.depth() + 1;
        let level = match &self.binding {
            Binding::Exhaustive { .. } => Some(Value::int(
                i64::try_from(depth).map_err(|_| StepRefusal::new(RefusalReason::Range))?,
            )),
            Binding::Counted { .. } => None,
        };
        let prov = crate::quantity::supplied::provenance(cap)
            .map_err(|e| StepRefusal::new(RefusalReason::Invalid(e)))?;
        let args: Vec<Value> = (nodes.iter())
            .map(|&n| {
                (g.attr(n, t.quantity.value).cloned())
                    .ok_or_else(|| invalid("an operand without a value"))
            })
            .collect::<Result<_, _>>()?;

        // Domain admission is a condition of use even when nothing executes.
        let admitted = match &cap.contract {
            Some(plan) => plan.contract.admit(&args).is_ok(),
            None => args.iter().all(|v| cap.domain.admits(v)),
        };
        if !admitted {
            return Err(invalid(REFUSED_ARGUMENTS));
        }
        let held = equivalent_where(
            |n, v| cap.reuse_check(g, n, &args, v),
            g,
            t,
            &prov,
            &nodes,
            level.as_ref(),
        )?;
        if let Some((n, value)) = held.and_then(|n| g.attr(n, t.quantity.value).map(|v| (n, v))) {
            // held to this read's bounds on the value, as a fresh Result is: the ALU's result bits and the caller's
            // result bound. Not to the execution's (steps, work bits): nothing executes.
            if cap.exceeds_result(self.alu, value) {
                return Err(StepRefusal::new(RefusalReason::Bound));
            }
            if let Binding::Exhaustive { bound: Some(b), .. } = &self.binding {
                if b.exceeds(value, depth) {
                    return Err(StepRefusal::new(RefusalReason::ResultBound));
                }
            }
            return Ok(Applied {
                results: vec![n],
                event: None,
                work: 0,
                reused: true,
            });
        }
        let applied = validated.apply_outcome(&args, self.alu, allowance);
        let used = applied.steps;
        let refuse = |reason| StepRefusal { reason, work: used };
        // the one refusal rule (Invocable::classify), read as the driver's reasons
        let value = match cap.classify(applied, allowance) {
            Classified::Value(v) => v,
            Classified::Spent => return Err(refuse(RefusalReason::Spent)),
            Classified::StepBound | Classified::ExecBound => {
                return Err(refuse(RefusalReason::Bound))
            }
            Classified::Refused => {
                return Err(refuse(RefusalReason::Invalid(REFUSED_ARGUMENTS.into())))
            }
        };
        if let Binding::Exhaustive { bound: Some(b), .. } = &self.binding {
            if b.exceeds(&value, depth) {
                return Err(refuse(RefusalReason::ResultBound));
            }
        }
        let types = (t.quantity.value, t.quantity.derived_from);
        // the Result, its value, its sources and (exhaustive binding) its level: one checked write
        let evidence = cap.check_write(&args, &value);
        let mut w = crate::quantity::graph::result_writes(g, types, value, &nodes, prov);
        w.push(Invocable::producer(offer));
        w.extend(evidence);
        if let Some(level) = level {
            w.push(crate::cycle::GraphWrite::Attr {
                at: crate::cycle::Place::New(0),
                name: g.types.name(t.quantity.level).to_string(),
                value: level,
            });
        }
        let applied =
            crate::cycle::apply_writes(g, None, &w).map_err(|e| refuse(RefusalReason::Write(e)))?;
        let n = applied.nodes[0].1;
        Ok(Applied {
            results: vec![n],
            event: None,
            work: used,
            reused: false,
        })
    }
}

/// The message of an application the capability refused (outside its domain, a contract or execution refusal).
pub const REFUSED_ARGUMENTS: &str = "the capability refused its arguments";

impl InvokeTransform<'_> {
    /// [`Binding::Exhaustive`]'s proposals for `at` (see there), in its order; each with log-probability 0 (scored
    /// after execution).
    fn exhaustive(
        &self,
        g: &Graph,
        t: &CycleTypes,
        at: &Partial,
        offers: &[crate::invoke::CheckedOffer<'_>],
    ) -> Result<Proposed, TransformError> {
        let n = at.inputs.len();
        if let Some(&x) = at
            .inputs
            .iter()
            .find(|&&x| g.attr(x, t.quantity.value).is_none())
        {
            return Err(TransformError::InputWithoutValue(x));
        }
        if let Some(c) = self.caps.iter().find(|c| c.arity() != 2) {
            return Err(DefinitionError::NotBinary {
                name: c.name.clone(),
            }
            .into());
        }
        let step = |operands: Vec<Ref>, i: usize| Proposal {
            kind: Kind::Invoke,
            op: self.caps[i].id,
            offer: Some(offers[i].id()),
            operands,
            log_prob: 0.0,
        };
        let mut out = Vec::new();
        match at.steps.last() {
            None => {
                for i in 0..n {
                    for k in (0..n).filter(|&k| k != i) {
                        for c in 0..self.caps.len() {
                            out.push(step(vec![Ref::Input(i), Ref::Input(k)], c));
                        }
                    }
                }
            }
            Some(_) => {
                let last = Ref::Step {
                    step: at.steps.len() - 1,
                    output: 0,
                };
                let used: Vec<usize> = (at.steps.iter())
                    .flat_map(|s| s.step.operands.iter())
                    .filter_map(|r| match r {
                        Ref::Input(i) => Some(*i),
                        _ => None,
                    })
                    .collect();
                for k in (0..n).filter(|k| !used.contains(k)) {
                    for c in 0..self.caps.len() {
                        out.push(step(vec![last, Ref::Input(k)], c));
                        out.push(step(vec![Ref::Input(k), last], c));
                    }
                }
            }
        }
        Ok(Proposed::free(out))
    }
}

#[cfg(test)]
#[path = "invoke_tests.rs"]
mod tests;
