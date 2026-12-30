//! One step of the cycle: address capabilities, bind them to operands, execute, write.

use super::constant::is_constant;
use crate::cycle::selection::{is_eligible, EligibilityError};
use crate::cycle::DefinitionError;
use crate::quantity::graph::QuantityTypes;
use crate::quantity::{Domain, Transform};
use crate::slots::is_current;
use crate::slots::versions::is_state_node;
use crate::state::NodeId;
use crate::state::{Graph, NodeKind};
#[cfg(test)]
use crate::state::{Mode, Provenance};
use qlm_alu::{Alu, Value};
use qlm_program::capability::Id;
use qlm_program::contract::{ContractId, Limit, Outcome, Plan};
use qlm_program::exec::{call_checked_under, call_one, BitLimits, Remembered, Work};
use qlm_program::graph::Operation;
use std::sync::Arc;

/// A capability offered to the cycle (and to the derivation enumeration, `crate::quantity::DeriveConfig`): its
/// identity, program, declared domain and every bound, stated by the caller. It is applied only to arguments in its
/// declared domain (where it was acquired and checked); outside it the application is refused, never guessed. The
/// identity is checked ([`Invocable::check`]): it must be the program's own content id, since it is the provenance
/// written on results.
#[derive(Clone, Debug, PartialEq)]
pub struct Invocable {
    pub id: Id,
    pub name: String,
    /// One output; any number of inputs.
    pub op: Operation,
    pub domain: Domain,
    /// Steps one execution may use.
    pub work: u64,
    pub store_bits: u64,
    /// The execution contract every application is held to (`qlm_program::contract`), resolved for this program.
    /// `None`: unchecked, guarded by `domain` alone (research; a session's record says so).
    pub contract: Option<Arc<Plan>>,
}

/// One application, classified by the one refusal rule ([`Invocable::classify`]).
#[derive(Clone, Debug, PartialEq)]
pub enum Classified {
    /// It gave one value.
    Value(Value),
    /// The step bound stopped it with less than the program's work allowed: the caller's account ran out.
    Spent,
    /// The program's own step bound stopped it.
    StepBound,
    /// A declared execution bound other than the step budget refused it: the ALU's result or work bits, the
    /// store's size or cell capacity, a step trace's budget, or (checked) the per-call step allowance its contract
    /// declares. A larger bound might give a
    /// value, so the cycle counts it as a cut, never as an evaluation.
    ExecBound,
    /// The program's answer on these arguments: outside its domain or contract, undefined, a malformed call, an
    /// execution failure that is not a bound, or not one value. Evaluated, not cut.
    Refused,
}

/// One application of a capability: its outcome, the steps it cost, and whether a contract was enforced.
#[derive(Clone, Debug, PartialEq)]
pub struct Applied {
    /// With a contract: the checked call's outcome. Without: success, "outside domain" (the declared
    /// [`Domain`]; the first argument outside it), or the execution error's outcome.
    pub outcome: Outcome,
    pub steps: u64,
    /// The contract enforced (`None`: unchecked).
    pub contract: Option<ContractId>,
}

impl Invocable {
    pub fn check(&self) -> Result<(), DefinitionError> {
        self.check_memory(qlm_program::graph::Memory::None)
    }

    pub(super) fn check_memory(
        &self,
        memory: qlm_program::graph::Memory,
    ) -> Result<(), DefinitionError> {
        let name = || self.name.clone();
        if self.op.outputs.len() != 1 || self.op.inputs.is_empty() || !self.op.is_valid() {
            return Err(DefinitionError::CapabilityShape { name: name() });
        }
        if self.op.memory != memory {
            return Err(DefinitionError::ReadsMemory { name: name() });
        }
        match qlm_program::capability::id(&self.op) {
            Ok(id) if id == self.id => {}
            _ => return Err(DefinitionError::ContentId { name: name() }),
        }
        match &self.contract {
            Some(p) if !p.matches(&self.op) => {
                Err(DefinitionError::ForeignContract { name: name() })
            }
            _ => Ok(()),
        }
    }
    pub fn arity(&self) -> usize {
        self.op.inputs.len()
    }
    /// op(args) exactly, or None outside the domain, on failure, or past the work bound. The second value is
    /// true when the failure was the work bound (a resource refusal, as the ALU's).
    pub fn apply(&self, args: &[Value], alu: &Alu) -> (Option<Value>, bool) {
        let (v, spent, _) = self.apply_counted(args, alu);
        (v, spent)
    }

    /// [`Invocable::apply`], with the steps the execution used (0 outside the domain).
    pub fn apply_counted(&self, args: &[Value], alu: &Alu) -> (Option<Value>, bool, u64) {
        self.apply_within(args, alu, u64::MAX)
    }

    /// [`Invocable::apply_counted`] with at most `allowance` steps (the execution's bound is
    /// `min(work, allowance)`). The second value is true when the bound stopped it; when `allowance < work`,
    /// that was the allowance.
    pub fn apply_within(
        &self,
        args: &[Value],
        alu: &Alu,
        allowance: u64,
    ) -> (Option<Value>, bool, u64) {
        self.as_value(self.apply_outcome(args, alu, allowance), allowance)
    }

    pub(super) fn as_value(&self, applied: Applied, allowance: u64) -> (Option<Value>, bool, u64) {
        let steps = applied.steps;
        match self.classify(applied, allowance) {
            Classified::Value(v) => (Some(v), false, steps),
            Classified::Spent | Classified::StepBound => (None, true, steps),
            Classified::ExecBound | Classified::Refused => (None, false, steps),
        }
    }

    /// THE refusal rule of an application (every caller classifies through it: [`Self::apply_within`], the cycle's
    /// invoke transform). One value is a value. Otherwise, in this order:
    /// - a tighter checked contract (including a subcall) stopped execution before
    ///   the shared limit (`ExecBound`);
    /// - the shared step budget stopped execution with `allowance < work` (`Spent`);
    /// - the step bound otherwise: the program's own bound (`StepBound`);
    /// - any other declared limit (the ALU's result or work bits, the store's size or cells, a trace's budget, a
    ///   contract's per-call step allowance): an execution bound (`ExecBound`);
    /// - the program's answer otherwise (outside the domain or contract, undefined, a malformed call, an execution
    ///   failure that is not a limit, not one value): `Refused`.
    ///
    /// The match names every outcome and every limit, so a new one must be classified before this compiles.
    pub fn classify(&self, applied: Applied, allowance: u64) -> Classified {
        // A bit limit or a malformed call can coincide with the last
        // permitted step. A checked subcall can also report TotalSteps
        // while the enclosing account still has room. Only cut the search
        // when the typed outcome AND consumed steps exhaust that account.
        match applied.outcome {
            Outcome::Success(mut v) if v.len() == 1 => {
                Classified::Value(v.pop().expect("one value"))
            }
            Outcome::Exhausted(Limit::TotalSteps) if applied.steps < self.work.min(allowance) => {
                Classified::ExecBound
            }
            Outcome::Exhausted(Limit::TotalSteps) if allowance < self.work => Classified::Spent,
            Outcome::Exhausted(Limit::TotalSteps) => Classified::StepBound,
            Outcome::Exhausted(
                Limit::ResultBits
                | Limit::WorkBits
                | Limit::StoreBits
                | Limit::StoreCells
                | Limit::TraceBits
                | Limit::OwnSteps,
            ) => Classified::ExecBound,
            Outcome::Success(_)
            | Outcome::NoContract
            | Outcome::Malformed(_)
            | Outcome::OutsideDomain { .. }
            | Outcome::Undefined
            | Outcome::Failed(_) => Classified::Refused,
        }
    }

    /// One application within `min(work, allowance)` steps, with its outcome told apart.
    /// - **With a contract:** the checked executor ([`qlm_program::exec::call_checked_under`]): the arguments are
    ///   checked against the contract before any step, nested calls are held to the contracts it names, and the
    ///   limits in force are the smaller of the contract's and this capability's (`alu`, `store_bits`, the steps).
    ///   The declared `domain` is not consulted: the contract is the domain.
    /// - **Without:** the unchecked executor, guarded by `domain` (exactly what it did before contracts).
    pub fn apply_outcome(&self, args: &[Value], alu: &Alu, allowance: u64) -> Applied {
        let Ok(cap) = self.validated() else {
            return Applied {
                outcome: Outcome::of_error(&qlm_program::exec::ExecError::Operation),
                steps: 0,
                contract: None,
            };
        };
        cap.apply_outcome(args, alu, allowance)
    }

    pub(crate) fn validated(&self) -> Result<Validated<'_>, DefinitionError> {
        self.check()?;
        Ok(Validated(self))
    }

    pub(crate) fn checked_offer(&self) -> Result<CheckedOffer<'_>, DefinitionError> {
        let capability = self.validated()?;
        let id = self
            .offer_id()
            .ok_or_else(|| DefinitionError::CapabilityShape {
                name: self.name.clone(),
            })?;
        Ok(CheckedOffer { capability, id })
    }

    /// A move or load can return a value without an arithmetic instruction.
    /// Block admission bounds each fresh and retained answer. At the
    /// program layer these bit limits constrain single ALU operations.
    /// A checked subroutine can transport a larger operand without
    /// arithmetic. It cannot publish it here as an admissible result.
    pub(crate) fn exceeds_result(&self, alu: &Alu, value: &Value) -> bool {
        let bits = value.bits();
        alu.limits().result_bits().is_some_and(|max| bits > max)
            || self
                .contract
                .as_ref()
                .is_some_and(|p| bits > p.contract.limits.result_bits)
    }
}

/// An immutable borrow that has passed the shape, program and plan checks.
/// Validate once per proposal, even when it admits many operand tuples.
pub(crate) struct Validated<'a>(&'a Invocable);

pub(crate) struct CheckedOffer<'a> {
    capability: Validated<'a>,
    id: Id,
}

impl CheckedOffer<'_> {
    pub(super) fn capability(&self) -> &Validated<'_> {
        &self.capability
    }
    pub(crate) fn id(&self) -> Id {
        self.id
    }
}

impl std::ops::Deref for Validated<'_> {
    type Target = Invocable;
    fn deref(&self) -> &Self::Target {
        self.0
    }
}

impl Validated<'_> {
    pub(crate) fn apply_outcome(&self, args: &[Value], alu: &Alu, allowance: u64) -> Applied {
        let limit = self.work.min(allowance);
        let mut w = Work::new(limit);
        let mut a = if let Some(plan) = &self.contract {
            let l = alu.limits();
            let caller = BitLimits {
                result_bits: l.result_bits().unwrap_or(u64::MAX),
                work_bits: l.work_bits().unwrap_or(u64::MAX),
                store_bits: self.store_bits,
            };
            // nothing is remembered between applications: a derivation's reuse is the caller's to arrange
            let r = call_checked_under(
                &self.op,
                plan,
                args,
                caller,
                &mut Remembered::new(0),
                &mut w,
            );
            Applied {
                outcome: r.outcome,
                steps: r.logical_steps,
                contract: Some(r.contract),
            }
        } else if let Some(argument) = args.iter().position(|a| !self.domain.admits(a)) {
            return Applied {
                outcome: Outcome::OutsideDomain { argument },
                steps: 0,
                contract: None,
            };
        } else {
            let outcome = match call_one(&self.op, args, alu, self.store_bits, None, &mut w) {
                Ok(v) => Outcome::Success(vec![v]),
                Err(e) => Outcome::of_error(&e),
            };
            Applied {
                outcome,
                steps: w.used,
                contract: None,
            }
        };
        if matches!(&a.outcome,Outcome::Success(out) if out.iter().any(|v| self.exceeds_result(alu,v)))
        {
            a.outcome = Outcome::Exhausted(Limit::ResultBits);
        }
        a
    }
}

impl Invocable {
    /// The transformation a derivation records for it.
    pub fn transform(&self) -> Transform {
        Transform::Capability {
            id: self.id,
            name: self.name.clone(),
        }
    }
}

/// How a capability's input slots may be filled from the operands (engine requirement R11a).
///
/// Bindings are enumerated in lexicographic order of operand indices (slot 0 most significant), and
/// `max_bindings` bounds the number enumerated per capability in either mode; enumeration past it is refused.
/// - `Distinct`: k-permutations of distinct operands (n!/(n-k)! bindings); a k-input capability needs k operands.
/// - `WithRepetition`: every k-tuple, an operand in several slots (n^k bindings), so `square = multiply(x, x)` and
///   `double = add(x, x)` are expressible; one operand suffices. The distinct tuples come in the same relative
///   order as under `Distinct` (both are lexicographic), the repeated ones interleaved in their lexicographic place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bindings {
    Distinct,
    WithRepetition,
}

/// A node a capability may read, with the features binding scores it by.
#[derive(Clone, Debug, PartialEq)]
pub struct Operand {
    pub node: NodeId,
    pub feats: Vec<String>,
}

/// One whole-graph operand population for invocation, features and addressing.
pub(crate) struct OperandNodes {
    pub inputs: Vec<NodeId>,
    pub constants: Vec<NodeId>,
    pub results: Vec<NodeId>,
}

pub(crate) fn operand_nodes(
    g: &Graph,
    t: &QuantityTypes,
) -> Result<OperandNodes, EligibilityError> {
    let (constants, inputs) = g
        .nodes_of(NodeKind::Quantity)
        .into_iter()
        .filter(|&n| g.attr(n, t.value).is_some() && is_current(g, n) && !is_state_node(g, n))
        .partition(|&n| is_constant(g, n));
    let mut results = Vec::new();
    for n in g.nodes_of(NodeKind::Result) {
        if g.attr(n, t.value).is_some() && is_eligible(g, n)? {
            results.push(n);
        }
    }
    Ok(OperandNodes {
        inputs,
        constants,
        results,
    })
}

/// Operand nodes of the graph carrying a value, in three groups, each in node order:
/// 1. Quantity nodes, features `kind:quantity`, `rank:<i>` (order among these);
/// 2. caller-declared constants ([`super::write_constant`]), features `kind:constant`, `constant:<value>`
///    (they take no rank, so declaring a constant leaves the quantities' features unchanged);
/// 3. Result nodes, features `kind:result`, `rank:result`;
///
/// each followed by `extra(node)`. Only a current node ([`is_current`]) is an operand: not one the cycle's goal test
/// rejected (`crate::cycle::REJECTED`), nor a mention an edit has superseded (it stays readable as history). Nor
/// is an entity's state version (a Quantity node with a `state_of` edge, [`crate::slots::versions::is_state_node`]): entity
/// state is read through effects, not as a problem quantity.
pub fn operands(
    g: &Graph,
    t: &QuantityTypes,
    extra: &dyn Fn(NodeId) -> Vec<String>,
) -> Result<Vec<Operand>, EligibilityError> {
    let nodes = operand_nodes(g, t)?;
    let refs = |n| ((), n);
    Ok(feature_operands(
        g,
        t,
        nodes.inputs.into_iter().map(refs),
        nodes.constants.into_iter().map(refs),
        nodes.results.into_iter().map(refs),
        |_, mut operand, _| {
            operand.feats.extend(extra(operand.node));
            Some(operand)
        },
    ))
}

/// The caller supplies the visible population and its references. Keep
/// duplicate occurrences and operand order, even for equal values. Only
/// valued, nonconstant inputs take a rank. A caller filtering a rejected
/// operand must keep later ranks and must never request its extra features.
pub(crate) fn feature_operands<R, T>(
    g: &Graph,
    t: &QuantityTypes,
    inputs: impl IntoIterator<Item = (R, NodeId)>,
    constants: impl IntoIterator<Item = (R, NodeId)>,
    results: impl IntoIterator<Item = (R, NodeId)>,
    mut emit: impl FnMut(R, Operand, &Value) -> Option<T>,
) -> Vec<T> {
    let mut out = Vec::new();
    let mut rank = 0;
    let values = |(r, n)| g.attr(n, t.value).map(|v| (r, n, v));
    let constant = |v: &Value| vec!["kind:constant".into(), format!("constant:{v}")];
    let mut push = |r, node, v: &Value, feats: Vec<String>| {
        if let Some(item) = emit(r, Operand { node, feats }, v) {
            out.push(item);
        }
    };
    for (r, n, v) in inputs.into_iter().filter_map(values) {
        let features = if is_constant(g, n) {
            constant(v)
        } else {
            let f = vec!["kind:quantity".into(), format!("rank:{rank}")];
            rank += 1;
            f
        };
        push(r, n, v, features);
    }
    for (r, n, v) in constants.into_iter().filter_map(values) {
        push(r, n, v, constant(v));
    }
    for (r, n, v) in results.into_iter().filter_map(values) {
        push(r, n, v, vec!["kind:result".into(), "rank:result".into()]);
    }
    out
}

/// Counts and value kinds follow the live operand set used by invocation.
/// Unlike raw node counts, these exclude valueless, rejected or superseded
/// quantities and stale results. Tables fitted on such graphs may therefore score differently.
/// Counts are capped. Constants and entity state versions are excluded.
pub fn state_features(g: &Graph, t: &QuantityTypes) -> Result<Vec<String>, EligibilityError> {
    let nodes = operand_nodes(g, t)?;
    Ok(state_features_of(g, t, &nodes.inputs, &nodes.results))
}

/// [`state_features`] over given nodes: `quantities` (the problem's quantities, constants excluded) and `results`.
/// The capability address ([`crate::capability_address`]) reads it over one derivation's operands.
pub fn state_features_of(
    g: &Graph,
    t: &QuantityTypes,
    quantities: &[NodeId],
    results: &[NodeId],
) -> Vec<String> {
    let mut f = vec![
        format!("state:quantities={}", quantities.len().min(4)),
        format!("state:results={}", results.len().min(2)),
    ];
    let vals = (quantities.iter().chain(results)).filter_map(|&n| g.attr(n, t.value));
    let (mut b, mut ratio) = (false, false);
    for v in vals {
        match v {
            Value::Bool(_) => b = true,
            Value::Rat(_) => ratio = true,
            _ => {}
        }
    }
    if b {
        f.push("state:bool-values".into());
    }
    if ratio {
        f.push("state:ratio-values".into());
    }
    f
}

#[cfg(test)]
#[test]
fn visible_operands_rank_before_filtering_and_keep_occurrences() {
    let mut g = Graph::new();
    g.set_state_budgets(crate::state::StateBudgets {
        max_nodes: 12,
        max_edges: 8,
        max_dense_values: 0,
    });
    let t = QuantityTypes::intern(&mut g);
    let mut add = |kind| {
        g.add_node(
            kind,
            Provenance {
                mode: Mode::Supplied,
                by: None,
                op: "test".into(),
            },
        )
        .unwrap()
    };
    let a = add(NodeKind::Quantity);
    let b = add(NodeKind::Quantity);
    let missing = add(NodeKind::Quantity);
    let result = add(NodeKind::Result);
    let v = Value::Bool(true);
    for n in [a, b, result] {
        g.set_attr(n, t.value, v.clone()).unwrap();
    }
    let constant = super::constant::write_constant(&mut g, &t, v.clone()).unwrap();
    let got = feature_operands(
        &g,
        &t,
        [(0, missing), (1, a), (2, constant), (3, b)],
        [(4, constant)],
        [(5, result)],
        |i, o, value| {
            assert_eq!(value, &v);
            (i != 1).then_some((i, o.node, o.feats))
        },
    );
    assert_eq!(got.len(), 4);
    assert_eq!(got[0].2, ["kind:constant", &format!("constant:{v}")]);
    assert_eq!(
        got[1],
        (3, b, vec!["kind:quantity".into(), "rank:1".into()])
    );
    assert_eq!(got[2].2, got[0].2);
    assert_eq!(got[3].2, ["kind:result", "rank:result"]);
}
