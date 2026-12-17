//! The invoke transform: an operation of the capability library (a supplied operation or an acquired capability,
//! one identity: its content id) called on bound operands, executed exactly, its value written as a Result node.
//! How operands are bound is the transform's data ([`Binding`]): counted binding ([`crate::invoke::invoke_step`]'s
//! logic: address, arity/domain/definedness filter, a bind table) or exhaustive binding (the numeric read's
//! derivations).

use super::types::*;
use super::{check_scores, is_rejected};
use crate::invoke::enumerate::{candidates, Enumerate};
use crate::invoke::{is_constant, BindTable, Invocable, Operand};
use crate::quantity::graph::write_result;
use qlm_alu::{Alu, Value};
use qlm_program::contract::{Limit, Outcome};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;
use std::cell::RefCell;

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
        address: Scorer<'a>,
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
        scorer: &'a RefCell<dyn AppliedScorer + 'a>,
    },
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

impl InvokeTransform<'_> {
    /// The derivation's operands with a value, as `invoke::operands` features them: inputs (`kind:quantity`,
    /// `rank:<i>` among the inputs with a value), constants (`kind:constant`, `constant:<v>`), its own Results
    /// (`kind:result`, `rank:result`); each with its reference and value.
    fn operands(&self, g: &Graph, t: &CycleTypes, at: &Partial) -> Vec<(Ref, Operand, Value)> {
        let v = t.quantity.value;
        let extra = match &self.binding {
            Binding::Counted { extra, .. } => *extra,
            Binding::Exhaustive { .. } => None,
        };
        let mut out = Vec::new();
        let mut push = |r: Ref, n: NodeId, mut feats: Vec<String>| {
            if let (Some(val), false) = (g.attr(n, v), is_rejected(g, n)) {
                if let Some(x) = extra {
                    feats.extend(x(n));
                }
                out.push((r, Operand { node: n, feats }, val.clone()));
            }
        };
        let mut rank = 0;
        for (k, &n) in at.inputs.iter().enumerate() {
            if g.attr(n, v).is_some() && !is_constant(g, n) {
                push(
                    Ref::Input(k),
                    n,
                    vec!["kind:quantity".into(), format!("rank:{rank}")],
                );
                rank += 1;
            } else if let (Some(val), true) = (g.attr(n, v), is_constant(g, n)) {
                let f = vec!["kind:constant".into(), format!("constant:{val}")];
                push(Ref::Input(k), n, f);
            }
        }
        for (c, &n) in at.constants.iter().enumerate() {
            if let Some(val) = g.attr(n, v) {
                let f = vec!["kind:constant".into(), format!("constant:{val}")];
                push(Ref::Constant(c), n, f);
            }
        }
        for (r, n) in at.results() {
            push(r, n, vec!["kind:result".into(), "rank:result".into()]);
        }
        out
    }
}

impl Transform for InvokeTransform<'_> {
    fn kind(&self) -> Kind {
        Kind::Invoke
    }

    fn propose(
        &self,
        g: &Graph,
        t: &CycleTypes,
        at: &Partial,
        b: &StepBounds,
        allowance: u64,
    ) -> Result<Proposed, String> {
        let (address, bind) = match &self.binding {
            Binding::Counted { address, bind, .. } => (address, *bind),
            Binding::Exhaustive { .. } => return self.exhaustive(g, t, at),
        };
        let address = address(g, at)?;
        check_scores(&address, self.caps.len(), "capabilities")?;
        for c in self.caps {
            c.check()?;
        }
        let ops = self.operands(g, t, at);
        if ops.len() > b.invoke.max_operands {
            return Err(format!(
                "{} operands, at most {}",
                ops.len(),
                b.invoke.max_operands
            ));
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
        let found = candidates(self.caps, &address, bind, &operands, &values, &e, self.alu)?;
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
                operands: c.operands.iter().map(|&n| refs(n)).collect(),
                log_prob,
            })
            .collect();
        Ok(Proposed {
            proposals,
            work: found.work,
            spent: found.spent,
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
        let cap = (self.caps.iter())
            .find(|c| c.id == p.op)
            .ok_or_else(|| invalid("no capability with the proposal's id"))?;
        let nodes: Vec<NodeId> = (p.operands.iter())
            .map(|r| {
                at.node(r)
                    .ok_or_else(|| invalid("an operand the derivation does not have"))
            })
            .collect::<Result<_, _>>()?;
        let args: Vec<Value> = (nodes.iter())
            .map(|&n| {
                (g.attr(n, t.quantity.value).cloned())
                    .ok_or_else(|| invalid("an operand without a value"))
            })
            .collect::<Result<_, _>>()?;
        let applied = cap.apply_outcome(&args, self.alu, allowance);
        let used = applied.steps;
        let refuse = |reason| StepRefusal { reason, work: used };
        let value = match &applied.outcome {
            Outcome::Success(v) if v.len() == 1 => v.first().cloned(),
            _ => None,
        };
        let Some(value) = value else {
            return Err(refuse(refusal(cap, &applied, allowance)));
        };
        let depth = at.depth() + 1;
        if let Binding::Exhaustive { bound: Some(b), .. } = &self.binding {
            if b.exceeds(&value, depth) {
                return Err(refuse(RefusalReason::Invalid(
                    "beyond the result bound".into(),
                )));
            }
        }
        let prov = crate::quantity::supplied::provenance(cap)
            .map_err(|e| refuse(RefusalReason::Invalid(e)))?;
        let types = (t.quantity.value, t.quantity.derived_from);
        let state = |e| refuse(RefusalReason::State(e));
        let n = write_result(g, types, value, &nodes, prov).map_err(state)?;
        if let Binding::Exhaustive { .. } = &self.binding {
            let level = Value::int(
                i64::try_from(depth)
                    .map_err(|_| refuse(RefusalReason::Invalid("a depth past i64".into())))?,
            );
            g.set_attr(n, t.quantity.level, level).map_err(state)?;
        }
        Ok(Applied {
            results: vec![n],
            event: None,
            work: used,
        })
    }

    fn score_applied(
        &self,
        g: &Graph,
        t: &CycleTypes,
        children: &[&Partial],
    ) -> Result<Vec<f64>, String> {
        match &self.binding {
            Binding::Exhaustive { scorer, .. } => scorer.borrow_mut().score(g, t, children),
            Binding::Counted { .. } => Err("a counted invoke step scores at proposal".into()),
        }
    }
}

/// Why an application that gave no value is refused: the step bound reached with less than the program's work left
/// is the driver's account running out (Spent); the step bound otherwise, or the ALU's result or work bits, is a
/// caller's execution bound (Bound); anything else (outside the domain, a contract or execution refusal) is Invalid.
fn refusal(cap: &Invocable, applied: &crate::invoke::Application, allowance: u64) -> RefusalReason {
    let limit = cap.work.min(allowance);
    let steps = match (&applied.outcome, applied.contract) {
        (Outcome::OutsideDomain { .. }, None) => false,
        (_, None) => applied.steps >= limit,
        (o, Some(_)) => matches!(o, Outcome::Exhausted(Limit::TotalSteps)),
    };
    let bits = matches!(
        applied.outcome,
        Outcome::Exhausted(Limit::ResultBits | Limit::WorkBits)
    );
    match (steps, bits) {
        (true, _) if allowance < cap.work => RefusalReason::Spent,
        (true, _) | (_, true) => RefusalReason::Bound,
        _ => RefusalReason::Invalid("the capability refused its arguments".into()),
    }
}

impl InvokeTransform<'_> {
    /// [`Binding::Exhaustive`]'s proposals for `at` (see there), in its order; each with log-probability 0 (scored
    /// after execution).
    fn exhaustive(&self, g: &Graph, t: &CycleTypes, at: &Partial) -> Result<Proposed, String> {
        let n = at.inputs.len();
        if let Some(&x) = at
            .inputs
            .iter()
            .find(|&&x| g.attr(x, t.quantity.value).is_none())
        {
            return Err(format!("input {x} has no value"));
        }
        if let Some(c) = self.caps.iter().find(|c| c.arity() != 2) {
            return Err(format!(
                "{}: exhaustive binding takes binary operations",
                c.name
            ));
        }
        let step = |operands: Vec<Ref>, op| Proposal {
            kind: Kind::Invoke,
            op,
            operands,
            log_prob: 0.0,
        };
        let mut out = Vec::new();
        match at.steps.last() {
            None => {
                for i in 0..n {
                    for k in (0..n).filter(|&k| k != i) {
                        for c in self.caps {
                            out.push(step(vec![Ref::Input(i), Ref::Input(k)], c.id));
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
                    for c in self.caps {
                        out.push(step(vec![last, Ref::Input(k)], c.id));
                        out.push(step(vec![Ref::Input(k), last], c.id));
                    }
                }
            }
        }
        Ok(Proposed::free(out))
    }
}
