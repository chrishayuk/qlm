//! The invoke transform: an acquired capability called on bound operands, [`crate::invoke::invoke_step`]'s logic
//! (address, arity/domain/definedness filter, counted binding, exact execution, a Result node) as a step kind.

use super::types::*;
use super::{check_scores, is_rejected};
use crate::invoke::enumerate::{candidates, Enumerate};
use crate::invoke::{is_constant, BindTable, Invocable, Operand};
use crate::quantity::graph::write_result;
use qlm_alu::{Alu, Value};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, ModelRef, Provenance};

/// Capabilities as a step kind. `address` scores `caps` (one log-score each, −∞ masks); `bind` is indexed by
/// position in `caps`, as for `invoke_step`; `extra` adds binding features to an operand node.
pub struct InvokeTransform<'a> {
    pub caps: &'a [Invocable],
    pub address: Scorer<'a>,
    pub bind: &'a BindTable,
    pub alu: &'a Alu,
    pub extra: Option<&'a dyn Fn(NodeId) -> Vec<String>>,
}

impl InvokeTransform<'_> {
    /// The derivation's operands with a value, as `invoke::operands` features them: inputs (`kind:quantity`,
    /// `rank:<i>` among the inputs with a value), constants (`kind:constant`, `constant:<v>`), its own Results
    /// (`kind:result`, `rank:result`); each with its reference and value.
    fn operands(&self, g: &Graph, t: &CycleTypes, at: &Partial) -> Vec<(Ref, Operand, Value)> {
        let v = t.quantity.value;
        let mut out = Vec::new();
        let mut push = |r: Ref, n: NodeId, mut feats: Vec<String>| {
            if let (Some(val), false) = (g.attr(n, v), is_rejected(g, n)) {
                if let Some(x) = self.extra {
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
        let address = (self.address)(g, at)?;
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
        let found = candidates(
            self.caps, &address, self.bind, &operands, &values, &e, self.alu,
        )?;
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
        let (value, bound, used) = cap.apply_within(&args, self.alu, allowance);
        let Some(value) = value else {
            let reason = if bound && allowance < cap.work {
                RefusalReason::Spent
            } else {
                RefusalReason::Invalid("the capability refused its arguments".into())
            };
            return Err(StepRefusal { reason, work: used });
        };
        let prov = Provenance {
            mode: Mode::Acquired,
            by: Some(ModelRef(cap.id.bytes())),
            op: cap.name.clone(),
        };
        let types = (t.quantity.value, t.quantity.derived_from);
        let n = write_result(g, types, value, &nodes, prov).map_err(|e| StepRefusal {
            reason: RefusalReason::State(e),
            work: used,
        })?;
        Ok(Applied {
            results: vec![n],
            event: None,
            work: used,
        })
    }
}
