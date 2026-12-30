//! One counted invocation step, driven through the cycle's own transform: propose, then apply each proposal.

use super::alu;
use qlm_alu::Value;
use qlm_block::cycle::{
    Binding, CycleTypes, InvokeBounds, InvokeTransform, Partial, Proposal, StepBounds, StepRefusal,
    Transform, TransformError,
};
use qlm_block::invoke::{BindTable, Bindings, Invocable};
use qlm_block::state::{Graph, NodeId};

/// Program steps one test application may take.
const ALLOWANCE: u64 = 1 << 20;

/// A step's capabilities, the scores and binding table that choose among them, and its bounds.
pub struct Counted<'a> {
    pub caps: &'a [Invocable],
    pub scores: Vec<f64>,
    pub bind: BindTable,
    pub bounds: StepBounds,
}

/// An applied proposal.
#[derive(Clone, Debug, PartialEq)]
pub struct Written {
    /// The capability's place among those offered.
    pub cap: usize,
    pub operands: Vec<NodeId>,
    pub value: Value,
    pub prob: f64,
    /// Its Result node.
    pub node: NodeId,
}

/// A derivation that has taken no step.
pub fn start(inputs: &[NodeId], constants: &[NodeId]) -> Partial {
    Partial {
        inputs: inputs.to_vec(),
        initial: vec![None; inputs.len()],
        constants: constants.to_vec(),
        steps: vec![],
        log_score: 0.0,
    }
}

impl<'a> Counted<'a> {
    pub fn new(caps: &'a [Invocable], scores: Vec<f64>, bind: BindTable) -> Self {
        let mut bounds = super::config(1, 1, Bindings::Distinct).step;
        bounds.invoke = InvokeBounds {
            top_caps: 3,
            max_operands: 8,
            max_bindings: 64,
            bindings: Bindings::Distinct,
        };
        Self {
            caps,
            scores,
            bind,
            bounds,
        }
    }

    /// Every capability alike, and no binding counted.
    pub fn flat(caps: &'a [Invocable], bindings: Bindings) -> Self {
        let mut step = Self::new(caps, vec![0.0; caps.len()], BindTable::new(0.5).unwrap());
        step.bounds.invoke.bindings = bindings;
        step
    }

    fn with<T>(&self, run: impl FnOnce(&InvokeTransform<'_>) -> T) -> T {
        let alu = alu();
        let address = |_: &Graph, _: &Partial| Ok(self.scores.clone());
        run(&InvokeTransform {
            caps: self.caps,
            alu: &alu,
            binding: Binding::Counted {
                address: &address,
                bind: &self.bind,
                extra: None,
            },
        })
    }

    pub fn propose(
        &self,
        g: &Graph,
        t: &CycleTypes,
        at: &Partial,
    ) -> Result<Vec<Proposal>, TransformError> {
        self.with(|step| step.propose(g, t, at, &self.bounds, ALLOWANCE))
            .map(|found| found.proposals)
    }

    pub fn apply(
        &self,
        g: &mut Graph,
        t: &CycleTypes,
        at: &Partial,
        proposal: &Proposal,
    ) -> Result<Written, StepRefusal> {
        let applied = self.with(|step| step.apply(g, t, at, proposal, &self.bounds, ALLOWANCE))?;
        let node = applied.results[0];
        Ok(Written {
            cap: (self.caps.iter())
                .position(|c| c.id == proposal.op)
                .unwrap(),
            operands: (proposal.operands.iter())
                .map(|r| at.node(r).unwrap())
                .collect(),
            value: g.attr(node, t.quantity.value).unwrap().clone(),
            prob: proposal.log_prob.exp(),
            node,
        })
    }

    /// Every proposal applied, most probable first.
    pub fn run(&self, g: &mut Graph, t: &CycleTypes, at: &Partial) -> Vec<Written> {
        let proposals = self.propose(g, t, at).unwrap();
        (proposals.iter())
            .map(|p| self.apply(g, t, at, p).unwrap())
            .collect()
    }
}
