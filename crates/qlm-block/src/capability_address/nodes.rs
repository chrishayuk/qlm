//! Addressing the Capability nodes of a working graph: the candidates (each node resolved through the model's
//! library), the [`Address`] implementation, the cycle's scorer, and the records a cycle's Accepted chains give.

use super::features::{capability_features, StateView};
use super::table::{CapabilityAddress, CapabilityRecord};
use crate::cycle::{
    Chain, CycleTypes, Kind, Partial, PolicyIdentity, Scored, Scorer, ScorerError, StepScore,
    TemplateStep, Verdict,
};
use crate::invoke::{is_constant, Invocable};
use crate::model_library::ModelLibrary;
use crate::quantity::graph::QuantityTypes;
use crate::quantity::Domain;
use qlm_program::capability::Id;
use qlm_wgraph::address::Address;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind};

/// The Capability nodes a step may call, resolved through the model's library ([`ModelLibrary::resolve_node`]).
#[derive(Clone, Debug, PartialEq)]
pub struct CapabilityCandidates {
    /// The callable nodes, in node order; `caps[i]` is `nodes[i]`'s capability.
    pub nodes: Vec<NodeId>,
    pub caps: Vec<Invocable>,
    /// Nodes whose capability the invoke step cannot call (it reads memory, has no inputs or several outputs), with
    /// the reason: named, not silently dropped.
    pub not_callable: Vec<(NodeId, String)>,
}

/// The candidates among `nodes` (`None`: every Capability node of `g`), each offered under the caller's domain and
/// bounds. Refused: a node that is not a Capability node, or whose `ModelRef` the library does not hold.
pub fn capability_candidates(
    g: &Graph,
    library: &ModelLibrary,
    nodes: Option<&[NodeId]>,
    domain: Domain,
    work: u64,
    store_bits: u64,
) -> Result<CapabilityCandidates, String> {
    let all;
    let nodes = match nodes {
        Some(n) => n,
        None => {
            all = g.nodes_of(NodeKind::Capability);
            &all
        }
    };
    let mut out = CapabilityCandidates {
        nodes: vec![],
        caps: vec![],
        not_callable: vec![],
    };
    for &n in nodes {
        if g.kind(n) != Some(NodeKind::Capability) {
            return Err(format!("node {n} is not a Capability node"));
        }
        let op = (library.resolve_node(g, n)).ok_or_else(|| {
            format!("Capability node {n} names a capability the library does not hold")
        })?;
        let r = g.model_ref(n).expect("resolved by its ModelRef");
        let id = (library.ids())
            .find(|id| id.bytes() == r.0)
            .expect("the library holds it");
        let c = Invocable {
            id,
            name: id.to_string(),
            op: op.clone(),
            domain,
            work,
            store_bits,
            contract: None,
        };
        // held to its contract when the library has contracts; a capability without one is not callable (named)
        match library.under_contracts(c) {
            Ok(c) => {
                out.nodes.push(n);
                out.caps.push(c);
            }
            Err(e) => out.not_callable.push((n, e)),
        }
    }
    Ok(out)
}

/// The whole-graph state with no derivation: inputs are the Quantity nodes carrying a value (constants apart;
/// entity state versions excluded), results the Result nodes carrying one. `goal` is the goal node.
fn graph_view(g: &Graph, t: &QuantityTypes) -> (Vec<NodeId>, Vec<NodeId>, Vec<Vec<NodeId>>) {
    let q: Vec<NodeId> = (g.nodes_of(NodeKind::Quantity).into_iter())
        .filter(|&n| {
            g.attr(n, t.value).is_some()
                && !crate::cycle::is_rejected(g, n)
                && !crate::effects::is_state_node(g, n)
        })
        .collect();
    let (constants, inputs): (Vec<NodeId>, Vec<NodeId>) =
        q.into_iter().partition(|&n| is_constant(g, n));
    let results: Vec<NodeId> = (g.nodes_of(NodeKind::Result).into_iter())
        .filter(|&n| g.attr(n, t.value).is_some() && !crate::cycle::is_rejected(g, n))
        .collect();
    (inputs, constants, vec![results])
}

impl CapabilityAddress {
    /// The table's features of `view` ([`capability_features`] over its own families).
    pub fn features(&self, g: &Graph, t: &QuantityTypes, view: &StateView) -> Vec<String> {
        capability_features(g, t, view, self.families())
    }

    /// Log-scores of `caps` (in their order) for the whole graph's state and `goal`: the score vector
    /// [`crate::invoke::invoke_step`] takes, computed from the graph instead of supplied.
    pub fn score_graph(
        &self,
        g: &Graph,
        t: &QuantityTypes,
        goal: Option<NodeId>,
        caps: &[Invocable],
    ) -> Vec<f64> {
        let (inputs, constants, results) = graph_view(g, t);
        let view = StateView {
            inputs: &inputs,
            constants: &constants,
            steps: &[],
            results: &results,
            goal,
        };
        let ids: Vec<Id> = caps.iter().map(|c| c.id).collect();
        self.log_scores(&self.features(g, t, &view), &ids)
    }

    /// Log-scores of `caps` for the derivation `at` (its inputs, constants, steps so far and their Results) and
    /// `goal`.
    pub fn score_partial(
        &self,
        g: &Graph,
        t: &QuantityTypes,
        goal: Option<NodeId>,
        at: &Partial,
        caps: &[Invocable],
    ) -> Vec<f64> {
        let steps: Vec<TemplateStep> = at.steps.iter().map(|s| s.step.clone()).collect();
        let results: Vec<Vec<NodeId>> = at.steps.iter().map(|s| s.results.clone()).collect();
        let view = StateView {
            inputs: &at.inputs,
            constants: &at.constants,
            steps: &steps,
            results: &results,
            goal,
        };
        let ids: Vec<Id> = caps.iter().map(|c| c.id).collect();
        self.log_scores(&self.features(g, t, &view), &ids)
    }

    /// The cycle's scorer for an [`crate::cycle::InvokeTransform`] offering `caps`: pass it as the transform's
    /// `address` in place of a caller's score function. The caller's choice is explicit: this scorer, or its own.
    /// It names its model data: this table's content id.
    pub fn cycle_scorer<'a>(
        &'a self,
        t: &'a QuantityTypes,
        goal: Option<NodeId>,
        caps: &'a [Invocable],
    ) -> AddressScorer<'a> {
        AddressScorer {
            table: self,
            types: t,
            goal,
            caps,
        }
    }

    /// The table as model data a scorer names: its content id.
    pub fn policy_identity(&self) -> PolicyIdentity {
        // 64 hex digits of a SHA-256 digest always parse as an id
        let id: Id = (self.content_hex().parse()).expect("a content id's hex form is an id");
        PolicyIdentity::Section(id)
    }
}

/// The fitted capability address as the invoke kind's scorer (at proposal), named by the table's content id
/// ([`CapabilityAddress::policy_identity`]): a read it scores is tracked, not a caller's.
pub struct AddressScorer<'a> {
    pub table: &'a CapabilityAddress,
    pub types: &'a QuantityTypes,
    pub goal: Option<NodeId>,
    pub caps: &'a [Invocable],
}

impl Scorer for AddressScorer<'_> {
    fn when(&self) -> StepScore {
        StepScore::Proposal
    }

    fn score(&self, g: &Graph, _t: &CycleTypes, what: Scored<'_>) -> Result<Vec<f64>, ScorerError> {
        match what {
            Scored::Proposal { at, .. } => {
                Ok((self.table).score_partial(g, self.types, self.goal, at, self.caps))
            }
            Scored::Executed { .. } => Err(ScorerError::WrongCall {
                scores: StepScore::Proposal,
                called: StepScore::Executed,
            }),
        }
    }

    fn identity(&self) -> PolicyIdentity {
        self.table.policy_identity()
    }
}

/// **An [`Address`] over the Capability nodes**: from the query node (the goal), every candidate Capability node,
/// scored by the fitted table's log-probability given the whole graph's state ([`CapabilityAddress::score_graph`]),
/// highest first, ties by node id. A graph whose Capability nodes the library cannot resolve addresses nothing
/// (call [`capability_candidates`] to see why).
pub struct CapabilityNodes<'a> {
    pub table: &'a CapabilityAddress,
    pub library: &'a ModelLibrary,
    pub types: &'a QuantityTypes,
    /// The domain and bounds the candidates are offered under (they decide which nodes are callable).
    pub domain: Domain,
    pub work: u64,
    pub store_bits: u64,
}

impl CapabilityNodes<'_> {
    /// The scored candidates, or the refusal.
    pub fn scores(&self, g: &Graph, from: NodeId) -> Result<Vec<(NodeId, f64)>, String> {
        let c = capability_candidates(
            g,
            self.library,
            None,
            self.domain,
            self.work,
            self.store_bits,
        )?;
        let goal = g.kind(from).map(|_| from);
        let s = self.table.score_graph(g, self.types, goal, &c.caps);
        let mut out: Vec<(NodeId, f64)> = c.nodes.into_iter().zip(s).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        Ok(out)
    }
}

impl Address for CapabilityNodes<'_> {
    fn address(&self, g: &mut Graph, from: NodeId) -> Vec<(NodeId, f64)> {
        self.scores(g, from).unwrap_or_default()
    }
}

/// The records of one chain: for each Invoke step, the features of the derivation before it (its inputs and
/// constants, as the cycle was run, and the chain's earlier steps and Results) and the capability it used. Only an
/// Accepted chain gives records (a Continued one is not a successful derivation): `Err` otherwise.
pub fn records_from_chain(
    g: &Graph,
    t: &QuantityTypes,
    table_families: &[String],
    chain: &Chain,
    inputs: &[NodeId],
    constants: &[NodeId],
    goal: Option<NodeId>,
) -> Result<Vec<CapabilityRecord>, String> {
    if chain.verdict != Verdict::Accept {
        return Err("records come from Accepted chains only".into());
    }
    let steps = &chain.template.steps;
    records_from_steps(
        g,
        t,
        table_families,
        steps,
        &chain.results,
        inputs,
        constants,
        goal,
    )
}

/// The records of a successful derivation given by its steps and their Results (a supplied trace, or an Accepted
/// chain's template and results): for each Invoke step, the features before it and the capability it used.
#[allow(clippy::too_many_arguments)]
pub fn records_from_steps(
    g: &Graph,
    t: &QuantityTypes,
    table_families: &[String],
    steps: &[TemplateStep],
    results: &[Vec<NodeId>],
    inputs: &[NodeId],
    constants: &[NodeId],
    goal: Option<NodeId>,
) -> Result<Vec<CapabilityRecord>, String> {
    if results.len() != steps.len() {
        return Err(format!(
            "{} steps with {} results",
            steps.len(),
            results.len()
        ));
    }
    if let Some(&n) = (inputs
        .iter()
        .chain(constants)
        .chain(results.iter().flatten()))
    .find(|&&n| g.kind(n).is_none())
    {
        return Err(format!("node {n} is not in the graph"));
    }
    let mut out = Vec::new();
    for (k, s) in steps.iter().enumerate() {
        if s.kind != Kind::Invoke {
            continue;
        }
        let view = StateView {
            inputs,
            constants,
            steps: &steps[..k],
            results: &results[..k],
            goal,
        };
        out.push(CapabilityRecord {
            features: capability_features(g, t, &view, table_families),
            capability: s.op,
        });
    }
    Ok(out)
}
