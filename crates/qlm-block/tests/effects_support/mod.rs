//! Helpers shared by the effect tests: graphs, entities with before-states, terms, and a fingerprint of the
//! whole graph for "nothing changed" checks.
#![allow(dead_code)]

use qlm_alu::{Alu, AluOp, Limits};
use qlm_block::effects::{observe, Bounds, EffectTypes, State};
use qlm_program::effect::Term;
use qlm_program::graph::StepBound;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, NodeKind, Predict, Provenance, StateBudgets};

pub const STEPS: StepBound = StepBound {
    base: 16,
    per_unit: 0,
    max: 16,
};

pub const REGION: StateBudgets = StateBudgets {
    max_nodes: 8,
    max_edges: 8,
    max_dense_values: 0,
};

pub fn alu() -> Alu {
    Alu::new(Limits::bounded(256, 512))
}

pub fn bounds(alu: &Alu) -> Bounds<'_> {
    Bounds {
        region: REGION,
        max_versions: 16,
        alu,
        store_bits: 1 << 16,
        work: 64,
    }
}

pub fn graph() -> (Graph, EffectTypes) {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 1024,
        max_edges: 16,
        max_dense_values: 0,
    });
    let t = EffectTypes::intern(&mut g, 2);
    (g, t)
}

pub fn observed() -> Provenance {
    Provenance {
        mode: Mode::Observed,
        by: None,
        op: "stated".into(),
    }
}

/// One entity per before-state, each with that state observed (nothing for `Absent`).
pub fn entities(g: &mut Graph, t: &EffectTypes, before: &[State]) -> Vec<NodeId> {
    before
        .iter()
        .map(|s| {
            let e = g.add_node(NodeKind::Entity, observed()).unwrap();
            if *s != State::Absent {
                observe(g, t, e, *s, observed(), 16).unwrap();
            }
            e
        })
        .collect()
}

pub fn app(op: AluOp, a: Term, b: Term) -> Term {
    Term::Apply(op, Box::new(a), Box::new(b))
}

/// Everything observable about the graph: per node its kind, provenance, attributes and edges, and the
/// regions open.
pub fn fingerprint(g: &Graph) -> String {
    let mut s = format!("len {} regions {}\n", g.len(), g.open_regions());
    for n in 0..g.len() {
        let attrs: Vec<String> = (0..g.types.len() as u16)
            .filter_map(|ty| g.attr(n, ty).map(|v| format!("{ty}={v}")))
            .collect();
        s += &format!(
            "{n} {:?} {:?} {:?} {:?}\n",
            g.kind(n),
            g.provenance(n),
            attrs,
            g.out_edges(n)
        );
    }
    s
}
