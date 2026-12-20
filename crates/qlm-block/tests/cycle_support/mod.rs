//! Helpers shared by the cycle tests: the frozen MID-CURRICULUM-001 capabilities, graphs, bounds, scorers and a
//! fingerprint of the whole graph for "nothing changed" checks.
#![allow(dead_code)]

use qlm_alu::{Alu, Limits, Value};
use qlm_block::cycle::*;
use qlm_block::invoke::{write_constant, Bindings, Invocable};
use qlm_block::Domain;
use qlm_synth::import::library_from_export;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, NodeKind, Predict, Provenance, StateBudgets};

pub fn caps(names: &[&str]) -> Vec<Invocable> {
    let v: serde_json::Value = serde_json::from_str(include_str!(
        "../../../qlm-synth/tests/fixtures/curriculum001-library.json"
    ))
    .unwrap();
    let (lib, imported, _) = library_from_export(&v).unwrap();
    names
        .iter()
        .map(|n| {
            let c = imported.iter().find(|c| c.name == *n).unwrap();
            Invocable {
                id: c.id,
                name: c.name.clone(),
                op: lib.get(c.id).unwrap(),
                domain: Domain::NonNegativeIntegers,
                work: 1 << 16,
                store_bits: 1 << 16,
                contract: None,
            }
        })
        .collect()
}

pub fn alu() -> Alu {
    Alu::new(Limits::bounded(4096, 8192))
}

pub fn observed() -> Provenance {
    Provenance {
        mode: Mode::Observed,
        by: None,
        op: "record".into(),
    }
}

pub fn graph() -> (Graph, CycleTypes) {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 100_000,
        max_edges: 64,
        max_dense_values: 1 << 16,
    });
    let t = CycleTypes::intern(&mut g, 2);
    (g, t)
}

pub fn quantity(g: &mut Graph, t: &CycleTypes, v: i64) -> NodeId {
    let n = g.add_node(NodeKind::Quantity, observed()).unwrap();
    g.set_attr(n, t.quantity.value, Value::int(v)).unwrap();
    n
}

pub fn constant(g: &mut Graph, t: &CycleTypes, v: i64) -> NodeId {
    write_constant(g, &t.quantity, Value::int(v)).unwrap()
}

pub const REGION: StateBudgets = StateBudgets {
    max_nodes: 16,
    max_edges: 16,
    max_dense_values: 64,
};

pub fn config(max_steps: usize, beam: usize, bindings: Bindings) -> CycleConfig {
    CycleConfig {
        search: qlm_block::cycle::Search::PROPOSAL,
        max_steps,
        beam,
        max_branches: 1,
        max_rejected_nodes: 1000,
        max_expansions: [100_000; 3],
        max_work: [1 << 40; 3],
        kind_log_prior: [0.0; 3],
        step: StepBounds {
            region: REGION,
            invoke: InvokeBounds {
                top_caps: 8,
                max_operands: 16,
                max_bindings: 256,
                bindings,
            },
            effect: EffectBounds {
                top_effects: 8,
                max_bindings: 64,
                max_versions: 16,
                store_bits: 1 << 16,
                work: 64,
                region: REGION,
            },
            dense: DenseBounds {
                top_maps: 8,
                max_operands: 16,
            },
        },
    }
}

/// Scores by depth: `table[depth]` (the last row beyond it).
pub fn by_depth(table: Vec<Vec<f64>>) -> impl Fn(&Graph, &Partial) -> Result<Vec<f64>, String> {
    move |_: &Graph, at: &Partial| Ok(table[at.depth().min(table.len() - 1)].clone())
}

pub fn uniform(n: usize) -> impl Fn(&Graph, &Partial) -> Result<Vec<f64>, String> {
    move |_: &Graph, _: &Partial| Ok(vec![0.0; n])
}

/// The integer value of a node.
pub fn value(g: &Graph, t: &CycleTypes, n: NodeId) -> Option<i64> {
    match g.attr(n, t.quantity.value) {
        Some(Value::Int(v)) => i64::try_from(v.clone()).ok(),
        _ => None,
    }
}

pub fn derived_from(g: &Graph, t: &CycleTypes, n: NodeId) -> Vec<NodeId> {
    g.edges(n, t.quantity.derived_from)
        .iter()
        .map(|e| e.dst)
        .collect()
}

/// The last step's first Result.
pub fn last(c: &Chain) -> NodeId {
    c.results.last().unwrap()[0]
}

/// Everything observable about the graph: per node its kind, provenance, attributes, edges and dense rows.
pub fn fingerprint(g: &Graph) -> String {
    let mut s = format!("len {} regions {}\n", g.len(), g.open_regions());
    for n in 0..g.len() {
        let attrs: Vec<String> = (0..g.types.len() as u16)
            .filter_map(|ty| g.attr(n, ty).map(|v| format!("{ty}={v}")))
            .collect();
        let dense: Vec<String> = (0..g.types.len() as u16)
            .filter_map(|ty| g.dense(n, ty).map(|v| format!("{ty}={v:?}")))
            .collect();
        s += &format!(
            "{n} {:?} {:?} {:?} {:?} {:?}\n",
            g.kind(n),
            g.provenance(n),
            attrs,
            g.out_edges(n),
            dense
        );
    }
    s + &format!("dense values {}\n", g.dense_values())
}
