//! The slot fixture of `tests/common/slots.rs` writes versions as the engine's own writer does.
use crate::common::slots::{declare_relations, first_binding, next_binding};
use qlm_alu::Value;
use qlm_block::cycle::{apply_writes, ENTITY_WORD};
use qlm_block::slots::{history, version_value, Binding, SlotConfig};
use qlm_block::state::{Graph, Mode, NodeId, NodeKind, Provenance, StateBudgets};
use qlm_block::SlotView;

const WORDS: u32 = 5;
const MAX_VERSIONS: u32 = 4;
const IDENTITY: qlm_block::compose::IdentityPolicy = qlm_block::compose::IdentityPolicy {
    lexical: 1.0,
    introduced: 1.0,
    introduced_beside: 0.0,
    max_candidates: 1,
    max_assignments: 1,
};
/// (holder, value) per clock tick: two versions of slot 0 of word 0, one of slot 1 of word 1.
const OBSERVED: [(u32, u32); 3] = [(0, 2), (1, 4), (0, 3)];

fn config() -> SlotConfig {
    SlotConfig {
        slot_of: vec![0, 1, 0, 0, 1],
        value: vec![false, false, true, true, true],
        addressable: vec![false; WORDS as usize],
        recency: 0.0,
        rho: 0.0,
        carry: false,
        consume: false,
    }
}

fn graph(cfg: &SlotConfig) -> Graph {
    let mut g = Graph::new();
    g.set_state_budgets(StateBudgets {
        max_nodes: 64,
        max_edges: 32,
        max_dense_values: 0,
    });
    declare_relations(&mut g, &[cfg.declared()]);
    g
}

/// Each slot's chain from its head: (revision, the value's word), newest first.
type Chain = Vec<(Option<Value>, Option<Value>)>;

fn chains(g: &Graph) -> Vec<(u32, u32, Chain)> {
    let view = SlotView::of(g);
    let label = g.types.get(ENTITY_WORD).unwrap();
    let revision = g
        .types
        .get(qlm_block::slots::versions::names::REVISION)
        .unwrap();
    let mut out = Vec::new();
    for word in 0..WORDS {
        let Some(holder) = view.referent(word).unwrap() else {
            continue;
        };
        for class in 0..2 {
            let Some(slot) = g.types.get(&format!("slot/{class}")) else {
                continue;
            };
            let head: Option<NodeId> = g.edges(holder, slot).first().map(|e| e.dst);
            let chain = history(g, head, |_| true).unwrap();
            let read = |v: NodeId| {
                let at = g.attr(v, revision).cloned();
                let held = version_value(g, v)
                    .unwrap()
                    .and_then(|n| g.attr(n, label).cloned());
                (at, held)
            };
            if !chain.is_empty() {
                out.push((word, class, chain.into_iter().map(read).collect()));
            }
        }
    }
    out
}

#[test]
fn the_fixture_writes_the_versions_the_engine_writes() {
    let cfg = config();
    let mut engine = graph(&cfg);
    for (t, (holder, value)) in (1..).zip(OBSERVED) {
        let writes = SlotView::of(&engine)
            .transition(holder, &[value], &cfg, t, (MAX_VERSIONS, &IDENTITY))
            .unwrap();
        apply_writes(&mut engine, None, &writes).unwrap();
    }
    let mut fixture = graph(&cfg);
    let label = fixture.types.id(ENTITY_WORD);
    let by = Provenance {
        mode: Mode::Supplied,
        by: None,
        op: "fixture".into(),
    };
    let entity: Vec<NodeId> = (0..WORDS)
        .map(|w| {
            let n = fixture.add_node(NodeKind::Entity, by.clone()).unwrap();
            fixture
                .set_attr(n, label, Value::int(i64::from(w)))
                .unwrap();
            n
        })
        .collect();
    for (t, (holder, value)) in (1..).zip(OBSERVED) {
        let b = Binding {
            source: entity[holder as usize],
            class: cfg.slot_of[value as usize],
            target: entity[value as usize],
            revision: t,
        };
        let slot = fixture.types.get(&format!("slot/{}", b.class)).unwrap();
        if fixture.edges(b.source, slot).is_empty() {
            first_binding(&mut fixture, b);
        } else {
            next_binding(&mut fixture, b);
        }
    }
    assert_eq!(chains(&fixture), chains(&engine));
    let entries = |g: &Graph| SlotView::of(g).entries().unwrap();
    assert_eq!(entries(&fixture), entries(&engine));
}
