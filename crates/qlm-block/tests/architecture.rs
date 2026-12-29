//! QLM-ARCH. The two offers are supplied. The cycle performs the actual computation,
//! expiry and eligibility checks. Do not infer autonomous equivalence discovery.
mod cycle_support;

use cycle_support::*;
use qlm_block::cycle::{selection, *};
use qlm_block::invoke::{BindTable, Bindings};
use qlm_block::state::NodeKind;

#[test]
fn one_execution_survives_either_goals_release() {
    let caps = caps(&["arithmetic.add"]);
    let (mut g, t) = graph();
    let a = quantity(&mut g, &t, 3);
    let alu = alu();
    let inv = InvokeTransform {
        caps: &caps,
        binding: Binding::Counted {
            address: &uniform(1),
            bind: &BindTable::new(0.5).unwrap(),
            extra: None,
        },
        alu: &alu,
    };
    let result = run_cycle(
        &mut g,
        &t,
        None,
        &[a],
        &[],
        &[&inv],
        &|_: &qlm_block::state::Graph, _: &CycleTypes, _: &[usize], _: &Partial| Verdict::Accept,
        &config(1, 8, Bindings::WithRepetition),
        None,
    )
    .unwrap();
    assert_eq!(result.expansions_by_kind, [1, 0, 0]);
    assert_eq!(result.chains.len(), 1);
    let r = last(&result.chains[0]);
    assert_eq!(derived_from(&g, &t, r), [a, a]);
    let held = g.types.id("test/offer");
    let candidate = g.types.id(selection::names::CANDIDATE);
    let offers = [0, 1].map(|_| {
        let goal = g.add_node(NodeKind::Goal, observed()).unwrap();
        let owner = g.add_node(NodeKind::Sentence, observed()).unwrap();
        g.add_edge(owner, held, goal, 1.).unwrap();
        g.add_edge(goal, candidate, r, 1.).unwrap();
        (goal, owner)
    });
    let release = |g: &mut qlm_block::state::Graph, (goal, owner)| {
        let writes = selection::expire(g, goal, owner, "test/offer", &[]);
        apply_writes(g, None, &writes).unwrap();
        assert!(selection::expire(g, goal, owner, "test/offer", &[]).is_empty());
    };
    for i in [0, 1] {
        let mut branch = g.clone();
        release(&mut branch, offers[i]);
        let other = offers[1 - i];
        assert_eq!(branch.edges(other.0, candidate).len(), 1);
        assert_eq!(branch.edges(other.0, candidate)[0].dst, r);
        assert_eq!(selection::is_eligible(&branch, r), Ok(true));
        assert_eq!(derived_from(&branch, &t, r), [a, a]);
        assert_eq!(branch.nodes_of(NodeKind::Result), &[r]);
        release(&mut branch, other);
        assert_eq!(selection::is_eligible(&branch, r), Ok(false));
    }
}

// No symbol, fitted row or handler for the new program. The table has only an unrelated prior.
// This proves admission and execution under a supplied policy, not acquisition from language.
#[test]
fn unseen_program_is_addressed_by_content_and_executed() {
    use qlm_block::capability_address::*;
    use qlm_block::reads::Address;
    use qlm_block::{Domain, ModelLibrary};
    use qlm_program::capability::{json::operation_from_json, Library};
    let known = caps(&["arithmetic.add"])[0].id;
    let table = fit_capability_address(
        &[CapabilityRecord {
            features: vec![],
            capability: known,
        }],
        1.,
        &[FAMILIES[0].to_string()],
    )
    .unwrap();
    let mut lib = Library::new();
    // Both roles read the same input. The frame and step budget are supplied as data.
    let op = operation_from_json(&serde_json::json!({
        "frame":{"data": 2, "constants":[]},
        "nodes":[["ADD",0,1,1,0,0,[1,1,1]]], "operations":[],
        "interface":{"inputs":[1],"output":0,"memory":"none",
                     "steps":{"base":8,"per_unit":0,"max":64}}
    }))
    .unwrap();
    let id = lib.insert(&op).unwrap();
    assert_ne!(known, id);
    let lib = ModelLibrary::new(lib).unwrap();
    let (mut g, t) = graph();
    lib.write_nodes(&mut g).unwrap();
    let goal = g.add_node(NodeKind::Goal, observed()).unwrap();
    let input = quantity(&mut g, &t, 13);
    let address = CapabilityNodes {
        table: &table,
        library: &lib,
        types: &t.quantity,
        domain: Domain::NonNegativeIntegers,
        work: 256,
        store_bits: 4096,
    };
    let nodes = address.scores(&g, goal).unwrap();
    assert_eq!(nodes.len(), 1);
    let candidates = capability_candidates(
        &g,
        &lib,
        None,
        address.domain,
        address.work,
        address.store_bits,
    )
    .unwrap();
    assert_eq!(candidates.nodes, [nodes[0].0]);
    assert_eq!(candidates.caps[0].id, id);
    let scorer = table.cycle_scorer(&t.quantity, Some(goal), &candidates.caps);
    let inv = InvokeTransform {
        caps: &candidates.caps,
        binding: Binding::Counted {
            address: &scorer,
            bind: &BindTable::new(0.5).unwrap(),
            extra: None,
        },
        alu: &alu(),
    };
    let out = run_cycle(
        &mut g,
        &t,
        Some(goal),
        &[input],
        &[],
        &[&inv],
        &|_: &qlm_block::state::Graph, _: &CycleTypes, _: &[usize], _: &Partial| Verdict::Accept,
        &config(1, 8, Bindings::Distinct),
        None,
    )
    .unwrap();
    assert_eq!(out.chains.len(), 1);
    let r = last(&out.chains[0]);
    assert_eq!(value(&g, &t, r), Some(26));
    assert_eq!(derived_from(&g, &t, r), [input]);
    assert_eq!(
        g.provenance(r).unwrap().by,
        Some(qlm_block::model_library::model_ref(id))
    );
}

// One accepted chain after a beam cut is not proof that no alternative exists.
#[test]
fn a_pruned_survivor_is_not_committed() {
    let ops = caps(&["arithmetic.add", "arithmetic.multiply"]);
    let tr = InvokeTransform {
        caps: &ops,
        binding: Binding::Counted {
            address: &uniform(2),
            bind: &BindTable::new(0.5).unwrap(),
            extra: None,
        },
        alu: &alu(),
    };
    for beam in [2, 1] {
        let (mut g, t) = graph();
        let a = quantity(&mut g, &t, 3);
        let out = run_cycle(
            &mut g,
            &t,
            None,
            &[a],
            &[],
            &[&tr],
            &|_: &qlm_block::state::Graph, _: &CycleTypes, _: &[usize], _: &Partial| {
                Verdict::Accept
            },
            &config(1, beam, Bindings::WithRepetition),
            None,
        )
        .unwrap();
        assert_eq!(out.chains.len(), beam);
        for c in &out.chains {
            let r = last(c);
            assert_eq!(selection::is_eligible(&g, r), Ok(true));
            assert!(!selection::is_held(&g, r));
        }
    }
}
