//! The record check of a read's candidates (delivery's review of E7).

use super::settle::{check_record, derivations_of};
use crate::quantity::graph::{write_records_bound, write_result, QuantityTypes};
use crate::quantity::QuantityLexicon;
use qlm_alu::{Alu, Limits, Value};
use qlm_wgraph::{Graph, Mode, Predict, Provenance, StateBudgets};

#[test]
fn a_candidate_that_is_not_its_record_is_refused() {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 64,
        max_edges: 64,
        max_dense_values: 0,
    });
    let t = QuantityTypes::intern(&mut g);
    let toks: Vec<String> = ["Tom", "had", "3", "and", "4", "."]
        .map(String::from)
        .to_vec();
    let lex = QuantityLexicon {
        max_chars: 40,
        sentence_end: [".".to_string()].into(),
        ..Default::default()
    };
    let alu = Alu::new(Limits::bounded(4096, 1 << 16));
    let st = crate::transitional::quantity_state(&toks, &lex, &alu).unwrap();
    assert_eq!(st.records.len(), 2);
    let nodes = write_records_bound(&st, &mut g, &t, &[]).unwrap();
    check_record(&g, &t, nodes[0], &st.records[0], None, 0).unwrap();
    check_record(&g, &t, nodes[1], &st.records[1], None, 1).unwrap();
    // mis-ordered: record 1's node as record 0 (and the reverse) is refused
    assert!(check_record(&g, &t, nodes[1], &st.records[0], None, 0).is_err());
    assert!(check_record(&g, &t, nodes[0], &st.records[1], None, 1).is_err());
    // a Result in a record's place is refused unless it is the node the read addressed for that record (identity)
    let prov = Provenance {
        mode: Mode::Supplied,
        by: None,
        op: "ADD".into(),
    };
    let three: Value = "3".parse().unwrap();
    let res = write_result(&mut g, (t.value, t.derived_from), three, &[], prov).unwrap();
    let e = check_record(&g, &t, res, &st.records[0], None, 0).unwrap_err();
    assert!(e.contains("not its record 0"), "{e}");
    g.set_attr(res, t.committed, Value::Bool(true)).unwrap();
    // committed is not enough: only the addressed node is the record
    assert!(check_record(&g, &t, res, &st.records[0], None, 0).is_err());
    check_record(&g, &t, res, &st.records[0], Some(res), 0).unwrap();
    // the addressed node with another value is refused, and so is another node where one was addressed
    assert!(
        check_record(&g, &t, res, &st.records[1], Some(res), 1).is_err(),
        "another value"
    );
    assert!(
        check_record(&g, &t, nodes[0], &st.records[0], Some(res), 0).is_err(),
        "another node"
    );
}

/// One operation identity (T1.2a): a derivation's Result is resolved by the entry it names, in the library its mode
/// says (supplied: the supplied set; otherwise the read's capabilities). A Result without an identity, or naming an
/// entry that is not there, is refused.
#[test]
fn a_derivation_result_is_resolved_by_its_entry_or_refused() {
    use crate::quantity::supplied::set;
    use crate::quantity::Transform;
    use qlm_alu::AluOp;
    use qlm_wgraph::{ModelRef, NodeKind};
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 64,
        max_edges: 64,
        max_dense_values: 0,
    });
    let t = QuantityTypes::intern(&mut g);
    let toks: Vec<String> = ["3", "and", "4", "."].map(String::from).to_vec();
    let lex = QuantityLexicon {
        max_chars: 40,
        sentence_end: [".".to_string()].into(),
        ..Default::default()
    };
    let alu = Alu::new(Limits::bounded(4096, 1 << 16));
    let st = crate::transitional::quantity_state(&toks, &lex, &alu).unwrap();
    let recs = write_records_bound(&st, &mut g, &t, &[]).unwrap();
    let add = set().unwrap().get(AluOp::Add).unwrap().id.bytes();
    let resolve = |mode: Mode, by: Option<[u8; 32]>| {
        let mut g = g.clone();
        let prov = Provenance {
            mode,
            by: by.map(ModelRef),
            op: "ADD".into(),
        };
        let seven: Value = "7".parse().unwrap();
        let r = write_result(&mut g, (t.value, t.derived_from), seven, &recs, prov).unwrap();
        let goal = g.add_node(NodeKind::Goal, QuantityOpProv::goal()).unwrap();
        for &n in recs.iter().chain([&r]) {
            g.add_edge(goal, t.candidate, n, 1.0).unwrap();
        }
        let nodes: Vec<Option<_>> = recs.iter().map(|&n| Some(n)).collect();
        derivations_of(
            &g,
            goal,
            &t,
            &st,
            &nodes,
            &[],
            crate::cycle::Search::EXHAUSTIVE.content_id(),
        )
        .map(|(d, _)| d.items[2].op.clone())
    };
    assert_eq!(
        resolve(Mode::Supplied, Some(add)).unwrap(),
        Some(Transform::Alu(AluOp::Add))
    );
    let e = resolve(Mode::Supplied, None).unwrap_err();
    assert!(e.contains("without its operation's identity"), "{e}");
    let e = resolve(Mode::Supplied, Some([9; 32])).unwrap_err();
    assert!(e.contains("not in the supplied set"), "{e}");
    // the mode decides the library: a supplied entry's id under Acquired is not a capability of the read
    let e = resolve(Mode::Acquired, Some(add)).unwrap_err();
    assert!(e.contains("capability the read does not offer"), "{e}");
    // any mode other than supplied or acquired is refused, whatever it names (fail-safe)
    for m in [
        Mode::Statistical,
        Mode::Verified,
        Mode::UnverifiedNative,
        Mode::Observed,
        Mode::Intervention,
    ] {
        let e = resolve(m, Some(add)).unwrap_err();
        assert!(
            e.contains("only supplied and acquired operations derive"),
            "{}: {e}",
            m.name()
        );
    }
}

/// A Goal's provenance for these tests.
struct QuantityOpProv;
impl QuantityOpProv {
    fn goal() -> Provenance {
        crate::quantity::graph::QuantityOp::Question.observed()
    }
}

/// The Boolean read's precondition is stated once: refused without a slot memory, typed, with its one message;
/// a read without a Boolean read, or one with a memory, passes.
#[test]
fn a_boolean_read_without_a_slot_memory_is_refused() {
    use super::{boolean_needs_memory, BOOLEAN_NEEDS_MEMORY};
    assert_eq!(
        boolean_needs_memory(true, false),
        Err(BOOLEAN_NEEDS_MEMORY.to_string())
    );
    assert_eq!(boolean_needs_memory(true, true), Ok(()));
    assert_eq!(boolean_needs_memory(false, false), Ok(()));
    assert_eq!(boolean_needs_memory(false, true), Ok(()));
}

#[test]
fn missing_or_invalid_weight_is_distinct_from_observed_zero() {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 4,
        max_edges: 4,
        max_dense_values: 4,
    });
    g.add(1);
    let n = g.current().unwrap();
    let t = g.declare_dense(super::NUMERIC_READ, 1).unwrap();
    assert!(super::recorded_weight(&g, n, super::NUMERIC_READ).is_err());
    g.set_dense(n, t, &[1.1]).unwrap();
    assert!(super::recorded_weight(&g, n, super::NUMERIC_READ).is_err());
    g.set_dense(n, t, &[0.]).unwrap();
    assert_eq!(super::recorded_weight(&g, n, super::NUMERIC_READ), Ok(0.));
}
