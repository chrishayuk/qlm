//! The record check of a read's candidates (delivery's review of E7).

use super::settle::check_record;
use crate::quantity::graph::{write_records_bound, write_result, QuantityTypes};
use crate::quantity::{QuantityLexicon, QuantityState};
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
    let st = QuantityState::read(&toks, &lex, &alu).unwrap();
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
