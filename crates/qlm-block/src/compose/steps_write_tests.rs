//! [`super::write`]: a push's settlements are ONE list (S2.2 review M2). Called directly on a bare graph, so no
//! session rollback is involved: what the test sees is the write routine's own atomicity.

use super::write;
use crate::cycle::{GraphWrite, Place, Settlement};
use qlm_alu::Value;
use qlm_wgraph::{Graph, Predict, StateBudgets};

const MARK: &str = "test/mark";
const ROW: &str = "test/row";
const LINK: &str = "test/link";

fn graph() -> (Graph, usize) {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 8,
        max_edges: 4,
        max_dense_values: 4,
    });
    g.add(7);
    let t = *g.token_nodes().last().expect("a Token");
    (g, t)
}

fn first() -> Settlement {
    Settlement {
        rows: vec![(ROW.into(), vec![1.0])],
        writes: vec![GraphWrite::Attr {
            at: Place::Token,
            name: MARK.into(),
            value: Value::Bool(true),
        }],
    }
}

#[test]
fn a_refused_settlement_leaves_nothing_of_an_earlier_one() {
    let (mut g, t) = graph();
    let dangling = Settlement {
        rows: Vec::new(),
        writes: vec![GraphWrite::Edge {
            from: Place::Token,
            relation: LINK.into(),
            to: Place::Node(usize::MAX / 2),
            weight: 1.0,
            replace: false,
        }],
    };
    let len = g.len();
    assert!(write(&mut g, t, &[first(), dangling]).is_err());
    assert_eq!(g.len(), len);
    assert!(
        g.types.get(MARK).is_none(),
        "the first settlement's attribute is not written"
    );
    assert!(g.types.get(ROW).is_none(), "nor is its row declared");
    assert!(
        g.types.get(LINK).is_none(),
        "nor the refused relation interned"
    );
}

#[test]
fn settlements_are_written_in_order_and_recorded() {
    let (mut g, t) = graph();
    let second = Settlement {
        rows: vec![(ROW.into(), vec![2.0])],
        writes: Vec::new(),
    };
    let w = write(&mut g, t, &[first(), second]).expect("written");
    assert_eq!(w.rows, vec![(t, ROW.to_string()), (t, ROW.to_string())]);
    assert_eq!(w.attrs, vec![(t, MARK.to_string(), Value::Bool(true))]);
    let row = g.types.get(ROW).expect("declared");
    assert_eq!(
        g.dense(t, row),
        Some(&[2.0][..]),
        "the later settlement's row is the one kept"
    );
}
