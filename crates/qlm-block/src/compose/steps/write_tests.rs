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
        }],
    };
    let len = g.len();
    assert!(write(&mut g, t, &[first(), dangling], &mut |_, _| Ok(())).is_err());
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
    let w = write(&mut g, t, &[first(), second], &mut |_, _| Ok(())).expect("written");
    assert_eq!(w.rows, vec![(t, ROW.to_string()), (t, ROW.to_string())]);
    assert_eq!(w.attrs, vec![(t, MARK.to_string(), Value::Bool(true))]);
    let row = g.types.get(ROW).expect("declared");
    assert_eq!(
        g.dense(t, row),
        Some(&[2.0][..]),
        "the later settlement's row is the one kept"
    );
}

/// A settlement that adds one node of kind Result with provenance `op`, an edge from the Token to it, an
/// attribute and a row on it: every write names the node by its own list's `New(0)`.
fn adds_one(op: &str) -> Settlement {
    use qlm_wgraph::{Mode, NodeKind, Provenance};
    Settlement {
        rows: Vec::new(),
        writes: vec![
            GraphWrite::Node {
                kind: NodeKind::Result,
                provenance: Provenance {
                    mode: Mode::Supplied,
                    by: None,
                    op: op.into(),
                },
            },
            GraphWrite::Edge {
                from: Place::Token,
                relation: LINK.into(),
                to: Place::New(0),
                weight: 1.0,
            },
            GraphWrite::Attr {
                at: Place::New(0),
                name: MARK.into(),
                value: Value::int(if op == "a" { 1 } else { 2 }),
            },
            GraphWrite::Row {
                at: Place::New(0),
                name: ROW.into(),
                values: vec![if op == "a" { 1.0 } else { 2.0 }],
            },
        ],
    }
}

/// Two settlements that each add a node and name it `New(0)`, in both orders: each settlement's writes land on its
/// own node (its provenance, attribute, row and the Token's edge to it), never on the other's, and the recorded
/// nodes are in list order.
#[test]
fn fresh_nodes_are_scoped_to_the_settlement_that_adds_them() {
    for order in [["a", "b"], ["b", "a"]] {
        let (mut g, t) = graph();
        let first_new = g.len();
        let w = write(
            &mut g,
            t,
            &[adds_one(order[0]), adds_one(order[1])],
            &mut |_, _| Ok(()),
        )
        .expect("written");
        let ids: Vec<_> = w.nodes.iter().map(|n| n.1).collect();
        assert_eq!(
            ids,
            [first_new, first_new + 1],
            "one node each, in list order"
        );
        let (mark, row, link) = (
            g.types.get(MARK).unwrap(),
            g.types.get(ROW).unwrap(),
            g.types.get(LINK).unwrap(),
        );
        for (op, &n) in order.iter().zip(&ids) {
            assert_eq!(g.provenance(n).unwrap().op, *op);
            assert_eq!(
                g.attr(n, mark),
                Some(&Value::int(if *op == "a" { 1 } else { 2 })),
                "{order:?}"
            );
            let want = if *op == "a" { 1.0 } else { 2.0 };
            assert_eq!(g.dense(n, row), Some(&[want][..]), "{order:?}");
            assert_eq!(g.incoming(n, link), [t], "the inverse link names the Token");
        }
        let to: Vec<_> = g.edges(t, link).iter().map(|e| e.dst).collect();
        assert_eq!(
            to, ids,
            "the Token's edges, one to each settlement's own node"
        );
    }
}

/// A second settlement whose `New(0)` names a node it has not added is refused by list and index, even though the
/// first settlement adds a node that the combined list would call `New(0)`: nothing is written, the first
/// settlement's node included.
#[test]
fn an_invalid_local_reference_is_refused_and_leaves_nothing() {
    let (mut g, t) = graph();
    let len = g.len();
    let stray = Settlement {
        rows: Vec::new(),
        writes: vec![GraphWrite::Attr {
            at: Place::New(0),
            name: MARK.into(),
            value: Value::Bool(true),
        }],
    };
    let e = write(&mut g, t, &[adds_one("a"), stray], &mut |_, _| Ok(())).unwrap_err();
    assert!(e.contains("settlement 1 names its new node 0"), "{e}");
    assert_eq!(g.len(), len, "the first settlement's node is not added");
    assert!(g.types.get(MARK).is_none() && g.types.get(LINK).is_none());
}

/// A budget refusal late in the joined list (the second settlement's node is one past the node budget) leaves
/// nothing: no node of the first settlement, no edge, attribute or row.
#[test]
fn a_late_budget_refusal_leaves_nothing() {
    let (mut g, t) = graph();
    let len = g.len();
    let spare = 8 - len; // the node budget is 8 (graph())
    let lists: Vec<Settlement> = (0..=spare).map(|_| adds_one("a")).collect();
    let e = write(&mut g, t, &lists, &mut |_, _| Ok(())).unwrap_err();
    assert!(e.contains("budget"), "{e}");
    assert_eq!(g.len(), len);
    assert!(
        g.types.get(MARK).is_none() && g.types.get(LINK).is_none() && g.types.get(ROW).is_none()
    );
}

#[test]
fn settlement_admits_each_writer_before_preparation_and_debits_only_success() {
    use super::{settle, Operator, PlacedStep, StepCosts, StepLimits, StepOperator};
    use crate::cycle::{Output, Physical};
    use std::sync::Arc;

    struct Writer(u64);
    impl Operator for Writer {
        fn content(&self) -> qlm_program::capability::Id {
            qlm_program::template::ContentHasher::new("test/settle").finish()
        }
        fn apply(&self, _: &Graph, _: usize, _: usize, _: &[f64]) -> Result<Output, String> {
            panic!("settlement does not require prediction")
        }
        fn work(&self) -> u64 {
            0
        }
        fn token_room(&self) -> (usize, usize) {
            (0, usize::from(self.0 != 0))
        }
        fn physical(&self, _: &Graph) -> Physical {
            assert_ne!(self.0, 0, "no charge for a nonwriter");
            Physical {
                nodes_read: self.0,
                held: self.0 + 2,
            }
        }
        fn settle(&self, _: &Graph, _: usize, _: u32) -> Result<Option<Settlement>, String> {
            assert_ne!(self.0, 0);
            Ok(Some(first()))
        }
    }
    let step = |n| PlacedStep {
        name: format!("writer{n}"),
        from: "x".into(),
        to: "y".into(),
        op: StepOperator::Other(Arc::new(Writer(n))),
        rows: true,
        reads: vec![],
    };
    let order = [step(3), step(0), step(5)];
    let (mut g, _) = graph();
    let rev = g.mutation_revision();
    let before = StepCosts {
        nodes_read_bound: 1000,
        held_bound_peak: 6,
        ..Default::default()
    };
    let mut costs = before;
    let run =
        |g: &mut Graph, costs: &mut StepCosts, steps: &[&PlacedStep], max_nodes_read, max_held| {
            settle(
                g,
                &order,
                steps,
                &[("extra".into(), vec![1.])],
                2,
                (None, 0),
                crate::compose::steps::Account {
                    limits: StepLimits {
                        max_nodes_read,
                        max_held,
                    },
                    costs,
                    cancel: &|| false,
                    prepared: &mut crate::compose::steps::Prepared::default(),
                },
            )
        };
    assert!(run(&mut g, &mut costs, &[&order[1]], 0, 0)
        .unwrap()
        .is_empty());
    let writers = order.iter().collect::<Vec<_>>();
    for (reads, held) in [(4, 7), (5, 6)] {
        let err = run(&mut g, &mut costs, &writers, reads, held).unwrap_err();
        assert!(err.contains("writer5"), "{err}");
        assert_eq!(costs, before);
        assert_eq!(g.mutation_revision(), rev);
        assert!(g.types.get("extra").is_none());
    }
    assert_eq!(run(&mut g, &mut costs, &writers, 5, 7).unwrap().len(), 2);
    assert_eq!(
        costs,
        StepCosts {
            nodes_read_bound: 1008,
            held_bound_peak: 7,
            ..before
        }
    );
    assert_eq!(g.open_regions(), 0);
}

#[test]
fn derived_occurrence_fields_refuse_before_any_settlement_writes() {
    for name in qlm_wgraph::occurrence::FIELDS {
        for forged in [
            GraphWrite::Edge {
                from: Place::Token,
                relation: name.into(),
                to: Place::Token,
                weight: 1.,
            },
            GraphWrite::RemoveEdges {
                from: Place::Token,
                relation: name.into(),
            },
            GraphWrite::Attr {
                at: Place::Token,
                name: name.into(),
                value: Value::int(0),
            },
        ] {
            let (mut g, t) = graph();
            let before = g.clone();
            let bad = Settlement {
                rows: vec![],
                writes: vec![forged],
            };
            assert!(write(&mut g, t, &[first(), bad], &mut |_, _| Ok(())).is_err());
            assert_eq!(before.first_difference(&g, &|_| false), None);
            assert_eq!(before.mutation_revision(), g.mutation_revision());
        }
    }
}

#[test]
fn preparation_includes_read_only_demand_without_running_its_settlement() {
    use super::{settle, Operator, PlacedStep, StepCosts, StepLimits, StepOperator};
    use crate::cycle::{Output, Physical};
    use std::sync::Arc;
    struct Consumer {
        depth: usize,
        limit: usize,
        writer: bool,
    }
    impl Operator for Consumer {
        fn content(&self) -> qlm_program::capability::Id {
            qlm_program::template::ContentHasher::new("test/demand").finish()
        }
        fn work(&self) -> u64 {
            0
        }
        fn apply(&self, _: &Graph, _: usize, _: usize, _: &[f64]) -> Result<Output, String> {
            unreachable!()
        }
        fn occurrences(&self) -> Option<qlm_wgraph::occurrence::Demand> {
            Some(qlm_wgraph::occurrence::Demand {
                width: 9,
                input_width: 9,
                depth: self.depth,
                limit: self.limit,
            })
        }
        fn token_room(&self) -> (usize, usize) {
            (0, usize::from(self.writer))
        }
        fn physical(&self, _: &Graph) -> Physical {
            Physical {
                nodes_read: self.depth as u64,
                held: 100,
            }
        }
        fn settle(&self, _: &Graph, _: usize, _: u32) -> Result<Option<Settlement>, String> {
            assert!(self.writer);
            Ok(Some(first()))
        }
    }
    let step = |depth, limit, writer| PlacedStep {
        name: format!("read{depth}"),
        from: "x".into(),
        to: "y".into(),
        rows: true,
        reads: vec![],
        op: StepOperator::Other(Arc::new(Consumer {
            depth,
            limit,
            writer,
        })),
    };
    let mut doc = crate::compose::Document::new(StateBudgets {
        max_nodes: 2,
        max_edges: 12,
        max_dense_values: 10,
    });
    for _ in 0..5 {
        doc.push(7).unwrap();
    }
    for reverse in [false, true] {
        for (limit, reads) in [(4, 5), (5, 4), (5, 5)] {
            let mut g = doc.graph().clone();
            let before = g.clone();
            let mut order = [step(2, 10, true), step(5, limit, false)];
            if reverse {
                order.reverse();
            }
            let mut costs = StepCosts::default();
            let result = settle(
                &mut g,
                &order,
                &[&order[0], &order[1]],
                &[],
                1,
                (None, 0),
                crate::compose::steps::Account {
                    limits: StepLimits {
                        max_nodes_read: reads,
                        max_held: 100,
                    },
                    costs: &mut costs,
                    cancel: &|| false,
                    prepared: &mut crate::compose::steps::Prepared::default(),
                },
            );
            if limit == 5 && reads == 5 {
                assert_eq!(result.unwrap().len(), 1);
                assert_eq!(costs.nodes_read_bound, 7);
                assert!(g
                    .occurrences(crate::lexical::FORM, 9, 5)
                    .unwrap()
                    .runs(5)
                    .unwrap()
                    .stored());
            } else {
                let reason = result.unwrap_err();
                assert!(
                    reason.contains(if limit == 4 { "Limit" } else { "read5" }),
                    "{reason}"
                );
                assert_eq!(costs, StepCosts::default());
                assert_eq!(g.first_difference(&before, &|_| false), None);
                assert_eq!(g.mutation_revision(), before.mutation_revision());
            }
        }
    }
}
