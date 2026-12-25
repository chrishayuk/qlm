//! The equivalence rule (constitution rule 4): which existing Result an application is.
use super::*;
use crate::cycle::selection::names;
use crate::quantity::graph::write_result;
use qlm_wgraph::{Mode, ModelRef, NodeKind, Predict, Provenance, StateBudgets};

fn equivalent(
    g: &Graph,
    t: &CycleTypes,
    prov: &Provenance,
    operands: &[NodeId],
    level: Option<&Value>,
) -> Result<Option<NodeId>, StepRefusal> {
    equivalent_where(|_, _| true, g, t, prov, operands, level)
}

fn graph() -> (Graph, CycleTypes) {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 1 << 16,
        max_edges: 1 << 16,
        max_dense_values: 0,
    });
    // one Token (node 0): a saying, where a test needs one
    g.add(1);
    let t = CycleTypes::intern(&mut g, crate::compose::SESSION_EFFECT_ROLES);
    (g, t)
}

fn prov(id: u8) -> Provenance {
    Provenance {
        mode: Mode::Supplied,
        by: Some(ModelRef([id; 32])),
        op: "ADD".into(),
    }
}

/// A committed (retained) Result of 7 from `from`, at level 1.
fn retained(g: &mut Graph, t: &CycleTypes, p: Provenance, from: &[NodeId]) -> NodeId {
    let r = write_result(
        g,
        (t.quantity.value, t.quantity.derived_from),
        Value::int(7),
        from,
        p,
    )
    .unwrap();
    g.set_attr(r, t.quantity.level, Value::int(1)).unwrap();
    let c = g.types.id(names::COMMITTED);
    g.set_attr(r, c, Value::Bool(true)).unwrap();
    r
}

fn operands(g: &mut Graph) -> [NodeId; 2] {
    let p = Provenance {
        mode: Mode::Observed,
        by: None,
        op: "record".into(),
    };
    [0, 1].map(|_| g.add_node(NodeKind::Quantity, p.clone()).unwrap())
}

#[test]
fn an_application_is_the_retained_result_with_its_content_id_operands_and_level() {
    let (mut g, t) = graph();
    let [a, b] = operands(&mut g);
    let r = retained(&mut g, &t, prov(1), &[a, b]);
    let one = Some(Value::int(1));
    assert_eq!(
        equivalent(&g, &t, &prov(1), &[a, b], one.as_ref()),
        Ok(Some(r))
    );
    // another operation with the same name (another content id), the operands in the other order, another level
    assert_eq!(
        equivalent(&g, &t, &prov(2), &[a, b], one.as_ref()),
        Ok(None)
    );
    assert_eq!(
        equivalent(&g, &t, &prov(1), &[b, a], one.as_ref()),
        Ok(None)
    );
    assert_eq!(
        equivalent(&g, &t, &prov(1), &[a, b], Some(&Value::int(2))),
        Ok(None)
    );
    assert_eq!(equivalent(&g, &t, &prov(1), &[a], one.as_ref()), Ok(None));
    assert_eq!(equivalent(&g, &t, &prov(1), &[], one.as_ref()), Ok(None));
}

#[test]
fn only_retained_and_eligible_results_are_reused() {
    let (mut g, t) = graph();
    let [a, b] = operands(&mut g);
    let one = Some(Value::int(1));
    // a fresh candidate (not held by a saying, not committed) is not retained work
    let fresh = write_result(
        &mut g,
        (t.quantity.value, t.quantity.derived_from),
        Value::int(7),
        &[a, b],
        prov(1),
    )
    .unwrap();
    g.set_attr(fresh, t.quantity.level, Value::int(1)).unwrap();
    assert_eq!(
        equivalent(&g, &t, &prov(1), &[a, b], one.as_ref()),
        Ok(None)
    );
    // a Result a saying holds, whose operand an edit then superseded, is history: not reused (a committed one is
    // authoritative and stays current: an edit under it is refused before mutation)
    let r = write_result(
        &mut g,
        (t.quantity.value, t.quantity.derived_from),
        Value::int(7),
        &[a, b],
        prov(1),
    )
    .unwrap();
    g.set_attr(r, t.quantity.level, Value::int(1)).unwrap();
    let said = g.token_nodes()[0];
    let e = g.types.id(names::EXPRESSES);
    g.add_edge(said, e, r, 1.0).unwrap();
    assert_eq!(
        equivalent(&g, &t, &prov(1), &[a, b], one.as_ref()),
        Ok(Some(r))
    );
    let p = g.provenance(a).unwrap().clone();
    let a2 = g.add_node(NodeKind::Quantity, p).unwrap();
    let v = g.types.id(crate::effects::state::names::VERSION_OF);
    g.add_edge(a2, v, a, 1.0).unwrap();
    assert_eq!(
        equivalent(&g, &t, &prov(1), &[a, b], one.as_ref()),
        Ok(None)
    );
}

#[test]
fn two_retained_results_that_are_one_computation_are_refused_never_one_picked() {
    let (mut g, t) = graph();
    let [a, b] = operands(&mut g);
    let first = retained(&mut g, &t, prov(1), &[a, b]);
    let second = retained(&mut g, &t, prov(1), &[a, b]);
    let got = equivalent(&g, &t, &prov(1), &[a, b], Some(&Value::int(1)));
    assert_eq!(
        got,
        Err(StepRefusal::new(RefusalReason::Undecided(
            Undecided::Ambiguous { first, second }
        )))
    );
    // not an evaluation of the candidate: a cut, so the search that met it is not complete
    assert_eq!(got.unwrap_err().reason.class(), RefusalClass::Undecided);
}

/// Guardian, 11:10 and 15:11: the reverse index lists a Result once per edge, so one Result from [a, a] was met twice
/// and refused as two. Ambiguity is over distinct Result nodes; order and multiplicity still decide the match.
#[test]
fn a_result_with_a_repeated_operand_is_one_result_in_every_position() {
    let one = Some(Value::int(1));
    for at in 0..4 {
        let (mut g, t) = graph();
        let [a, b] = operands(&mut g);
        let from = [vec![a, a], vec![a, a, b], vec![a, b, a], vec![b, a, a]][at].clone();
        let r = retained(&mut g, &t, prov(1), &from);
        assert_eq!(
            equivalent(&g, &t, &prov(1), &from, one.as_ref()),
            Ok(Some(r)),
            "{from:?}"
        );
        // multiplicity is part of the computation: [a] or [a, a, a] is another one
        let fewer: Vec<NodeId> = from[1..].to_vec();
        assert_eq!(
            equivalent(&g, &t, &prov(1), &fewer, one.as_ref()),
            Ok(None),
            "{from:?}"
        );
        let more: Vec<NodeId> = [from.clone(), vec![a]].concat();
        assert_eq!(
            equivalent(&g, &t, &prov(1), &more, one.as_ref()),
            Ok(None),
            "{from:?}"
        );
    }
    // two distinct Results that are both x + x are still refused, never one picked
    let (mut g, t) = graph();
    let [a, _] = operands(&mut g);
    let first = retained(&mut g, &t, prov(1), &[a, a]);
    let second = retained(&mut g, &t, prov(1), &[a, a]);
    assert_eq!(
        equivalent(&g, &t, &prov(1), &[a, a], one.as_ref()),
        Err(StepRefusal::new(RefusalReason::Undecided(
            Undecided::Ambiguous { first, second }
        )))
    );
}

/// Eligibility the graph cannot decide (a dependency cycle) is typed and a cut, never read as either answer.
#[test]
fn undecidable_eligibility_is_typed_and_a_cut() {
    let (mut g, t) = graph();
    let [a, b] = operands(&mut g);
    // a Result a saying holds (a committed one is eligible without a walk)
    let r = write_result(
        &mut g,
        (t.quantity.value, t.quantity.derived_from),
        Value::int(7),
        &[a, b],
        prov(1),
    )
    .unwrap();
    g.set_attr(r, t.quantity.level, Value::int(1)).unwrap();
    let said = g.token_nodes()[0];
    let e = g.types.id(names::EXPRESSES);
    g.add_edge(said, e, r, 1.0).unwrap();
    // a's identity is r: the walk from r over its dependencies meets r again
    let is = g.types.id(names::IDENTITY);
    g.add_edge(a, is, r, 1.0).unwrap();
    let got = equivalent(&g, &t, &prov(1), &[a, b], Some(&Value::int(1))).unwrap_err();
    assert!(
        matches!(
            got.reason,
            RefusalReason::Undecided(Undecided::Eligibility(_))
        ),
        "{got:?}"
    );
    assert_eq!(got.reason.class(), RefusalClass::Undecided);
}

/// A Result without a value is not a computation to reuse (guardian, 16:4x on #225: no new untyped refusal for it).
#[test]
fn a_result_without_a_value_is_never_equivalent() {
    let (mut g, t) = graph();
    let [a, b] = operands(&mut g);
    let r = g.add_node(NodeKind::Result, prov(1)).unwrap();
    for o in [a, b] {
        g.add_edge(r, t.quantity.derived_from, o, 1.0).unwrap();
    }
    g.set_attr(r, t.quantity.level, Value::int(1)).unwrap();
    let c = g.types.id(names::COMMITTED);
    g.set_attr(r, c, Value::Bool(true)).unwrap();
    assert_eq!(
        equivalent(&g, &t, &prov(1), &[a, b], Some(&Value::int(1))),
        Ok(None)
    );
}

#[test]
fn repeated_identified_operands_reuse_only_under_the_current_revision() {
    use crate::cycle::{apply_writes, identity::IdentityReason, GraphWrite, Place};
    let (mut g, t) = graph();
    let [a, b] = operands(&mut g);
    let identify = |g: &mut Graph| {
        let to = g.add_node(NodeKind::Result, prov(2)).unwrap();
        apply_writes(
            g,
            None,
            &[GraphWrite::Identity {
                mention: Place::Node(a),
                candidates: vec![(Place::Node(to), 1., IdentityReason::Said)],
            }],
        )
        .unwrap();
    };
    identify(&mut g);
    let r = retained(&mut g, &t, prov(1), &[a, a, b]);
    let find = |g: &Graph, ops: &[NodeId]| equivalent(g, &t, &prov(1), ops, Some(&Value::int(1)));
    assert_eq!(find(&g, &[a, a, b]), Ok(Some(r)));
    assert_eq!(find(&g, &[a, b]), Ok(None));
    assert_eq!(find(&g, &[a, b, a]), Ok(None));
    identify(&mut g);
    assert_eq!(find(&g, &[a, a, b]), Ok(None));
}
