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
    let read_with =
        |mode: Mode, by: Option<[u8; 32]>, caps: &[(qlm_program::capability::Id, String)]| {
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
                caps,
                crate::cycle::Search::EXHAUSTIVE.content_id(),
            )
            .map(|(d, _)| d.items[2].op.clone())
        };
    let resolve = |mode, by| read_with(mode, by, &[]);
    let other = qlm_program::capability::Id::from_bytes([8; 32]);
    let acquired = |label: &str| {
        read_with(
            Mode::Acquired,
            Some(other.bytes()),
            &[(other, label.into())],
        )
    };
    assert!(acquired("another label").is_err());
    assert_eq!(
        acquired("ADD").unwrap(),
        Some(Transform::Capability {
            id: other,
            name: "ADD".into()
        })
    );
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

#[test]
fn repeated_result_occurrences_recover_the_live_policy_parent() {
    use crate::quantity::{
        graph::{derive_on_graph, uses},
        DeriveConfig, Operand,
    };
    use crate::{Derivation, DerivationPolicy, PolicyError, PolicyIdentity, QuantityState};
    use qlm_alu::AluOp;
    use qlm_wgraph::NodeKind;
    struct Prefer(usize);
    impl DerivationPolicy for Prefer {
        fn identity(&self) -> PolicyIdentity {
            PolicyIdentity::Caller
        }
        fn score(
            &mut self,
            _: &QuantityState,
            _: &[Derivation],
            new: std::ops::Range<usize>,
        ) -> Result<Vec<f64>, PolicyError> {
            Ok(new.map(|i| f64::from(i == self.0)).collect())
        }
    }
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 200,
        max_edges: 128,
        max_dense_values: 0,
    });
    let t = QuantityTypes::intern(&mut g);
    let alu = Alu::new(Limits::bounded(256, 4096));
    let tokens = ["2", "3", "7", "."].map(String::from);
    let state = crate::transitional::quantity_state(
        &tokens,
        &QuantityLexicon {
            max_chars: 40,
            sentence_end: [".".to_string()].into(),
            ..Default::default()
        },
        &alu,
    )
    .unwrap();
    let records = write_records_bound(&state, &mut g, &t, &[]).unwrap();
    assert_eq!(records.len(), 3);
    let mut cfg = DeriveConfig {
        ops: vec![AluOp::Add],
        depth: 1,
        beam: 1,
        bound_from: 1,
        max_abs: None,
        capabilities: vec![],
        max_expansions: 200,
        max_work: 65536,
    };
    let original = g.add_node(NodeKind::Goal, QuantityOpProv::goal()).unwrap();
    let (_, results) = derive_on_graph(
        &state,
        &mut Prefer(3),
        &cfg,
        &alu,
        &mut g,
        &t,
        &records,
        original,
    )
    .unwrap();
    for &n in &results[3..] {
        g.set_attr(n, t.committed, Value::Bool(true)).unwrap();
    }
    cfg.ops.push(AluOp::Add);
    cfg.depth = 2;
    for index in [3, 4] {
        let mut g = g.clone();
        let goal = g.add_node(NodeKind::Goal, QuantityOpProv::goal()).unwrap();
        let (live, physical) = derive_on_graph(
            &state,
            &mut Prefer(index),
            &cfg,
            &alu,
            &mut g,
            &t,
            &records,
            goal,
        )
        .unwrap();
        assert_eq!(physical[3], physical[4]);
        let rebuilt = |g: &Graph| derivations_of(g, goal, &t, &state, &[None; 3], &[], live.search);
        let (replay, nodes) = rebuilt(&g).unwrap();
        assert_eq!(live.items, replay.items);
        assert_eq!(physical, nodes);
        assert_eq!(live.probs, replay.probs);
        assert!(replay
            .items
            .iter()
            .any(|d| d.operands.contains(&Operand::Derived(index))));
        let role = g.types.get(uses::PARENTS).unwrap();
        let Some(Value::Int(uses)) = g.attr(goal, role) else {
            panic!("no witnesses")
        };
        let bytes = uses.to_signed_bytes_be();
        for change in [0, 8, 16, 24, bytes.len()] {
            let mut buf = bytes.clone();
            if change == bytes.len() {
                buf.extend_from_slice(&bytes[1..25]);
            } else {
                buf[change] = 255;
            }
            let mut invalid = g.clone();
            invalid
                .set_attr(
                    goal,
                    role,
                    Value::Int(qlm_alu::BigInt::from_signed_bytes_be(&buf)),
                )
                .unwrap();
            assert!(rebuilt(&invalid).is_err());
        }
        for v in [
            Value::Bool(true),
            Value::int(1),
            Value::Int(qlm_alu::BigInt::from(1) << 16384usize),
        ] {
            let mut invalid = g.clone();
            invalid.set_attr(goal, role, v).unwrap();
            assert!(rebuilt(&invalid).is_err());
        }

        // Holds keep the index live until the final release. Neither a
        // live nor an expired Goal may admit another read in its place.
        let attempt = |g: &mut Graph| {
            let before = g.mutation_revision();
            let err = derive_on_graph(
                &state,
                &mut Prefer(index),
                &cfg,
                &alu,
                g,
                &t,
                &records,
                goal,
            )
            .unwrap_err();
            assert!(err.contains("fresh Goal"));
            assert_eq!(before, g.mutation_revision());
        };
        attempt(&mut g);
        let rel = g.types.id("test.offer");
        for &holder in &records[..2] {
            g.add_edge(holder, rel, goal, 1.).unwrap();
        }
        for (i, &holder) in records[..2].iter().enumerate() {
            let writes = crate::cycle::selection::expire(&g, goal, holder, "test.offer", &[]);
            crate::cycle::apply_writes(&mut g, None, &writes).unwrap();
            if i == 0 {
                assert_eq!(rebuilt(&g).unwrap().0.items, live.items);
            } else {
                assert_eq!(g.attr(goal, role), Some(&Value::Bool(false)));
                assert!(rebuilt(&g).is_err());
            }
            attempt(&mut g);
        }
    }
}
