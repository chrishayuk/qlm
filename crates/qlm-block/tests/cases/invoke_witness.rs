use super::*;

fn projection(bits: Option<u64>) -> Invocable {
    let mut c = caps(&["arithmetic.add"]).remove(0);
    c.name = "project".into();
    c.op=qlm_synth::json::operation_from_json(&serde_json::json!({
        "frame":{"data":4,"constants":[0,1]},
        "interface":{"inputs":[1,2],"output":0,"memory":"none","steps":{"base":6,"per_unit":4,"max":16384}},
        "nodes":[["COPY",0,1,1,4,4,[1,1,1]]],"operations":[]
    })).unwrap();
    c.id = qlm_program::capability::id(&c.op).unwrap();
    if let Some(result_bits) = bits {
        let mut contracts = Contracts::new();
        let id = contracts
            .insert(Contract {
                program: c.id,
                inputs: vec![
                    Input {
                        kind: Type::Integer,
                        min: 0.into(),
                        max: 100.into()
                    };
                    2
                ],
                outputs: vec![Type::Integer],
                limits: Limits {
                    total_steps: 50,
                    result_bits,
                    work_bits: 256,
                    store_bits: 4096,
                },
                calls: Default::default(),
            })
            .unwrap();
        c.contract = Some(Arc::new(Plan::new(&contracts, id, &c.op).unwrap()));
    }
    c.check().unwrap();
    c
}
#[test]
fn copy_output_obeys_the_same_result_limit_on_first_use_and_reuse() {
    for c in [projection(None), projection(Some(10))] {
        let mut cfg = config(1, 32, Bindings::Distinct);
        cfg.search = Search::EXHAUSTIVE;
        cfg.max_rejected_nodes = 0;
        let (mut g, t) = graph();
        let ins = [quantity(&mut g, &t, 17), quantity(&mut g, &t, 5)];
        let a = qlm_alu::Alu::new(qlm_alu::Limits::bounded(3, 256));
        let tr = InvokeTransform {
            caps: std::slice::from_ref(&c),
            alu: &a,
            binding: Binding::Exhaustive {
                bound: None,
                scorer: &All,
            },
        };
        let trial =
            |g: &mut Graph| run_cycle(g, &t, None, &ins, &[], &[&tr], &accept, &cfg, None).unwrap();
        let cold = trial(&mut g);
        commit(&mut g, &cold);
        let warm = trial(&mut g);
        let values = |x: &CycleOutcome| {
            x.chains
                .iter()
                .map(|ch| value(&g, &t, last(ch)))
                .collect::<Vec<_>>()
        };
        assert_eq!(values(&cold), vec![Some(5)]);
        assert_eq!(values(&cold), values(&warm));
        assert_eq!(warm.bound_refused_by_kind, cold.bound_refused_by_kind);
        assert_eq!(cold.bound_refused_by_kind[0], 1);
        for limit in [1, 2] {
            cfg.max_work[0] = limit;
            let out = run_cycle(&mut g, &t, None, &ins, &[], &[&tr], &accept, &cfg, None).unwrap();
            assert_eq!(out.bound_refused_by_kind[0], 1);
            assert_eq!(out.work_by_kind[0], 1);
            assert_eq!(out.chains.len(), 1);
            assert_eq!(last(&out.chains[0]), last(&cold.chains[0]));
        }
    }
}
#[test]
fn distinguish_offer_after_use() {
    let mut cs = caps(&["arithmetic.add", "arithmetic.add"]);
    cs[0].domain = Domain::Any;
    let trial = |score| {
        let (mut g, t) = graph();
        let ins = [quantity(&mut g, &t, 7), quantity(&mut g, &t, 5)];
        let bind = BindTable::new(0.5).unwrap();
        let address = by_depth(vec![score]);
        let tr = InvokeTransform {
            caps: &cs,
            alu: &alu(),
            binding: Binding::Counted {
                address: &address,
                bind: &bind,
                extra: None,
            },
        };
        let cfg = config(1, 32, Bindings::Distinct);
        let out = run_cycle(&mut g, &t, None, &ins, &[], &[&tr], &accept, &cfg, None).unwrap();
        (
            fingerprint(&g),
            out.chains
                .iter()
                .map(|ch| ch.offers.clone())
                .collect::<Vec<_>>(),
        )
    };
    let left = trial(vec![0., f64::NEG_INFINITY]);
    let right = trial(vec![f64::NEG_INFINITY, 0.]);
    assert_ne!(left.0, right.0);
    assert_ne!(left.1, right.1);
}
#[test]
fn direct_counted_call_rejects_a_mismatched_program_body() {
    let cs = caps(&["arithmetic.add", "arithmetic.multiply"]);
    let mut add = cs[0].clone();
    add.op = cs[1].op.clone();
    assert!(add.check().is_err());
    add.work = 0;
    assert_eq!(
        add.apply_counted(&[Value::int(1), Value::int(2)], &alu()),
        (None, false, 0)
    );
    add.work = cs[0].work;
    let out = add.apply_counted(&[Value::int(7), Value::int(5)], &alu());
    assert_eq!(out, (None, false, 0));
}
#[test]
fn supplied_primitive_provenance_agrees_with_the_cycle() {
    let mut c = qlm_block::quantity::supplied::supplied(qlm_alu::AluOp::Add).unwrap();
    c.name = "observed.alias".into();
    c.check().unwrap();
    let (mut g, t) = graph();
    let ins = [quantity(&mut g, &t, 7), quantity(&mut g, &t, 5)];
    let mut other = g.clone();
    let bind = BindTable::new(0.5).unwrap();
    let input = operands(&other, &t.quantity, &|_| vec![]).unwrap();
    let goal = other.add_node(NodeKind::Goal, observed()).unwrap();
    let cfg = InvokeConfig {
        top_caps: 8,
        max_operands: 16,
        max_bindings: 256,
        bindings: Bindings::Distinct,
        require: None,
        write: true,
    };
    let writer = invoke_step(
        &mut other,
        &t.quantity,
        goal,
        std::slice::from_ref(&c),
        &[0.],
        &bind,
        &input,
        &cfg,
        &alu(),
    )
    .unwrap();
    let address = by_depth(vec![vec![0.]]);
    let tr = InvokeTransform {
        caps: std::slice::from_ref(&c),
        alu: &alu(),
        binding: Binding::Counted {
            address: &address,
            bind: &bind,
            extra: None,
        },
    };
    let cycle = run_cycle(
        &mut g,
        &t,
        None,
        &ins,
        &[],
        &[&tr],
        &accept,
        &config(1, 32, Bindings::Distinct),
        None,
    )
    .unwrap();
    let n = last(&cycle.chains[0]);
    let w = writer
        .iter()
        .find(|w| w.operands == derived_from(&g, &t, n))
        .unwrap();
    assert_eq!(g.provenance(n), other.provenance(w.node.unwrap()));
}

#[test]
fn a_second_offer_can_reuse_the_value_without_rewriting_the_producer() {
    let mut caps = caps(&["arithmetic.add", "arithmetic.add"]);
    caps[0].domain = Domain::Any;
    for _ in 0..2 {
        let (mut g, t) = graph();
        let ins = [quantity(&mut g, &t, 7), quantity(&mut g, &t, 5)];
        let first = search(&mut g, &t, &ins, &caps[..1]);
        let nodes = commit(&mut g, &first);
        assert_eq!(nodes.len(), 2);
        let origin = g.types.get("invoke.producer.v1").unwrap();
        let before = fingerprint(&g);
        let next = search(&mut g, &t, &ins, &caps[1..]);
        assert_eq!(next.work_by_kind, [0; 3]);
        assert_eq!(next.chains.iter().map(last).collect::<Vec<_>>(), nodes);
        for (a, b) in first.chains.iter().zip(&next.chains) {
            let producer = a.offers[0].unwrap();
            assert_ne!(producer, b.offers[0].unwrap());
            assert_eq!(
                g.attr(last(b), origin),
                Some(&Value::Int(qlm_alu::BigInt::from_signed_bytes_be(
                    &producer.bytes()
                )))
            );
        }
        assert_eq!(fingerprint(&g), before);
        caps.reverse();
    }
}

#[test]
fn a_scored_parent_is_the_selected_use_not_the_first_or_last_use_of_a_node() {
    use qlm_block::quantity::graph::{derive_on_graph, write_records};
    use qlm_block::quantity::{DeriveConfig, QuantityState, Record};
    struct Prefer(usize);
    impl qlm_block::DerivationPolicy for Prefer {
        fn identity(&self) -> qlm_block::PolicyIdentity {
            qlm_block::PolicyIdentity::Caller
        }
        fn score(
            &mut self,
            _: &QuantityState,
            items: &[qlm_block::Derivation],
            new: std::ops::Range<usize>,
        ) -> Result<Vec<f64>, qlm_block::PolicyError> {
            Ok(new
                .map(|i| {
                    if items[i]
                        .operands
                        .contains(&qlm_block::Operand::Derived(self.0))
                    {
                        8.
                    } else if i == self.0 {
                        3.
                    } else {
                        0.
                    }
                })
                .collect())
        }
    }
    let mut cs = caps(&["arithmetic.add", "arithmetic.add"]);
    cs[0].domain = Domain::Any;
    let state = QuantityState {
        tokens: vec!["2".into(), "3".into(), "7".into()],
        sentences: std::iter::once(0..3).collect(),
        question: Some(0),
        records: [2, 3, 7]
            .into_iter()
            .enumerate()
            .map(|(position, x)| Record {
                value: Value::int(x),
                sentence: 0,
                position,
                word: false,
            })
            .collect(),
    };
    let cfg = DeriveConfig {
        ops: vec![],
        depth: 2,
        beam: 1,
        max_abs: None,
        bound_from: 1,
        capabilities: cs,
        max_expansions: 200,
        max_work: 65536,
    };
    let (mut g, t) = graph();
    let recs = write_records(&state, &mut g, &t.quantity).unwrap();
    let mut warm = g.clone();
    let prior = search(&mut warm, &t, &recs, &cfg.capabilities[..1]);
    assert_eq!(commit(&mut warm, &prior).len(), 6);
    for index in [3, 4] {
        let run = |mut graph: Graph| {
            let goal = graph.add_node(NodeKind::Goal, observed()).unwrap();
            derive_on_graph(
                &state,
                &mut Prefer(index),
                &cfg,
                &alu(),
                &mut graph,
                &t.quantity,
                &recs,
                goal,
            )
            .unwrap()
        };
        let (cold, distinct) = run(g.clone());
        let (held, shared) = run(warm.clone());
        assert_ne!(distinct[3], distinct[4]);
        assert_eq!(shared[3], shared[4]);
        assert_eq!(cold.values(), held.values());
        assert_eq!(cold.items, held.items);
        assert_eq!(cold.probs, held.probs);
        assert_eq!(cold.scores, held.scores);
        assert!(held
            .items
            .iter()
            .any(|item| item.operands.contains(&qlm_block::Operand::Derived(index))));
    }
}

#[test]
fn a_checked_move_can_transport_a_value_that_the_block_cannot_admit() {
    use qlm_program::{
        contract::{Limit, Outcome},
        exec::{call_checked, Remembered, Work},
    };
    let offer = projection(Some(3));
    let args = [Value::int(17), Value::int(5)];
    let mut memo = Remembered::new(1);
    for cached in [false, true] {
        let call = call_checked(
            &offer.op,
            offer.contract.as_ref().unwrap(),
            &args,
            &mut memo,
            &mut Work::new(8),
        );
        assert_eq!(call.remembered, cached);
        assert_eq!(call.outcome, Outcome::Success(vec![Value::int(17)]));
    }
    assert_eq!(
        offer.apply_outcome(&args, &alu(), 1).outcome,
        Outcome::Exhausted(Limit::ResultBits)
    );
}

fn local_limit(nested: bool) -> Invocable {
    use qlm_program::graph::{Action, Call, Control, GraphNode, Next, ProgramGraph};
    let mut c = projection(Some(16));
    let mut inner = c.contract.take().unwrap().contract.clone();
    let action = c.op.graph.nodes[0].action.clone();
    c.op.graph = ProgramGraph::new(vec![
        GraphNode {
            action: action.clone(),
            control: Control::Always(Some(Next::Node(1))),
        },
        GraphNode {
            action,
            control: Control::Always(Some(Next::Halt)),
        },
    ]);
    c.id = qlm_program::capability::id(&c.op).unwrap();
    inner.program = c.id;
    inner.limits.total_steps = 1;
    let mut all = Contracts::new();
    let child = all.insert(inner).unwrap();
    if !nested {
        c.contract = Some(Arc::new(Plan::new(&all, child, &c.op).unwrap()));
        return c;
    }
    let mut parent = projection(Some(16));
    let mut top = parent.contract.take().unwrap().contract.clone();
    let call = Call::new(0, parent.op.outputs[0], parent.op.inputs.clone());
    parent.op.graph = ProgramGraph::new(vec![GraphNode {
        action: Action::Call(call),
        control: Control::Always(Some(Next::Halt)),
    }]);
    parent.op.graph.operations = vec![c.op];
    parent.id = qlm_program::capability::id(&parent.op).unwrap();
    top.program = parent.id;
    top.calls.insert(c.id, child);
    let id = all.insert(top).unwrap();
    parent.contract = Some(Arc::new(Plan::new(&all, id, &parent.op).unwrap()));
    parent
}

#[test]
fn a_checked_local_cut_leaves_the_rest_of_the_account_for_siblings() {
    use qlm_block::invoke::Classified;
    let args = [Value::int(17), Value::int(5)];
    for (nested, cost) in [(false, 1), (true, 2)] {
        let pair = [local_limit(nested), projection(None)];
        let cap = &pair[0];
        let a = alu();
        let cut = cap.apply_outcome(&args, &a, 10);
        assert_eq!(cut.steps, cost);
        assert!(matches!(cap.classify(cut, 10), Classified::ExecBound));
        // A true tie uses all of the caller's smaller allowance.
        assert!(matches!(
            cap.classify(cap.apply_outcome(&args, &a, cost), cost),
            Classified::Spent
        ));
        for limit in [10, 65536, 131072] {
            let (mut g, t) = graph();
            let ins = [quantity(&mut g, &t, 17), quantity(&mut g, &t, 5)];
            let mut cfg = config(1, 32, Bindings::Distinct);
            cfg.search = Search::EXHAUSTIVE;
            cfg.max_work[0] = limit;
            let tr = InvokeTransform {
                caps: &pair,
                alu: &a,
                binding: Binding::Exhaustive {
                    bound: None,
                    scorer: &All,
                },
            };
            let run = run_cycle(&mut g, &t, None, &ins, &[], &[&tr], &accept, &cfg, None).unwrap();
            assert_eq!(run.work_by_kind[0], 2 * (cost + 1));
            assert_eq!(run.bound_refused_by_kind[0], 2);
            assert_eq!(
                run.chains
                    .iter()
                    .map(|c| value(&g, &t, last(c)))
                    .collect::<Vec<_>>(),
                [Some(17), Some(5)]
            );
        }
    }
}
