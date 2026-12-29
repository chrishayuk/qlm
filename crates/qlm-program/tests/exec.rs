//! Direct execution of program graphs: the same trace as the rule executor on graphs without
//! calls; calls of operations (programs promoted to one action) executed exactly, nested calls,
//! the callee's step allowance, and structural checks.

use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_program::exec::{self, ExecError, Work};
use qlm_program::graph::{
    Action, Call, Control, GraphError, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound,
};
use qlm_program::step::{Budget, Instr, Machine, Operand};
use qlm_program::store::{Capacity, Reg, Store};

fn apply(op: AluOp, dst: usize, a: usize, b: usize) -> Action {
    Action::Instr(Instr::Apply {
        op,
        dst: Reg(dst),
        args: vec![Operand::Reg(Reg(a)), Operand::Reg(Reg(b))],
    })
}

fn int(v: i64) -> Value {
    Value::Int(BigInt::from(v))
}

/// r0 += r1 * r2 by repeated addition; registers 3 and 4 hold 0 and 1.
fn mul() -> ProgramGraph {
    let cmp = |cells| Control::Compare {
        a: Reg(1),
        b: Reg(3),
        cells,
    };
    ProgramGraph::new(vec![
        GraphNode {
            action: apply(AluOp::Sub, 1, 1, 4),
            control: cmp([Some(Next::Halt), Some(Next::Node(1)), Some(Next::Node(1))]),
        },
        GraphNode {
            action: apply(AluOp::Add, 0, 0, 2),
            control: cmp([Some(Next::Node(0)), Some(Next::Halt), Some(Next::Node(0))]),
        },
    ])
}

fn mul_operation(per_unit: u64) -> Operation {
    Operation {
        graph: mul(),
        data: 3,
        constants: vec![int(0), int(1)],
        inputs: vec![Reg(1), Reg(2)],
        outputs: vec![Reg(0)],
        steps: StepBound {
            base: 4,
            per_unit,
            max: 1 << 20,
        },
        memory: Memory::None,
    }
}

fn machine(regs: &[i64], constants: &[usize], steps: u64) -> Machine {
    let mut store = Store::new(
        regs.iter().map(|&v| int(v)).collect(),
        Capacity {
            cells: 0,
            bits: 1 << 16,
        },
    )
    .unwrap();
    for &r in constants {
        store.protect(Reg(r)).unwrap();
    }
    let budget = Budget {
        steps,
        trace_bits: 1 << 30,
    };
    Machine::new(store, Alu::new(Limits::bounded(1024, 4096)), budget)
}

/// One node `r0 := L0(r1, r2)`, then halt; registers 0..=2 data, 3 = 0, 4 = 1.
fn host(operation: Operation) -> ProgramGraph {
    ProgramGraph {
        nodes: vec![GraphNode {
            action: Action::Call(Call {
                operation: 0,
                dsts: vec![Reg(0)],
                args: vec![Reg(1), Reg(2)],
                window: None,
            }),
            control: Control::Always(Some(Next::Halt)),
        }],
        operations: vec![operation],
    }
}

#[test]
fn same_trace_as_the_rule_executor_without_calls() {
    for n in 0..6 {
        for k in [-3, 0, 7] {
            let regs = [0, n, k, 0, 1];
            let mut a = machine(&regs, &[3, 4], 1000);
            let mut b = machine(&regs, &[3, 4], 1000);
            let ra = exec::run(&mut a, &mul(), &mut Work::new(1 << 24));
            let rb = qlm_program::rules::run(
                &mut b,
                &mul().to_rules().unwrap(),
                "start",
                &mut Vec::new(),
            );
            assert_eq!(ra.is_ok(), rb.is_ok());
            assert_eq!(a.trace(), b.trace(), "n {n} k {k}");
            assert_eq!(a.store().register_values(), b.store().register_values());
        }
    }
}

#[test]
fn a_call_is_one_step_of_the_caller_and_exact() {
    for (n, k) in [(0, 5), (3, 4), (6, -7)] {
        let mut m = machine(&[0, n, k, 0, 1], &[3, 4], 2);
        exec::run(&mut m, &host(mul_operation(4)), &mut Work::new(1 << 24)).unwrap();
        assert_eq!(m.store().reg(Reg(0)).unwrap(), &int(n * k));
        assert_eq!(m.steps_used(), 2, "the call's WRITE and the HALT");
        // the caller's arguments are untouched: the callee ran in its own frame
        assert_eq!(m.store().reg(Reg(1)).unwrap(), &int(n));
    }
}

#[test]
fn values_beyond_64_bits_are_exact() {
    let big = 1i64 << 40;
    let mut m = machine(&[0, 3, big, 0, 1], &[3, 4], 2);
    exec::run(&mut m, &host(mul_operation(4)), &mut Work::new(1 << 24)).unwrap();
    assert_eq!(m.store().reg(Reg(0)).unwrap(), &int(3 * big));
}

#[test]
fn a_call_that_exceeds_its_allowance_fails() {
    // per_unit 0: 4 steps, enough for n = 1 (3 steps) but not n = 5
    let mut ok = machine(&[0, 1, 9, 0, 1], &[3, 4], 2);
    exec::run(&mut ok, &host(mul_operation(0)), &mut Work::new(1 << 24)).unwrap();
    let mut m = machine(&[0, 5, 9, 0, 1], &[3, 4], 2);
    let e = exec::run(&mut m, &host(mul_operation(0)), &mut Work::new(1 << 24)).unwrap_err();
    assert!(matches!(e, ExecError::Call { node: 0, .. }), "{e:?}");
    assert_eq!(m.store().reg(Reg(0)).unwrap(), &int(0), "nothing written");
}

#[test]
fn a_call_is_bounded_by_its_maximum_whatever_its_arguments() {
    // repeated addition counts down from 2^40: without `max` this call would run for 2^41 steps
    let mut op = mul_operation(4);
    op.steps.max = 1000;
    assert_eq!(exec::allowance(&op, &[int(1 << 40), int(1)]), 1000);
    let mut m = machine(&[0, 1 << 40, 1, 0, 1], &[3, 4], 2);
    let e = exec::run(&mut m, &host(op), &mut Work::new(1 << 24)).unwrap_err();
    assert!(matches!(e, ExecError::Call { node: 0, .. }), "{e:?}");
}

#[test]
fn nested_calls() {
    // square(x) = L0(x, x) with L0 = mul; the host calls square
    let square = Operation {
        graph: ProgramGraph {
            nodes: vec![GraphNode {
                action: Action::Call(Call {
                    operation: 0,
                    dsts: vec![Reg(0)],
                    args: vec![Reg(1), Reg(1)],
                    window: None,
                }),
                control: Control::Always(Some(Next::Halt)),
            }],
            operations: vec![mul_operation(4)],
        },
        data: 2,
        constants: vec![],
        inputs: vec![Reg(1)],
        outputs: vec![Reg(0)],
        steps: StepBound {
            base: 2,
            per_unit: 0,
            max: 1 << 20,
        },
        memory: Memory::None,
    };
    let g = ProgramGraph {
        nodes: vec![GraphNode {
            action: Action::Call(Call {
                operation: 0,
                dsts: vec![Reg(0)],
                args: vec![Reg(2)],
                window: None,
            }),
            control: Control::Always(Some(Next::Halt)),
        }],
        operations: vec![square],
    };
    let mut m = machine(&[0, 0, 12, 0, 1], &[3, 4], 2);
    exec::run(&mut m, &g, &mut Work::new(1 << 24)).unwrap();
    assert_eq!(m.store().reg(Reg(0)).unwrap(), &int(144));
}

#[test]
fn an_empty_cell_is_no_rule() {
    let mut g = mul();
    g.nodes[0].control = Control::Compare {
        a: Reg(1),
        b: Reg(3),
        cells: [None, Some(Next::Node(1)), Some(Next::Node(1))],
    };
    let mut m = machine(&[0, 0, 4, 0, 1], &[3, 4], 100);
    assert_eq!(
        exec::run(&mut m, &g, &mut Work::new(1 << 24)),
        Err(ExecError::NoRule { node: 0 })
    );
}

#[test]
fn malformed_calls_are_refused() {
    let mut wrong_arity = host(mul_operation(4));
    if let Action::Call(c) = &mut wrong_arity.nodes[0].action {
        c.args.pop();
    }
    assert_eq!(wrong_arity.validate(), Err(GraphError::BadCall(0)));
    let mut missing = host(mul_operation(4));
    missing.operations.clear();
    assert_eq!(missing.validate(), Err(GraphError::BadCall(0)));
    let mut bad_output = mul_operation(4);
    bad_output.outputs = vec![Reg(3)];
    assert_eq!(
        host(bad_output).validate(),
        Err(GraphError::BadOperation(0))
    );
    assert_eq!(
        host(mul_operation(4)).to_rules(),
        Err(GraphError::HasCalls(0))
    );
    let mut m = machine(&[0, 1, 1, 0, 1], &[3, 4], 10);
    assert!(matches!(
        exec::run(&mut m, &missing, &mut Work::new(1 << 24)),
        Err(ExecError::Graph(GraphError::BadCall(0)))
    ));
}

/// The public entry point refuses a malformed interface or a wrong argument count: no panic, and
/// never a missing argument taken as 0 (finding 5).
#[test]
fn a_direct_call_checks_the_interface_and_the_argument_count() {
    let alu = Alu::new(Limits::bounded(1024, 4096));
    let good = mul_operation(4);
    assert_eq!(
        exec::call_one(
            &good,
            &[int(3), int(4)],
            &alu,
            1 << 16,
            None,
            &mut Work::new(1 << 24)
        ),
        Ok(int(12))
    );
    for args in [vec![], vec![int(3)], vec![int(3), int(4), int(5)]] {
        assert!(
            exec::call_one(&good, &args, &alu, 1 << 16, None, &mut Work::new(1 << 24)).is_err(),
            "{} arguments",
            args.len()
        );
    }
    for input in [Reg(3), Reg(99)] {
        let mut bad = mul_operation(4);
        bad.inputs[0] = input; // a constant; past the end
        assert!(exec::call_one(
            &bad,
            &[int(3), int(4)],
            &alu,
            1 << 16,
            None,
            &mut Work::new(1 << 24)
        )
        .is_err());
        assert!(!bad.is_valid());
    }
    let mut twice = mul_operation(4);
    twice.inputs = vec![Reg(1), Reg(1)];
    assert!(!twice.is_valid(), "two arguments in one register");
}

/// An operation's own registers: it names none outside its frame and writes no constant.
#[test]
fn an_operation_names_only_its_own_registers_and_writes_no_constant() {
    for (dst, a) in [(3, 1), (9, 1), (0, 9)] {
        let mut op = mul_operation(4);
        op.graph.nodes[0].action = apply(AluOp::Add, dst, a, 1);
        assert!(!op.is_valid(), "dst {dst}, operand {a}");
        assert_eq!(host(op).validate(), Err(GraphError::BadOperation(0)));
    }
    let mut op = mul_operation(4);
    op.graph.nodes[0].control = Control::Compare {
        a: Reg(1),
        b: Reg(9),
        cells: [None; 3],
    };
    assert!(!op.is_valid(), "comparison outside the frame");
}

fn wrapped(inner: Operation) -> Operation {
    Operation {
        graph: ProgramGraph {
            nodes: vec![GraphNode {
                action: Action::Call(Call {
                    operation: 0,
                    dsts: vec![Reg(0)],
                    args: vec![Reg(1), Reg(2)],
                    window: None,
                }),
                control: Control::Always(Some(Next::Halt)),
            }],
            operations: vec![inner],
        },
        ..mul_operation(4)
    }
}

/// Nesting is bounded for callers of the library too.
#[test]
fn nesting_beyond_the_limit_is_refused() {
    let nest = |n: usize| (0..n).fold(mul_operation(4), |op, _| wrapped(op));
    let depth = qlm_program::graph::MAX_DEPTH;
    assert!(host(nest(depth - 1)).validate().is_ok());
    assert!(host(nest(depth)).validate().is_err());
    let mut m = machine(&[0, 3, 4, 0, 1], &[3, 4], 2);
    exec::run(&mut m, &host(nest(depth - 1)), &mut Work::new(1 << 24)).unwrap();
    assert_eq!(m.store().reg(Reg(0)).unwrap(), &int(12));
}

/// The work of a whole nested computation is bounded, whatever each call's own allowance is, and
/// the limit is exact: one step less fails, and fails as a spent limit, not as a wrong program.
#[test]
fn aggregate_work_is_bounded_across_nested_calls() {
    let g = host(wrapped(wrapped(mul_operation(4))));
    let run = |limit| {
        let mut m = machine(&[0, 50, 4, 0, 1], &[3, 4], 2);
        let mut work = Work::new(limit);
        let r = exec::run(&mut m, &g, &mut work);
        (r, work.used)
    };
    let (ok, used) = run(1 << 20);
    ok.unwrap();
    assert!(used > 100, "the steps inside the calls are counted: {used}");
    assert_eq!(run(used).0, Ok(()));
    assert_eq!(run(used - 1).0, Err(ExecError::Work));
}

#[test]
fn a_contract_allows_base_plus_per_unit_times_magnitudes_up_to_its_max() {
    use qlm_program::exec::contract_allowance;
    use qlm_program::graph::StepBound;
    let c = StepBound {
        base: 6,
        per_unit: 4,
        max: 100,
    };
    let int = |i: i64| qlm_alu::Value::Int(qlm_alu::BigInt::from(i));
    assert_eq!(contract_allowance(c, &[]), 6);
    assert_eq!(contract_allowance(c, &[int(3), int(-4)]), 6 + 4 * 7);
    assert_eq!(contract_allowance(c, &[int(1000)]), 100, "capped at max");
    assert_eq!(contract_allowance(c, &[qlm_alu::Value::Bool(true)]), 6);
    let huge = qlm_alu::Value::Int(qlm_alu::BigInt::from(u64::MAX) * 4);
    let open = StepBound { max: u64::MAX, ..c };
    assert_eq!(
        contract_allowance(open, &[huge, int(1)]),
        u64::MAX,
        "saturating"
    );
}

// UNIVERSE-002 negative control for native programs. Keep instructions, node
// indices and the executor fixed. Change only successor cells. A different
// physical layout with the same edges is an irrelevant intervention.
#[test]
fn authority_control_edges_determine_order_and_replay() {
    let graph = |reverse: bool, shuffled: bool| {
        let mut nodes = vec![
            GraphNode {
                action: apply(AluOp::Add, 0, 0, 3),
                control: Control::Always(None),
            },
            GraphNode {
                action: apply(AluOp::Add, 0, 0, 1),
                control: Control::Always(None),
            },
            GraphNode {
                action: apply(AluOp::Mul, 0, 0, 2),
                control: Control::Always(None),
            },
        ];
        if shuffled {
            nodes.swap(1, 2);
        }
        let (first, second) = if reverse ^ shuffled { (2, 1) } else { (1, 2) };
        nodes[0].control = Control::Always(Some(Next::Node(first)));
        nodes[first].control = Control::Always(Some(Next::Node(second)));
        nodes[second].control = Control::Always(Some(Next::Halt));
        ProgramGraph::new(nodes)
    };
    let mut changed = 0;
    for x in 0..14 {
        for delta in 1..=16 {
            for scale in [1, 2] {
                let run = |g: &ProgramGraph| {
                    let mut m = machine(&[x, delta, scale, 0], &[1, 2, 3], 4);
                    let mut work = Work::new(4);
                    exec::run(&mut m, g, &mut work).unwrap();
                    assert_eq!(work.used, 3);
                    assert_eq!(m.steps_used(), 4);
                    m
                };
                let base = run(&graph(false, false));
                let reverse = run(&graph(true, false));
                let result = |m: &Machine| m.store().reg(Reg(0)).unwrap().clone();
                assert_eq!(result(&base), int((x + delta) * scale));
                assert_eq!(result(&reverse), int(x * scale + delta));
                changed += usize::from(result(&base) != result(&reverse));
                for (rev, m) in [(false, &base), (true, &reverse)] {
                    let replay = run(&graph(rev, false));
                    assert_eq!(replay.trace(), m.trace());
                    assert_eq!(
                        replay.store().register_values(),
                        m.store().register_values()
                    );
                    assert_eq!(result(&run(&graph(rev, true))), result(m));
                }
            }
        }
    }
    assert_eq!(changed, 224);
    let mut missing = graph(false, false);
    missing.nodes[1].control = Control::Always(None);
    let mut m = machine(&[1, 2, 3, 0], &[1, 2, 3], 4);
    assert_eq!(
        exec::run(&mut m, &missing, &mut Work::new(4)),
        Err(ExecError::NoRule { node: 1 })
    );
    assert_eq!(m.store().reg(Reg(0)).unwrap(), &int(3));
}

#[test]
fn authority_one_intermediate_two_consumers_and_a_substitution() {
    let run = |left, right| {
        let nodes = [
            apply(AluOp::Add, 3, 0, 1),
            apply(AluOp::Mul, 4, left, 2),
            apply(AluOp::Sub, 5, right, 2),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, action)| GraphNode {
            action,
            control: Control::Always(Some(if i == 2 {
                Next::Halt
            } else {
                Next::Node(i + 1)
            })),
        })
        .collect();
        let mut m = machine(&[4, 5, 2, 0, 0, 0], &[0, 1, 2], 4);
        let mut work = Work::new(4);
        exec::run(&mut m, &ProgramGraph::new(nodes), &mut work).unwrap();
        assert_eq!(work.used, 3);
        assert_eq!(m.steps_used(), 4); // one producer, two consumers and HALT
        [3, 4, 5].map(|i| m.store().reg(Reg(i)).unwrap().clone())
    };
    assert_eq!(run(3, 3), [9, 18, 7].map(int));
    assert_eq!(run(1, 3), [9, 10, 7].map(int));
    assert_eq!(run(3, 0), [9, 18, 2].map(int));
}
