//! Program graphs: structure checks, the rule form, and execution of a graph's rules.

use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_program::graph::{Action, Control, GraphError, GraphNode, Next, ProgramGraph};
use qlm_program::rules::run;
use qlm_program::step::{Budget, Instr, Machine, Operand};
use qlm_program::store::{Capacity, Reg, Store};
use qlm_program::RunError;

fn apply(op: AluOp, dst: usize, a: usize, b: usize) -> Instr {
    Instr::Apply {
        op,
        dst: Reg(dst),
        args: vec![Operand::Reg(Reg(a)), Operand::Reg(Reg(b))],
    }
}

/// A 2-node loop (registers: 0, 1, 2 data; 3 holds 0; 4 holds 1):
/// n0: r1 := r1 - r4, then r1 vs r3: < HALT, = n1, > n1;  n1: r0 := r0 + r2, then r1 vs r3: < n0, = HALT, > n0.
fn loop_graph() -> ProgramGraph {
    let cmp = |cells| Control::Compare {
        a: Reg(1),
        b: Reg(3),
        cells,
    };
    ProgramGraph::new(vec![
        GraphNode {
            action: Action::Instr(apply(AluOp::Sub, 1, 1, 4)),
            control: cmp([Some(Next::Halt), Some(Next::Node(1)), Some(Next::Node(1))]),
        },
        GraphNode {
            action: Action::Instr(apply(AluOp::Add, 0, 0, 2)),
            control: cmp([Some(Next::Node(0)), Some(Next::Halt), Some(Next::Node(0))]),
        },
    ])
}

fn machine(regs: &[i64]) -> Machine {
    let vals = regs.iter().map(|&v| Value::Int(BigInt::from(v))).collect();
    let mut store = Store::new(
        vals,
        Capacity {
            cells: 0,
            bits: 1 << 16,
        },
    )
    .unwrap();
    store.protect(Reg(3)).unwrap();
    store.protect(Reg(4)).unwrap();
    Machine::new(
        store,
        Alu::new(Limits::bounded(1024, 4096)),
        Budget {
            steps: 10_000,
            trace_bits: 1 << 30,
        },
    )
}

#[test]
fn graph_rules_execute() {
    let rules = loop_graph().to_rules().unwrap();
    assert_eq!(rules.len(), 7);
    for (n, k) in [(0i64, 7i64), (1, 9), (5, 7), (40, -3)] {
        let mut m = machine(&[0, n, k, 0, 1]);
        run(&mut m, &rules, "start", &mut Vec::new()).unwrap();
        assert_eq!(
            m.store().reg(Reg(0)).unwrap(),
            &Value::Int(BigInt::from(n * k))
        );
    }
}

#[test]
fn empty_cell_is_no_rule() {
    let mut g = loop_graph();
    if let Control::Compare { cells, .. } = &mut g.nodes[1].control {
        cells[1] = None; // the "=" case of node 1 unobserved
    }
    let rules = g.to_rules().unwrap();
    let mut m = machine(&[0, 2, 3, 0, 1]);
    let r = run(&mut m, &rules, "start", &mut Vec::new());
    assert!(matches!(r, Err(RunError::NoRule { .. })), "{r:?}");
}

#[test]
fn structure_is_checked() {
    assert_eq!(ProgramGraph::default().to_rules(), Err(GraphError::Empty));
    let mut g = loop_graph();
    g.nodes[0].control = Control::Always(Some(Next::Node(5)));
    assert_eq!(
        g.validate(),
        Err(GraphError::DanglingTarget { node: 0, target: 5 })
    );
    let mut g = loop_graph();
    g.nodes[1].action = Action::Instr(Instr::Halt);
    assert_eq!(g.validate(), Err(GraphError::HaltInstruction(1)));
}
