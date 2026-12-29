//! Which comparisons the canonical form settles into `Always` (review F5, F1): only a comparison of
//! two constant registers holding the same number. A comparison of a data register with itself is
//! kept, since it fails on a value that is not a number; and the form is a fixed point, so a library
//! of such operations validates.

use qlm_alu::{Alu, AluOp, BigInt, Limits, SymbolId, Value};
use qlm_program::capability::{canonical, id, Library};
use qlm_program::exec::{call, ExecError, Work};
use qlm_program::graph::{
    Action, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound,
};
use qlm_program::step::{Instr, Operand, Target};
use qlm_program::store::Reg;

fn int(v: i64) -> Value {
    Value::Int(BigInt::from(v))
}

fn alu() -> Alu {
    Alu::new(Limits::bounded(1024, 4096))
}

const STEPS: StepBound = StepBound {
    base: 64,
    per_unit: 0,
    max: 64,
};

/// One node: `action`, then a comparison of `a` with `b` whose `=` cell halts.
fn one(action: Action, a: usize, b: usize, data: usize, constants: Vec<Value>) -> Operation {
    Operation {
        graph: ProgramGraph::new(vec![GraphNode {
            action,
            control: Control::Compare {
                a: Reg(a),
                b: Reg(b),
                cells: [None, Some(Next::Halt), None],
            },
        }]),
        data,
        constants,
        inputs: vec![Reg(0)],
        outputs: vec![Reg(1)],
        steps: STEPS,
        memory: Memory::None,
    }
}

/// r1 := r0 + c; compare two constant registers that both hold 1.
fn equal_constants() -> Operation {
    let add = Action::Instr(Instr::Apply {
        op: AluOp::Add,
        dst: Reg(1),
        args: vec![Operand::Reg(Reg(0)), Operand::Reg(Reg(2))],
    });
    one(add, 2, 3, 2, vec![int(1), int(1)])
}

/// r1 := r0; compare r0 with itself.
fn self_compare() -> Operation {
    let copy = Action::Instr(Instr::Write {
        target: Target::Reg(Reg(1)),
        src: Operand::Reg(Reg(0)),
    });
    one(copy, 0, 0, 2, vec![])
}

#[test]
fn equal_constants_compared_settle_and_the_form_is_a_fixed_point() {
    let op = equal_constants();
    let c = canonical(&op).unwrap();
    assert_eq!(c.graph.nodes[0].control, Control::Always(Some(Next::Halt)));
    assert_eq!(id(&c).unwrap(), id(&op).unwrap());
    assert_eq!(canonical(&c).unwrap(), c);
    // the engine's own library validates, and merges
    let mut lib = Library::new();
    lib.insert(&op).unwrap();
    assert_eq!(lib.validate(), Ok(()));
    assert!(Library::new().merge(&lib).is_ok());
    let run = |o: &Operation| call(o, &[int(4)], &alu(), 1 << 16, None, &mut Work::new(100));
    assert_eq!(run(&op), Ok(vec![int(5)]));
    assert_eq!(run(&c), run(&op));
}

#[test]
fn equal_constants_that_are_not_numbers_are_not_settled() {
    for v in [Value::Bool(true), Value::Unknown(SymbolId(3))] {
        let op = one(
            Action::Instr(Instr::Write {
                target: Target::Reg(Reg(1)),
                src: Operand::Reg(Reg(0)),
            }),
            2,
            3,
            2,
            vec![v.clone(), v],
        );
        let c = canonical(&op).unwrap();
        assert!(matches!(c.graph.nodes[0].control, Control::Compare { a, b, .. } if a == b));
        let run = |o: &Operation| call(o, &[int(4)], &alu(), 1 << 16, None, &mut Work::new(100));
        assert_eq!(run(&op), Err(ExecError::Compare { node: 0 }));
        assert_eq!(run(&c), run(&op));
        assert_eq!(canonical(&c).unwrap(), c);
    }
}

#[test]
fn a_data_register_compared_with_itself_is_kept_and_fails_as_the_original() {
    let op = self_compare();
    let c = canonical(&op).unwrap();
    assert!(matches!(c.graph.nodes[0].control, Control::Compare { a, b, .. } if a == b));
    assert_eq!(id(&c).unwrap(), id(&op).unwrap());
    let run = |o: &Operation, v: &Value| {
        call(
            o,
            std::slice::from_ref(v),
            &alu(),
            1 << 16,
            None,
            &mut Work::new(100),
        )
    };
    for v in [Value::Bool(true), Value::Unknown(SymbolId(7))] {
        assert_eq!(run(&op, &v), Err(ExecError::Compare { node: 0 }), "{v}");
        assert_eq!(run(&c, &v), run(&op, &v), "{v}");
    }
    assert_eq!(run(&c, &int(2)), Ok(vec![int(2)]));
    // it is another operation than the one that halts unconditionally
    let mut always = op.clone();
    always.graph.nodes[0].control = Control::Always(Some(Next::Halt));
    assert_ne!(id(&always).unwrap(), id(&op).unwrap());
}
