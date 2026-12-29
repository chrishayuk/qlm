//! **Primitive operations as programs.** A binary ALU operation as its one-node program (one APPLY node: out =
//! op(in1, in2), then halt), so a primitive is executed by the one program executor ([`crate::exec`]) like any
//! acquired operation: there is one execution path. Its content id is fixed by the operation (and the engine's program
//! form), so it is the operation's identity wherever it is used (the numeric read's supplied library, a callable's
//! native primitive).
//!
//! Only binary operations have a program form: a program node applies a two-operand operation (`NEG` and `NOT` are
//! refused, as the program form refuses them).

use crate::capability::json::operation_from_json;
use crate::exec::{call_one, ExecError, Work};
use crate::graph::Operation;
use crate::step::StepError;
use qlm_alu::{Alu, AluError, AluOp, Value};

/// The arity of an operation with a program form.
pub const PRIMITIVE_ARITY: usize = 2;
/// Steps a primitive's program may use: its one node, with room to spare (the node is one step whatever its
/// arguments).
pub const PRIMITIVE_STEPS: u64 = 6;

/// The program's registers: the result, then the two operands, in a frame of [`DATA_REGISTERS`] data registers.
const OUT: usize = 0;
const IN_A: usize = 1;
const IN_B: usize = 2;
const DATA_REGISTERS: usize = 4;
/// Its constant registers' values (they follow the data registers).
const CONSTANTS: [i64; 2] = [0, 1];
/// The first constant register, compared with itself: the program form's encoding of an unconditional successor.
const ALWAYS: usize = DATA_REGISTERS;
/// Its one node's successor in all three cells: HALT, written as the number of nodes.
const NODES: usize = 1;
const HALT: usize = NODES;

/// The one-node program of the binary ALU operation `op`. Its domain is every value (the ALU's own refusals are the
/// program's); its step allowance is [`PRIMITIVE_STEPS`]. Refused for an operation that is not binary.
pub fn alu_operation(op: AluOp) -> Result<Operation, String> {
    if op.arity() != PRIMITIVE_ARITY {
        return Err(format!(
            "{} has arity {}: only binary operations have a program form",
            op.name(),
            op.arity()
        ));
    }
    // one APPLY node: OUT = op(IN_A, IN_B), then HALT; built in the canonical program form, so its content id is
    // the form's (pinned by the golden ids)
    let v = serde_json::json!({"frame": {"data": DATA_REGISTERS, "constants": CONSTANTS},
        "nodes": [[op.name(), OUT, IN_A, IN_B, ALWAYS, ALWAYS, [HALT, HALT, HALT]]], "operations": [],
        "interface": {"inputs": [IN_A, IN_B], "output": OUT, "memory": "none",
                      "steps": {"base": PRIMITIVE_STEPS, "per_unit": 0, "max": PRIMITIVE_STEPS}}});
    operation_from_json(&v).map_err(|e| format!("primitive {}: {e}", op.name()))
}

/// Why a primitive gave no value: the ALU's own refusal (exactly what a direct ALU call gives), or an execution
/// error of the program (the wrong number of arguments, a spent allowance).
#[derive(Clone, Debug, PartialEq)]
pub enum Refusal {
    Alu(AluError),
    Exec(ExecError),
}

/// One run of a primitive's program: its value or refusal, and the steps it took.
#[derive(Clone, Debug, PartialEq)]
pub struct Ran {
    pub result: Result<Value, Refusal>,
    pub steps: u64,
}

/// Runs a primitive's program (from [`alu_operation`]) on `args` through the one executor, on its own allowance
/// ([`PRIMITIVE_STEPS`]) and the ALU's number limits (no store bound beyond them), so it gives exactly the ALU's value
/// or refusal.
pub fn run(program: &Operation, args: &[Value], alu: &Alu) -> Ran {
    let mut work = Work::new(PRIMITIVE_STEPS);
    let result = match call_one(program, args, alu, u64::MAX, None, &mut work) {
        Ok(v) => Ok(v),
        Err(ExecError::Step(StepError::Alu(e))) => Err(Refusal::Alu(e)),
        Err(e) => Err(Refusal::Exec(e)),
    };
    Ran {
        result,
        steps: work.used,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlm_alu::Limits;

    #[test]
    fn a_primitive_program_gives_the_alu_value_or_refuses_as_it_does() {
        let alu = Alu::new(Limits::bounded(64, 256));
        let vals = [
            Value::int(0),
            Value::int(7),
            Value::int(-3),
            Value::Bool(true),
            Value::ratio(1, 2).unwrap(),
            Value::ratio(-7, 3).unwrap(),
            // beyond the ALU's limits (64 result bits): refused as the direct call refuses it
            Value::int(qlm_alu::BigInt::from(1) << 80u32),
            Value::int(-(qlm_alu::BigInt::from(1) << 300u32)),
        ];
        for op in AluOp::ALL
            .into_iter()
            .filter(|o| o.arity() == PRIMITIVE_ARITY)
        {
            let p = alu_operation(op).unwrap();
            for a in &vals {
                for b in &vals {
                    let direct = alu.apply(op, &[a.clone(), b.clone()]);
                    let ran = run(&p, &[a.clone(), b.clone()], &alu).result;
                    // the value, or the ALU's own refusal (the same error, so the same text)
                    assert_eq!(ran, direct.map_err(Refusal::Alu), "{} {a} {b}", op.name());
                }
            }
        }
    }

    #[test]
    fn a_wrong_arity_is_an_execution_refusal() {
        let alu = Alu::new(Limits::bounded(64, 256));
        let ran = run(&alu_operation(AluOp::Add).unwrap(), &[Value::int(1)], &alu);
        assert!(matches!(ran.result, Err(Refusal::Exec(_))), "{ran:?}");
    }

    #[test]
    fn a_unary_operation_has_no_program_form() {
        for op in [AluOp::Neg, AluOp::Not] {
            let e = alu_operation(op).unwrap_err();
            assert!(e.contains("only binary"), "{e}");
        }
    }

    #[test]
    fn a_primitive_has_one_identity() {
        let id = |op| crate::capability::id(&alu_operation(op).unwrap()).unwrap();
        assert_eq!(id(AluOp::Add), id(AluOp::Add));
        assert_ne!(id(AluOp::Add), id(AluOp::Sub));
    }
}
