//! Properties of the canonical form over random valid operations (review F5, F1), from a seeded
//! generator (deterministic and bounded):
//! - the canonical form is a fixed point: `id(canonical(op)) == id(op)` and
//!   `canonical(canonical(op)) == canonical(op)`, so a library the engine builds validates;
//! - a library survives its JSON form: `capabilities(capabilities_json(lib)) == lib`;
//! - the canonical form gives the same results, or fails, exactly where the original does, with the
//!   same work, on random arguments (integers, truth values and unknowns).

use qlm_alu::{Alu, AluOp, BigInt, Limits, SymbolId, Value};
use qlm_program::capability::{self, Library};
use qlm_program::exec::{call, Work};
use qlm_program::graph::{
    Action, Call, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound,
};
use qlm_program::step::{Instr, Operand, Target};
use qlm_program::store::Reg;
use qlm_synth::json::{capabilities, capabilities_json};
use serde_json::json;

const CASES: usize = 20_000;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = (self.0)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn int(v: i64) -> Value {
    Value::Int(BigInt::from(v))
}

fn alu() -> Alu {
    Alu::new(Limits::bounded(1024, 4096))
}

/// A value: mostly a small integer, sometimes a truth value or an unknown.
fn value(r: &mut Lcg, others: bool) -> Value {
    match r.below(if others { 8 } else { 6 }) {
        6 => Value::Bool(r.below(2) == 0),
        7 => Value::Unknown(SymbolId(r.below(3) as u64)),
        k => int(k as i64 % 4 - 1),
    }
}

/// A random operation over few registers (so registers and constant values often coincide), with
/// self-comparisons, comparisons of constants, calls (to `depth`) and reads of memory.
fn random_op(r: &mut Lcg, depth: usize, odd_constants: bool) -> Operation {
    let data = 1 + r.below(4);
    let constants: Vec<Value> = (0..r.below(3)).map(|_| value(r, odd_constants)).collect();
    let total = data + constants.len();
    let memory = [Memory::None, Memory::ReadOnly][r.below(2)];
    let sub = (depth > 0 && r.below(2) == 0)
        .then(|| Operation {
            memory: Memory::None,
            ..random_op(r, depth - 1, odd_constants)
        })
        .filter(Operation::is_valid);
    let k = 1 + r.below(4);
    let binary = [
        AluOp::Add,
        AluOp::Sub,
        AluOp::Mul,
        AluOp::Div,
        AluOp::Quot,
        AluOp::Mod,
        AluOp::Eq,
        AluOp::Lt,
        AluOp::Gt,
        AluOp::And,
        AluOp::Or,
    ];
    let cell = |r: &mut Lcg| match r.below(4) {
        0 => None,
        1 => Some(Next::Halt),
        _ => Some(Next::Node(r.below(k))),
    };
    let nodes = (0..k)
        .map(|_| {
            let reg = |r: &mut Lcg| Reg(r.below(total));
            let dst = Reg(r.below(data));
            let action = match r.below(5) {
                0 => Action::Instr(Instr::Write {
                    target: Target::Reg(dst),
                    src: Operand::Reg(reg(r)),
                }),
                1 if memory == Memory::ReadOnly => Action::Instr(Instr::Read {
                    dst,
                    addr: Operand::Reg(reg(r)),
                }),
                2 if sub.is_some() => {
                    let n = sub.as_ref().unwrap().inputs.len();
                    Action::Call(Call::new(0, dst, (0..n).map(|_| reg(r)).collect()))
                }
                _ => Action::Instr(Instr::Apply {
                    op: binary[r.below(binary.len())],
                    dst,
                    args: vec![Operand::Reg(reg(r)), Operand::Reg(reg(r))],
                }),
            };
            let control = if r.below(2) == 0 {
                Control::Always(cell(r))
            } else {
                Control::Compare {
                    a: reg(r),
                    b: reg(r),
                    cells: [cell(r), cell(r), cell(r)],
                }
            };
            GraphNode { action, control }
        })
        .collect();
    let mut regs: Vec<usize> = (0..data).collect();
    for i in (1..regs.len()).rev() {
        regs.swap(i, r.below(i + 1));
    }
    let inputs = regs[..1 + r.below(data)].iter().map(|&x| Reg(x)).collect();
    let outputs = vec![Reg(regs[r.below(data)])];
    Operation {
        graph: ProgramGraph {
            nodes,
            operations: sub.into_iter().collect(),
        },
        data,
        constants,
        inputs,
        outputs,
        steps: StepBound {
            base: 8,
            per_unit: 1,
            max: 32,
        },
        memory,
    }
}

#[test]
fn the_canonical_form_is_a_fixed_point_and_its_library_validates() {
    let mut r = Lcg(12345);
    let mut valid = 0;
    for _ in 0..CASES {
        let op = random_op(&mut r, 2, true);
        if !op.is_valid() {
            continue;
        }
        valid += 1;
        let id = capability::id(&op).unwrap();
        let canon = capability::canonical(&op).unwrap();
        assert_eq!(capability::id(&canon).unwrap(), id, "{op:?}");
        assert_eq!(capability::canonical(&canon).unwrap(), canon, "{op:?}");
        let mut lib = Library::new();
        lib.insert(&op).unwrap();
        assert_eq!(lib.validate(), Ok(()), "{op:?}");
        assert!(Library::new().merge(&lib).is_ok());
    }
    assert!(valid > CASES / 4, "{valid} valid operations");
}

#[test]
fn a_library_survives_its_json_form() {
    let mut r = Lcg(777);
    let (mut written, mut refused) = (0, 0);
    for _ in 0..CASES {
        let op = random_op(&mut r, 2, false);
        if !op.is_valid() {
            continue;
        }
        let mut lib = Library::new();
        lib.insert(&op).unwrap();
        // the one form without JSON: a data register compared with itself, all cells equal
        let Ok(j) = capabilities_json(&lib) else {
            refused += 1;
            continue;
        };
        let text = serde_json::to_string(&json!({ "capabilities": j })).unwrap();
        let back = capabilities(&serde_json::from_str(&text).unwrap());
        assert_eq!(back.as_ref(), Ok(&lib), "{op:?}");
        written += 1;
    }
    assert!(
        written > 10 * refused,
        "{written} written, {refused} refused"
    );
}

#[test]
fn the_canonical_form_fails_exactly_where_the_original_does() {
    let mut r = Lcg(2024);
    let (mut runs, mut failures, mut self_compares) = (0, 0, 0);
    for _ in 0..CASES {
        let op = random_op(&mut r, 2, true);
        if !op.is_valid() || op.memory != Memory::None {
            continue;
        }
        let canon = capability::canonical(&op).unwrap();
        let compares_itself = (op.graph.nodes.iter())
            .any(|n| matches!(n.control, Control::Compare { a, b, .. } if a == b));
        for _ in 0..4 {
            let args: Vec<Value> = (0..op.inputs.len()).map(|_| value(&mut r, true)).collect();
            let (mut w1, mut w2) = (Work::new(500), Work::new(500));
            let a = call(&op, &args, &alu(), 1 << 16, None, &mut w1);
            let b = call(&canon, &args, &alu(), 1 << 16, None, &mut w2);
            match (&a, &b) {
                (Ok(x), Ok(y)) => assert_eq!(x, y, "{op:?} on {args:?}"),
                (Err(_), Err(_)) => failures += 1,
                _ => panic!("{a:?} vs {b:?}: {op:?} on {args:?}"),
            }
            assert_eq!(w1.used, w2.used, "the same work: {op:?} on {args:?}");
            runs += 1;
            self_compares += usize::from(compares_itself && a.is_err());
        }
    }
    assert!(runs > 1000 && failures > 100 && self_compares > 10);
}
