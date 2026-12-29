//! The search's fast evaluation of a call agrees with the exact engine (`qlm_program::exec`)
//! wherever it gives a value, including at the boundary of the step allowance; and it refuses
//! exactly when the exact engine fails, for results within `i64`.

mod common;
use common::Gen;
use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_program::exec::{self, Work};
use qlm_program::graph::{
    Action, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound,
};
use qlm_program::step::{Instr, Operand, Target};
use qlm_program::store::Reg;
use qlm_synth::eval;
use qlm_synth::task::{MIN_RESULT_BITS, MIN_WORK_BITS};

fn apply(op: AluOp, dst: usize, a: usize, b: usize) -> Action {
    Action::Instr(Instr::Apply {
        op,
        dst: Reg(dst),
        args: vec![Operand::Reg(Reg(a)), Operand::Reg(Reg(b))],
    })
}

/// r0 += r1 * r2 by repeated addition (r3 = 0, r4 = 1); about 2 * r1 steps.
fn mul(base: u64, per_unit: u64) -> Operation {
    let cmp = |cells| Control::Compare {
        a: Reg(1),
        b: Reg(3),
        cells,
    };
    Operation {
        graph: ProgramGraph::new(vec![
            GraphNode {
                action: apply(AluOp::Sub, 1, 1, 4),
                control: cmp([Some(Next::Halt), Some(Next::Node(1)), Some(Next::Node(1))]),
            },
            GraphNode {
                action: apply(AluOp::Add, 0, 0, 2),
                control: cmp([Some(Next::Node(0)), Some(Next::Halt), Some(Next::Node(0))]),
            },
        ]),
        data: 3,
        constants: vec![Value::Int(BigInt::from(0)), Value::Int(BigInt::from(1))],
        inputs: vec![Reg(1), Reg(2)],
        outputs: vec![Reg(0)],
        steps: StepBound {
            base,
            per_unit,
            max: 60,
        },
        memory: Memory::None,
    }
}

#[test]
fn fast_calls_agree_with_exact_calls() {
    let alu = Alu::new(Limits::bounded(4096, 8192));
    let mut g = Gen(11);
    let mut agreed = (0, 0);
    for _ in 0..4000 {
        let (x, y) = (g.range(-3, 40), g.range(-1000, 1000));
        let op = mul(g.range(0, 30) as u64, g.range(0, 2) as u64);
        let fast = eval::call_one(&op, &[x, y], &[], &mut Work::new(1 << 24));
        let args = [Value::Int(BigInt::from(x)), Value::Int(BigInt::from(y))];
        let exact = exec::call_one(&op, &args, &alu, 1 << 20, None, &mut Work::new(1 << 24)).ok();
        assert_eq!(
            fast.map(|v| Value::Int(BigInt::from(v))),
            exact,
            "x {x} y {y} steps {:?}",
            op.steps
        );
        if fast.is_some() {
            agreed.0 += 1;
        } else {
            agreed.1 += 1;
        }
    }
    // both outcomes are exercised: results, and allowances too small
    assert!(agreed.0 > 500 && agreed.1 > 500, "{agreed:?}");
}

/// Both executors refuse a write to one of the operation's constants (finding 3) and a wrong number
/// of arguments (finding 5).
#[test]
fn both_refuse_a_constant_write_and_a_wrong_argument_count() {
    let alu = Alu::new(Limits::bounded(4096, 8192));
    let int = |v: i64| Value::Int(BigInt::from(v));
    let mut writes = mul(30, 4);
    writes.graph = ProgramGraph::new(vec![GraphNode {
        action: apply(AluOp::Add, 4, 1, 2), // register 4 is the constant 1
        control: Control::Always(Some(Next::Halt)),
    }]);
    assert!(exec::call_one(
        &writes,
        &[int(2), int(3)],
        &alu,
        1 << 20,
        None,
        &mut Work::new(1 << 24)
    )
    .is_err());
    assert_eq!(
        eval::call_one(&writes, &[2, 3], &[], &mut Work::new(1 << 24)),
        None
    );
    let op = mul(30, 2);
    for args in [&[][..], &[2], &[2, 3, 4]] {
        assert_eq!(
            eval::call_one(&op, args, &[], &mut Work::new(1 << 24)),
            None,
            "{args:?}"
        );
    }
    assert_eq!(
        eval::call_one(&op, &[2, 3], &[], &mut Work::new(1 << 24)),
        Some(6)
    );
}

/// Random operations over the supported vocabulary and register copies (`WRITE rD rS`), nested two
/// deep: the two executors give the same value, refuse the same calls, and count the same work.
#[test]
fn fast_and_exact_agree_on_random_nested_operations() {
    let alu = Alu::new(Limits::bounded(MIN_RESULT_BITS, MIN_WORK_BITS));
    let mut g = Gen(5);
    let int = |v: i64| Value::Int(BigInt::from(v));
    let (mut some, mut none) = (0, 0);
    for _ in 0..20_000 {
        let mut inner: Option<Operation> = None;
        for _level in 0..2 {
            let k = g.range(1, 3) as usize;
            let nodes = (0..k)
                .map(|_| {
                    let r = |g: &mut Gen, n: i64| Reg(g.range(0, n) as usize);
                    let action = if inner.is_some() && g.range(0, 1) == 0 {
                        Action::Call(qlm_program::graph::Call {
                            operation: 0,
                            dsts: vec![r(&mut g, 2)],
                            args: vec![r(&mut g, 4), r(&mut g, 4)],
                            window: None,
                        })
                    } else if g.range(0, 3) == 0 {
                        let (d, s) = (g.range(0, 2), g.range(0, 4));
                        Action::Instr(Instr::Write {
                            target: Target::Reg(Reg(d as usize)),
                            src: Operand::Reg(Reg(s as usize)),
                        })
                    } else {
                        let op = eval::SUPPORTED[g.range(0, 4) as usize];
                        let (d, a, b) = (g.range(0, 2), g.range(0, 4), g.range(0, 4));
                        apply(op, d as usize, a as usize, b as usize)
                    };
                    let cell = |g: &mut Gen| match g.range(0, k as i64 + 1) as usize {
                        t if t < k => Some(Next::Node(t)),
                        t if t == k => Some(Next::Halt),
                        _ => None,
                    };
                    let cells = [cell(&mut g), cell(&mut g), cell(&mut g)];
                    let (a, b) = (r(&mut g, 4), r(&mut g, 4));
                    GraphNode {
                        action,
                        control: Control::Compare { a, b, cells },
                    }
                })
                .collect();
            let operations = inner.take().into_iter().collect();
            inner = Some(Operation {
                graph: ProgramGraph { nodes, operations },
                ..mul(g.range(1, 20) as u64, g.range(0, 2) as u64)
            });
        }
        let op = inner.unwrap();
        assert!(op.is_valid());
        assert_eq!(
            eval::unrunnable(&op.graph),
            None,
            "every generated step runs"
        );
        let (x, y) = if g.range(0, 3) == 0 {
            (edge(&mut g), edge(&mut g))
        } else {
            (g.range(-9, 9), g.range(-9, 9))
        };
        let limit = g.range(1, 80) as u64;
        let (mut wf, mut we) = (Work::new(limit), Work::new(limit));
        let fast = eval::call_one(&op, &[x, y], &[], &mut wf);
        let exact = exec::call_one(&op, &[int(x), int(y)], &alu, u64::MAX >> 1, None, &mut we).ok();
        // a third evaluation, in wide integers, says whether any value formed leaves 64 bits
        match shadow(&op, &[x as i128, y as i128], &mut Work::new(limit)) {
            Err(Outside) => assert_eq!(fast, None, "outside i64 is refused: {op:?} {x} {y}"),
            Ok(v) => {
                assert_eq!(fast.map(i128::from), v, "{op:?} {x} {y}");
                assert_eq!(fast.map(int), exact, "{op:?} {x} {y}");
                assert_eq!(wf.used, we.used, "{op:?} {x} {y}");
            }
        }
        if fast.is_some() {
            some += 1;
        } else {
            none += 1;
        }
    }
    assert!(some > 1000 && none > 1000, "{some} {none}");
}

/// Values at and around the boundaries of the domain.
fn edge(g: &mut Gen) -> i64 {
    const EDGES: [i64; 12] = [
        i64::MIN,
        i64::MIN + 1,
        i64::MAX,
        i64::MAX - 1,
        1 << 62,
        -(1 << 62),
        1 << 31,
        -(1 << 31),
        -1,
        0,
        1,
        2,
    ];
    EDGES[g.range(0, 11) as usize]
}

/// One operation, every pair of boundary values: the fast evaluator gives exactly the ALU's result
/// when it fits 64 bits and refuses otherwise, under the smallest limits accepted (so limits never
/// refuse what the search computes); both refuse a zero divisor.
#[test]
fn single_operations_agree_at_the_boundaries() {
    let alu = Alu::new(Limits::bounded(MIN_RESULT_BITS, MIN_WORK_BITS));
    let wide = Alu::new(Limits::unbounded());
    let int = |v: i64| Value::Int(BigInt::from(v));
    let mut g = Gen(3);
    let mut seen = std::collections::HashSet::new();
    while seen.len() < 144 {
        seen.insert((edge(&mut g), edge(&mut g)));
    }
    for &(x, y) in &seen {
        for op in eval::SUPPORTED {
            let fits = match wide.apply(op, &[int(x), int(y)]) {
                Ok(Value::Int(v)) => i64::try_from(&v).ok(),
                _ => None,
            };
            let fast = eval::apply(op, x, y);
            assert_eq!(fast, fits, "{op:?} {x} {y}");
            if let Some(v) = fast {
                assert_eq!(
                    alu.apply(op, &[int(x), int(y)]),
                    Ok(int(v)),
                    "{op:?} {x} {y}"
                );
            }
        }
        for (rel, want) in [(AluOp::Lt, x < y), (AluOp::Eq, x == y)] {
            assert_eq!(alu.apply(rel, &[int(x), int(y)]), Ok(Value::Bool(want)));
        }
    }
}

struct Outside;

/// A third evaluator, in 128-bit integers: `Err(Outside)` as soon as a result leaves 64 bits.
fn shadow(op: &Operation, args: &[i128], work: &mut Work) -> Result<Option<i128>, Outside> {
    let units = args
        .iter()
        .fold(0u64, |u, v| u.saturating_add(v.unsigned_abs() as u64));
    let allowance = op.steps.allowance(units);
    let mut regs = vec![0i128; op.data];
    regs.extend([0, 1]);
    for (r, v) in op.inputs.iter().zip(args) {
        regs[r.0] = *v;
    }
    let (mut at, mut steps) = (0, 0);
    loop {
        steps += 1;
        if steps > allowance || !work.step() {
            return Ok(None);
        }
        let node = &op.graph.nodes[at];
        let (dst, v) = match &node.action {
            Action::Call(c) => {
                let a: Vec<i128> = c.args.iter().map(|r| regs[r.0]).collect();
                (
                    c.dsts[0],
                    shadow(&op.graph.operations[c.operation], &a, work)?,
                )
            }
            Action::Instr(Instr::Apply { op, dst, args }) => {
                let get = |o: &Operand| match o {
                    Operand::Reg(r) => regs[r.0],
                    Operand::Lit(_) => unreachable!("not generated"),
                };
                let (x, y) = (get(&args[0]), get(&args[1]));
                let v = match op {
                    AluOp::Add => Some(x + y),
                    AluOp::Sub => Some(x - y),
                    AluOp::Mul => Some(x * y),
                    AluOp::Quot => x.checked_div_euclid(y),
                    _ => x.checked_rem_euclid(y),
                };
                (*dst, v)
            }
            Action::Instr(Instr::Write {
                target: Target::Reg(dst),
                src: Operand::Reg(r),
            }) => (*dst, Some(regs[r.0])),
            Action::Instr(_) => unreachable!("not generated"),
        };
        let Some(v) = v else { return Ok(None) };
        if i64::try_from(v).is_err() {
            return Err(Outside);
        }
        regs[dst.0] = v;
        let c = match &node.control {
            Control::Always(_) => 0,
            Control::Compare { a, b, .. } => match regs[a.0].cmp(&regs[b.0]) {
                std::cmp::Ordering::Less => 0,
                std::cmp::Ordering::Equal => 1,
                std::cmp::Ordering::Greater => 2,
            },
        };
        match node.cell(c) {
            None => return Ok(None),
            Some(Next::Halt) => return Ok((steps < allowance).then(|| regs[op.outputs[0].0])),
            Some(Next::Node(j)) => at = j,
        }
    }
}
