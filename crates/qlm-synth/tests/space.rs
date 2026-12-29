//! The candidate space: sound canonical forms, refusals, determinism.

mod common;
use common::{task, Gen};
use qlm_alu::AluOp;
use qlm_program::graph::{Action, Control};
use qlm_program::step::{Instr, Operand};
use qlm_synth::eval;
use qlm_synth::space::{Space, SpaceError};
use qlm_synth::task::{Frame, InputError, Task, Vocabulary};

/// The space's instructions (no calls in these spaces).
fn instrs(s: &Space) -> Vec<&Instr> {
    s.actions
        .iter()
        .map(|a| match a {
            Action::Instr(i) => i,
            Action::Call(_) => panic!("no operations supplied"),
        })
        .collect()
}

fn regs(i: &Instr) -> (usize, Vec<usize>) {
    match i {
        Instr::Apply { dst, args, .. } => (
            dst.0,
            args.iter()
                .map(|a| match a {
                    Operand::Reg(r) => r.0,
                    _ => panic!(),
                })
                .collect(),
        ),
        Instr::Read {
            dst,
            addr: Operand::Reg(r),
        } => (dst.0, vec![r.0]),
        _ => panic!("unexpected {i:?}"),
    }
}

#[test]
fn refusals() {
    assert_eq!(
        Space::new(&task(&[AluOp::Add, AluOp::Div], false)).err(),
        Some(SpaceError::Unsupported(AluOp::Div))
    );
    let mut t = task(&[AluOp::Add], false);
    t.output = 3;
    assert_eq!(
        Space::new(&t).err(),
        Some(SpaceError::Task(InputError::OutputNotData(3)))
    );
    let t = Task {
        frame: Frame {
            data: 0,
            constants: vec![0],
        },
        vocabulary: Vocabulary {
            ops: vec![],
            read: false,
        },
        output: 0,
        further: vec![],
    };
    assert_eq!(
        Space::new(&t).err(),
        Some(SpaceError::Task(InputError::FrameSize))
    );
}

#[test]
fn canonical_forms() {
    let s = Space::new(&task(&[AluOp::Add, AluOp::Sub, AluOp::Mul], true)).unwrap();
    let mut noops = 0;
    let mut constants = std::collections::HashSet::new();
    for i in instrs(&s) {
        let (dst, args) = regs(i);
        assert!(dst < 3, "writes a constant register: {i:?}");
        if let Instr::Apply {
            op: AluOp::Add | AluOp::Mul,
            ..
        } = i
        {
            assert!(
                args[0] <= args[1],
                "commutative operands out of order: {i:?}"
            );
        }
        if let Instr::Apply { op, .. } = i {
            if args[0] >= 3 && args[1] >= 3 {
                // a constant-only instruction sets dst to a constant: once per (dst, value)
                let v = eval::apply(*op, args[0] as i64 - 3, args[1] as i64 - 3).unwrap();
                assert!(
                    constants.insert((dst, v)),
                    "constant {v} into r{dst} kept twice: {i:?}"
                );
            }
            noops += usize::from(
                matches!(i, Instr::Apply { op: AluOp::Add, .. })
                    && args.contains(&3)
                    && args.contains(&dst),
            );
        }
    }
    assert!(noops <= 1, "more than one no-op");
    // controls: Always first, then every comparison except constant against constant
    assert_eq!(s.controls[0], Control::Always(None));
    assert_eq!(s.controls.len(), 1 + 10 - 1);
    assert_eq!(
        s,
        Space::new(&task(&[AluOp::Add, AluOp::Sub, AluOp::Mul], true)).unwrap(),
        "not deterministic"
    );
}

/// Removal is sound: on random states, every instruction of the full (unreduced) set computes
/// the same state as some kept instruction.
#[test]
fn nothing_lost() {
    let t = task(
        &[AluOp::Add, AluOp::Sub, AluOp::Mul, AluOp::Quot, AluOp::Mod],
        false,
    );
    let s = Space::new(&t).unwrap();
    let mut g = Gen(5);
    let states: Vec<Vec<i64>> = (0..40)
        .map(|_| vec![g.range(-30, 30), g.range(-30, 30), g.range(-30, 30), 0, 1])
        .collect();
    let effect = |i: &Instr| -> Vec<Option<Vec<i64>>> {
        states
            .iter()
            .map(|st| {
                let mut r = st.clone();
                eval::execute(i, &mut r, &[]).map(|_| r)
            })
            .collect()
    };
    let kept: Vec<_> = instrs(&s).into_iter().map(effect).collect();
    let reg = |r| Operand::Reg(qlm_program::store::Reg(r));
    for &op in &t.vocabulary.ops {
        for dst in 0..3 {
            for a in 0..5 {
                for b in 0..5 {
                    let i = Instr::Apply {
                        op,
                        dst: qlm_program::store::Reg(dst),
                        args: vec![reg(a), reg(b)],
                    };
                    let e = effect(&i);
                    if e.iter().all(Option::is_none) {
                        continue; // always undefined (a constant zero divisor): rightly dropped
                    }
                    let same_as_noop = e.iter().zip(&states).all(|(x, st)| x.as_ref() == Some(st));
                    assert!(same_as_noop || kept.contains(&e), "{i:?} lost");
                }
            }
        }
    }
}

/// Identities are recognised by the constants' values, not their positions.
#[test]
fn constants_by_value() {
    let mut swapped = task(&[AluOp::Add, AluOp::Sub, AluOp::Mul], false);
    swapped.frame.constants = vec![1, 0];
    let a = Space::new(&task(&[AluOp::Add, AluOp::Sub, AluOp::Mul], false)).unwrap();
    let b = Space::new(&swapped).unwrap();
    assert_eq!(a.actions.len(), b.actions.len());
}
