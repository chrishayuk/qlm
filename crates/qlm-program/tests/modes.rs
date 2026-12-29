//! Labelled calls: the order of modes is the caller's and is obeyed; nothing is substituted outside
//! it; refusals are counted; the account distinguishes calls from distinct calls; the caller's
//! work limit is an error that leaves no trace; malformed setups are refused.

use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_program::capability::{CapabilityError, Id, Library};
use qlm_program::exec::Work;
use qlm_program::graph::{
    Action, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound,
};
use qlm_program::modes::{Bound, Callable, Executor, Mode, ModeError, Proof, Setup};
use qlm_program::step::{Instr, Operand};
use qlm_program::store::Reg;
use std::collections::BTreeMap;

fn int(v: i64) -> Value {
    Value::Int(BigInt::from(v))
}

fn apply(op: AluOp, dst: usize, a: usize, b: usize) -> Action {
    Action::Instr(Instr::Apply {
        op,
        dst: Reg(dst),
        args: vec![Operand::Reg(Reg(a)), Operand::Reg(Reg(b))],
    })
}

/// x * y for x >= 0 by repeated addition: 2x steps (1 for x = 0); allowance 4 + 2 * (|x| + |y|), at most `max`.
fn mul(max: u64) -> Operation {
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
        constants: vec![int(0), int(1)],
        inputs: vec![Reg(1), Reg(2)],
        outputs: vec![Reg(0)],
        steps: StepBound {
            base: 4,
            per_unit: 2,
            max,
        },
        memory: Memory::None,
    }
}

struct World {
    library: Library,
    mul: Id,
}

fn world() -> World {
    let mut library = Library::new();
    let mul = library.insert(&mul(40)).unwrap();
    World { library, mul }
}

const ADD: usize = 0;
const MUL: usize = 1;
const NOTHING: usize = 2;

impl World {
    /// Callables: 0 a supplied ADD; 1 the acquired multiplication with `native` as its claimed
    /// native equal; 2 nothing at all.
    fn setup<'a>(&'a self, order: &'a [Mode], native: Option<AluOp>) -> Setup<'a> {
        Setup {
            library: &self.library,
            callables: vec![
                Callable {
                    supplied: Some(AluOp::Add),
                    ..Callable::default()
                },
                Callable {
                    acquired: Some(self.mul),
                    native,
                    ..Callable::default()
                },
                Callable::default(),
            ],
            proofs: BTreeMap::new(),
            order,
            contract: None,
            alu: Alu::new(Limits::bounded(256, 512)),
            bits: 1 << 16,
            memory: None,
        }
    }

    fn proof(&self, min: i64) -> BTreeMap<Id, Proof> {
        let domain = vec![
            Bound {
                min: Some(BigInt::from(min)),
                max: None,
            },
            Bound::default(),
        ];
        BTreeMap::from([(
            self.mul,
            Proof {
                native: AluOp::Mul,
                domain,
                source: "test".into(),
            },
        )])
    }
}

const DEFAULT: [Mode; 2] = [Mode::Supplied, Mode::Acquired];

#[test]
fn default_order_substitutes_nothing() {
    let w = world();
    let mut ex = Executor::new(w.setup(&DEFAULT, Some(AluOp::Mul))).unwrap();
    let mut work = Work::new(1 << 20);
    let s = ex.call(ADD, &[int(3), int(4)], &mut work).unwrap();
    assert_eq!((s.mode, s.value), (Some(Mode::Supplied), Some(int(7))));
    let s = ex.call(MUL, &[int(6), int(7)], &mut work).unwrap();
    assert_eq!((s.mode, s.value), (Some(Mode::Acquired), Some(int(42))));
    assert_eq!(work.used, 12);
    // 2 * 30 steps exceed the contract's maximum of 40: refused, although a native equal is named
    let s = ex.call(MUL, &[int(30), int(2)], &mut work).unwrap();
    assert_eq!((s.mode, s.value), (None, None));
    // nothing can serve it; the wrong number of arguments; a supplied primitive the ALU refuses
    assert_eq!(ex.call(NOTHING, &[int(1)], &mut work).unwrap().mode, None);
    assert_eq!(ex.call(MUL, &[int(1)], &mut work).unwrap().mode, None);
    let s = ex.call(ADD, &[int(1), Value::Bool(true)], &mut work);
    assert_eq!(s.unwrap().mode, None);
    // a repeat is counted and not executed again
    let used = work.used;
    assert_eq!(
        ex.call(MUL, &[int(6), int(7)], &mut work).unwrap().value,
        Some(int(42))
    );
    assert_eq!(work.used, used);
    let r = ex.report();
    assert_eq!(
        (
            r.calls.of(Mode::Supplied),
            r.calls.of(Mode::Acquired),
            r.calls.refused
        ),
        (1, 2, 4)
    );
    assert_eq!((r.distinct.of(Mode::Acquired), r.distinct.refused), (1, 4));
    assert_eq!(
        r.calls.of(Mode::UnverifiedNative) + r.calls.of(Mode::Verified),
        0
    );
    assert_eq!(r.calls.total(), 7);
    // 12 steps of the success, the whole allowance (40) of the failure
    assert_eq!((r.acquired_steps, r.acquired_max_steps), (52, 12));
    assert_eq!(ex.served().count(), 6);
}

#[test]
fn substitution_only_when_named_and_labelled() {
    let w = world();
    let order = [Mode::Supplied, Mode::Acquired, Mode::UnverifiedNative];
    let mut ex = Executor::new(w.setup(&order, Some(AluOp::Mul))).unwrap();
    let mut work = Work::new(1 << 20);
    let s = ex.call(MUL, &[int(30), int(2)], &mut work).unwrap();
    assert_eq!(
        (s.mode, s.value),
        (Some(Mode::UnverifiedNative), Some(int(60)))
    );
    assert_eq!(
        ex.call(MUL, &[int(6), int(7)], &mut work).unwrap().mode,
        Some(Mode::Acquired)
    );
    // the audit runs the program under a wide contract and agrees
    let wide = StepBound {
        base: 64,
        per_unit: 64,
        max: 1 << 20,
    };
    assert_eq!(ex.audit(10, wide, &mut work), Ok((1, vec![])));
    assert_eq!(ex.audit(0, wide, &mut work), Ok((0, vec![])));
    // a native "equal" that is not equal is found by the audit, and was labelled all along
    let mut ex = Executor::new(w.setup(&[Mode::UnverifiedNative], Some(AluOp::Add))).unwrap();
    let s = ex.call(MUL, &[int(3), int(5)], &mut work).unwrap();
    assert_eq!(
        (s.mode, s.value),
        (Some(Mode::UnverifiedNative), Some(int(8)))
    );
    assert_eq!(ex.audit(10, wide, &mut work), Ok((1, vec![0])));
    assert_eq!(ex.audit(10, wide, &mut Work::new(2)), Err(ModeError::Work));
}

#[test]
fn verified_needs_the_identity_and_the_domain() {
    let w = world();
    let order = [Mode::Verified, Mode::Acquired];
    let mut setup = w.setup(&order, None);
    setup.proofs = w.proof(0);
    let mut ex = Executor::new(setup).unwrap();
    let mut work = Work::new(1 << 20);
    let s = ex.call(MUL, &[int(30), int(2)], &mut work).unwrap();
    assert_eq!((s.mode, s.value), (Some(Mode::Verified), Some(int(60))));
    assert_eq!(work.used, 0);
    // outside the theorem's domain the program runs (and here gives its own answer for x < 0)
    let s = ex.call(MUL, &[int(-1), int(5)], &mut work).unwrap();
    assert_eq!((s.mode, s.value), (Some(Mode::Acquired), Some(int(0))));
    // a callable without that identity is not served by the proof; non-integers are outside it
    assert_eq!(
        ex.call(ADD, &[int(1), int(2)], &mut work).unwrap().mode,
        None
    );
    let s = ex
        .call(MUL, &[Value::Bool(true), int(2)], &mut work)
        .unwrap();
    assert_ne!(s.mode, Some(Mode::Verified));
    // a proof for another identity serves nothing
    let mut other = Library::new();
    let id = other.insert(&mul(41)).unwrap();
    let mut setup = w.setup(&[Mode::Verified], None);
    setup.proofs = BTreeMap::from([(id, w.proof(0).remove(&w.mul).unwrap())]);
    let mut ex = Executor::new(setup).unwrap();
    assert_eq!(
        ex.call(MUL, &[int(3), int(2)], &mut work).unwrap().mode,
        None
    );
}

#[test]
fn a_wider_contract_is_counted() {
    let w = world();
    let mut setup = w.setup(&DEFAULT, None);
    setup.contract = Some(StepBound {
        base: 8,
        per_unit: 8,
        max: 1 << 20,
    });
    let mut ex = Executor::new(setup).unwrap();
    let mut work = Work::new(1 << 20);
    assert_eq!(
        ex.call(MUL, &[int(30), int(2)], &mut work).unwrap().value,
        Some(int(60))
    );
    assert!(
        ex.call(MUL, &[int(30), int(2)], &mut work)
            .unwrap()
            .beyond_own_contract
    );
    assert!(
        !ex.call(MUL, &[int(3), int(2)], &mut work)
            .unwrap()
            .beyond_own_contract
    );
    // exactly at the boundary: 2x steps halt only under an allowance above 2x; own is min(4 + 2(x + y), 40)
    assert!(
        !ex.call(MUL, &[int(19), int(0)], &mut work)
            .unwrap()
            .beyond_own_contract
    );
    assert!(
        ex.call(MUL, &[int(20), int(0)], &mut work)
            .unwrap()
            .beyond_own_contract
    );
    let r = ex.report();
    assert_eq!(
        (r.distinct_beyond_own_contract, r.acquired_max_steps),
        (2, 60)
    );
    assert_eq!(
        (r.calls.of(Mode::Acquired), r.distinct.of(Mode::Acquired)),
        (5, 4)
    );
}

#[test]
fn spent_work_is_an_error_and_leaves_no_trace() {
    let w = world();
    let mut ex = Executor::new(w.setup(&DEFAULT, None)).unwrap();
    let mut work = Work::new(5);
    assert_eq!(
        ex.call(MUL, &[int(6), int(7)], &mut work),
        Err(ModeError::Work)
    );
    assert_eq!(ex.report(), Default::default());
    assert_eq!(ex.served().count(), 0);
    // with work again, the call is executed afresh
    let s = ex
        .call(MUL, &[int(6), int(7)], &mut Work::new(100))
        .unwrap();
    assert_eq!(s.value, Some(int(42)));
    assert_eq!(ex.report().acquired_steps, 12);
}

#[test]
fn malformed_setups_and_calls_are_refused() {
    let w = world();
    let made = |s: Setup<'_>| Executor::new(s).err();
    assert_eq!(made(w.setup(&[], None)), Some(ModeError::NoModes));
    let twice = [Mode::Acquired, Mode::Supplied, Mode::Acquired];
    assert_eq!(
        made(w.setup(&twice, None)),
        Some(ModeError::Repeated(Mode::Acquired))
    );
    assert_eq!(
        made(w.setup(&[Mode::Verified], None)),
        Some(ModeError::NoProofs)
    );
    assert_eq!(
        made(w.setup(&[Mode::UnverifiedNative], None)),
        Some(ModeError::NoNative)
    );
    let empty = Library::new();
    let mut setup = w.setup(&DEFAULT, None);
    setup.library = &empty;
    let unresolved = ModeError::Library(CapabilityError::Unresolved(w.mul));
    assert_eq!(made(setup), Some(unresolved));
    let mut ex = Executor::new(w.setup(&DEFAULT, None)).unwrap();
    assert_eq!(
        ex.call(3, &[], &mut Work::new(1)),
        Err(ModeError::NoCallable(3))
    );
    assert_eq!(ex.order(), &DEFAULT);
    for m in Mode::ALL {
        assert_eq!(Mode::from_name(m.name()), Some(m));
    }
    assert_eq!(Mode::from_name("native"), None);
}
