//! Labelled calls of programs with several results: every result is the acquired program's, a
//! primitive never stands in where the number of results or of arguments differs, and what no
//! allowed mode can serve is refused and counted.

mod ops;

use ops::{apply, int, quot_mod, then, STEPS};
use qlm_alu::{AluOp, Value};
use qlm_program::capability::{Id, Library};
use qlm_program::exec::Work;
use qlm_program::graph::{Memory, Next, Operation, ProgramGraph, StepBound};
use qlm_program::modes::{Bound, Callable, Executor, Mode, ModeError, Proof, Setup};
use qlm_program::store::Reg;
use std::collections::BTreeMap;

/// `a -> a + a`: one argument, one result.
fn double() -> Operation {
    Operation {
        graph: ProgramGraph::new(vec![then(apply(AluOp::Add, 1, 0, 0), Next::Halt)]),
        data: 2,
        constants: vec![],
        inputs: vec![Reg(0)],
        outputs: vec![Reg(1)],
        steps: STEPS,
        memory: Memory::None,
    }
}

const QUOT_MOD: usize = 0;
const DOUBLE: usize = 1;

struct World {
    library: Library,
    quot_mod: Id,
    double: Id,
}

fn world() -> World {
    let mut library = Library::new();
    let quot_mod = library.insert(&quot_mod()).unwrap();
    let double = library.insert(&double()).unwrap();
    World {
        library,
        quot_mod,
        double,
    }
}

impl World {
    /// 0: the two-result program, with QUOT claimed as its native equal and "proved" so; 1: the
    /// one-argument program with the two-argument ADD claimed and "proved".
    fn executor(&self, order: &[Mode]) -> Executor {
        let proof = |native| Proof {
            native,
            domain: vec![Bound::default(), Bound::default()],
            source: "test".into(),
        };
        Executor::new(Setup {
            library: &self.library,
            callables: vec![
                Callable {
                    acquired: Some(self.quot_mod),
                    native: Some(AluOp::Quot),
                    ..Callable::default()
                },
                Callable {
                    acquired: Some(self.double),
                    native: Some(AluOp::Add),
                    ..Callable::default()
                },
            ],
            proofs: BTreeMap::from([
                (self.quot_mod, proof(AluOp::Quot)),
                (self.double, proof(AluOp::Add)),
            ]),
            order,
            contract: None,
            alu: ops::alu(),
            bits: 1 << 16,
            memory: None,
        })
        .unwrap()
    }
}

const EVERY: [Mode; 4] = [
    Mode::Supplied,
    Mode::Verified,
    Mode::UnverifiedNative,
    Mode::Acquired,
];
const NATIVE_ONLY: [Mode; 3] = [Mode::Supplied, Mode::Verified, Mode::UnverifiedNative];

fn pair() -> [Value; 2] {
    [int(17), int(5)]
}

#[test]
fn every_result_of_a_program_is_served_and_labelled_acquired() {
    let w = world();
    let mut ex = w.executor(&EVERY);
    let mut work = Work::new(1000);
    // the primitives come first in the order and would give a value: none applies
    let s = ex.call(QUOT_MOD, &pair(), &mut work).unwrap();
    assert_eq!(s.mode, Some(Mode::Acquired));
    assert_eq!(
        (s.value.clone(), s.further.clone()),
        (Some(int(3)), vec![int(2)])
    );
    assert_eq!(s.values(), Some(vec![int(3), int(2)]));
    // a repeated call is counted, not re-executed, and gives every result again
    let used = work.used;
    let again = ex.call(QUOT_MOD, &pair(), &mut work).unwrap();
    assert_eq!(
        (again.values(), work.used),
        (Some(vec![int(3), int(2)]), used)
    );
    let r = ex.report();
    assert_eq!(
        (r.calls.of(Mode::Acquired), r.distinct.of(Mode::Acquired)),
        (2, 1)
    );
    assert_eq!(r.calls.total(), 2);
    // two instructions (the halt is the allowance's, not work)
    assert_eq!((r.acquired_steps, r.acquired_max_steps), (2, 2));
    // nothing was substituted, so there is nothing to audit
    assert_eq!(ex.audit(10, STEPS, &mut work), Ok((0, vec![])));
}

#[test]
fn no_primitive_stands_in_for_a_program_with_another_number_of_results() {
    let w = world();
    let mut ex = w.executor(&NATIVE_ONLY);
    let mut work = Work::new(1000);
    let s = ex.call(QUOT_MOD, &pair(), &mut work).unwrap();
    assert_eq!((s.mode, s.value.clone(), s.values()), (None, None, None));
    assert!(s.further.is_empty());
    let r = ex.report();
    assert_eq!(
        (r.calls.refused, r.distinct.refused, r.calls.total()),
        (1, 1, 1)
    );
    assert_eq!(work.used, 0);
}

#[test]
fn no_primitive_stands_in_for_a_program_of_another_arity() {
    let w = world();
    // ADD would add the two arguments; the program takes one: neither serves a call of two
    let mut ex = w.executor(&EVERY);
    let mut work = Work::new(1000);
    let s = ex.call(DOUBLE, &pair(), &mut work).unwrap();
    assert_eq!((s.mode, s.value), (None, None));
    // nor does ADD serve a call of one (it never could); the program does
    let s = ex.call(DOUBLE, &[int(21)], &mut work).unwrap();
    assert_eq!(
        (s.mode, s.value, s.further),
        (Some(Mode::Acquired), Some(int(42)), vec![])
    );
    let mut natives = w.executor(&NATIVE_ONLY);
    for args in [&pair()[..], &[int(21)]] {
        assert_eq!(natives.call(DOUBLE, args, &mut work).unwrap().mode, None);
    }
    assert_eq!(natives.report().calls.refused, 2);
}

#[test]
fn a_wider_contract_serves_several_results_too() {
    let w = world();
    let tight = StepBound {
        base: 2,
        per_unit: 0,
        max: 2,
    };
    let mut library = Library::new();
    let id = (library.insert(&Operation {
        steps: tight,
        ..quot_mod()
    }))
    .unwrap();
    assert_ne!(id, w.quot_mod);
    let setup = |contract| Setup {
        library: &library,
        callables: vec![Callable {
            acquired: Some(id),
            ..Callable::default()
        }],
        proofs: BTreeMap::new(),
        order: &[Mode::Acquired],
        contract,
        alu: ops::alu(),
        bits: 1 << 16,
        memory: None,
    };
    let mut work = Work::new(1000);
    // its own contract: two instructions and no step left for the halt
    let mut own = Executor::new(setup(None)).unwrap();
    assert_eq!(own.call(0, &pair(), &mut work).unwrap().mode, None);
    let mut wide = Executor::new(setup(Some(STEPS))).unwrap();
    let s = wide.call(0, &pair(), &mut work).unwrap();
    assert_eq!(s.values(), Some(vec![int(3), int(2)]));
    assert!(s.beyond_own_contract);
}

/// A callable that is both a supplied primitive and an acquired program is refused: the primitive
/// would serve it as `supplied`, and the program would never run nor be audited (review F4).
#[test]
fn a_callable_both_supplied_and_acquired_is_refused() {
    let w = world();
    for order in [
        [Mode::Supplied, Mode::Acquired],
        [Mode::Acquired, Mode::Supplied],
    ] {
        let r = Executor::new(Setup {
            library: &w.library,
            callables: vec![
                Callable {
                    acquired: Some(w.double),
                    ..Callable::default()
                },
                Callable {
                    supplied: Some(AluOp::Quot),
                    acquired: Some(w.quot_mod),
                    ..Callable::default()
                },
            ],
            proofs: BTreeMap::from([(
                w.quot_mod,
                Proof {
                    native: AluOp::Quot,
                    domain: vec![Bound::default(), Bound::default()],
                    source: "test".into(),
                },
            )]),
            order: &order,
            contract: None,
            alu: ops::alu(),
            bits: 1 << 16,
            memory: None,
        });
        assert_eq!(r.err(), Some(ModeError::SuppliedAndAcquired(1)));
    }
}

/// A primitive runs as its one-node program through the executor (its steps counted); a unary primitive has no
/// program form, so an executor that names one is refused at construction.
#[test]
fn primitives_run_as_programs_and_unary_ones_are_refused() {
    let w = world();
    let setup = |callables: Vec<Callable>| Setup {
        library: &w.library,
        callables,
        proofs: BTreeMap::new(),
        order: &[Mode::Supplied],
        contract: None,
        alu: ops::alu(),
        bits: 1 << 16,
        memory: None,
    };
    let add = Callable {
        supplied: Some(AluOp::Add),
        ..Callable::default()
    };
    let mut x = Executor::new(setup(vec![add])).unwrap();
    let served = x
        .call(0, &[Value::int(2), Value::int(3)], &mut Work::new(100))
        .unwrap();
    assert_eq!(served.value, Some(Value::int(5)));
    assert!(
        x.report().primitive_steps > 0,
        "the program's steps are counted"
    );
    for op in [AluOp::Neg, AluOp::Not] {
        let neg = Callable {
            supplied: Some(op),
            ..Callable::default()
        };
        assert_eq!(
            Executor::new(setup(vec![neg])).err(),
            Some(ModeError::NoProgramForm(op))
        );
    }
}
