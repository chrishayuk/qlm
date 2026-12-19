//! The one refusal rule (`Invocable::classify`) over every outcome and every limit, checked and unchecked: each
//! declared bound is a bound (counted by the cycle as a cut), and only the program's own answer on its arguments is
//! `Refused` (an evaluation). Guardian on #231, carried to #232: no bound or budget may reach `RefusalReason::Invalid`.

use qlm_alu::{AluOp, Value};
use qlm_block::cycle::{RefusalClass, RefusalReason};
use qlm_block::invoke::{Applied, Classified, Invocable};
use qlm_block::quantity::supplied::supplied;
use qlm_program::contract::{ContractId, Limit, Malformed, Outcome};
use qlm_program::exec::ExecError;

/// Which class an application is, without its value.
#[derive(Debug, PartialEq)]
enum Is {
    Value,
    Spent,
    StepBound,
    ExecBound,
    Refused,
}

fn is(c: Classified) -> Is {
    match c {
        Classified::Value(_) => Is::Value,
        Classified::Spent => Is::Spent,
        Classified::StepBound => Is::StepBound,
        Classified::ExecBound => Is::ExecBound,
        Classified::Refused => Is::Refused,
    }
}

fn contract() -> Option<ContractId> {
    Some("00".repeat(32).parse().expect("a contract id"))
}

fn classify(
    cap: &Invocable,
    outcome: Outcome,
    steps: u64,
    contract: Option<ContractId>,
    allowance: u64,
) -> Is {
    let applied = Applied {
        outcome,
        steps,
        contract,
    };
    is(cap.classify(applied, allowance))
}

/// The program's own answers: every outcome that is not a limit.
fn answers() -> Vec<Outcome> {
    vec![
        Outcome::Success(vec![]),
        Outcome::Success(vec![Value::int(1), Value::int(2)]),
        Outcome::NoContract,
        Outcome::Malformed(Malformed::Arity {
            expected: 2,
            given: 1,
        }),
        Outcome::OutsideDomain { argument: 0 },
        Outcome::Undefined,
        Outcome::Failed(ExecError::NoMemory),
    ]
}

/// Every declared limit other than the shared step budget.
const EXEC_BOUNDS: [Limit; 6] = [
    Limit::ResultBits,
    Limit::WorkBits,
    Limit::StoreBits,
    Limit::StoreCells,
    Limit::TraceBits,
    Limit::OwnSteps,
];

#[test]
fn every_declared_limit_is_a_bound_and_only_the_program_s_answer_is_refused() {
    let cap = supplied(AluOp::Mul).expect("a supplied operation");
    for checked in [None, contract()] {
        // no step bound reached: steps 0
        assert_eq!(
            classify(
                &cap,
                Outcome::Success(vec![Value::int(6)]),
                0,
                checked,
                u64::MAX
            ),
            Is::Value
        );
        for limit in EXEC_BOUNDS {
            assert_eq!(
                classify(&cap, Outcome::Exhausted(limit), 0, checked, u64::MAX),
                Is::ExecBound,
                "{limit:?}, checked {}",
                checked.is_some()
            );
        }
        for outcome in answers() {
            assert_eq!(
                classify(&cap, outcome.clone(), 0, checked, u64::MAX),
                Is::Refused,
                "{outcome:?}, checked {}",
                checked.is_some()
            );
        }
    }
}

#[test]
fn the_step_budget_is_spent_under_a_smaller_allowance_and_the_program_s_bound_otherwise() {
    let cap = supplied(AluOp::Mul).expect("a supplied operation");
    let w = cap.work;
    assert!(w > 1, "a supplied operation declares some work");
    let budget = Outcome::Exhausted(Limit::TotalSteps);
    for checked in [None, contract()] {
        // the program's own bound: the allowance covered its work
        assert_eq!(
            classify(&cap, budget.clone(), w, checked, u64::MAX),
            Is::StepBound
        );
        // the caller's account: the allowance was below the program's work
        assert_eq!(
            classify(&cap, budget.clone(), w - 1, checked, w - 1),
            Is::Spent
        );
    }
    // a contract's own per-call allowance is a declared bound, not the caller's account, even when the caller's
    // allowance is smaller than the program's work: never Spent
    assert_eq!(
        classify(
            &cap,
            Outcome::Exhausted(Limit::OwnSteps),
            0,
            contract(),
            w - 1
        ),
        Is::ExecBound
    );
}

#[test]
fn a_depth_past_64_bits_is_a_range_cut_and_invalid_stays_an_evaluation() {
    assert_eq!(RefusalReason::Range.class(), RefusalClass::Range);
    assert_eq!(RefusalReason::Bound.class(), RefusalClass::Bound);
    assert_eq!(
        RefusalReason::Invalid("an operand the derivation does not have".into()).class(),
        RefusalClass::Evaluated
    );
}
