use qlm_alu::{Alu, Limits, SymbolId, Value};
use qlm_program::rules::{run, verify_run};
use qlm_program::step::{Budget, Machine, ParseLimits, StepError};
use qlm_program::store::{Capacity, Reg, Store, StoreError};
use qlm_program::{parse_rule, parse_rules, Recorded, RunError, Selection};

/// Trace budget for tests that do not exercise it.
const TRACE: u64 = 1 << 40;
const PL: ParseLimits = ParseLimits {
    max_literal_chars: 64,
};

fn alu() -> Alu {
    Alu::new(Limits::bounded(1 << 12, 1 << 13))
}
fn store(regs: Vec<Value>) -> Store {
    Store::new(
        regs,
        Capacity {
            cells: 0,
            bits: 1 << 16,
        },
    )
    .unwrap()
}
fn machine(regs: Vec<Value>, steps: u64) -> Machine {
    Machine::new(
        store(regs),
        alu(),
        Budget {
            steps,
            trace_bits: TRACE,
        },
    )
}
fn go(m: &mut Machine, rules: &[qlm_program::Rule], start: &str) -> Result<String, RunError> {
    run(m, rules, start, &mut Vec::new())
}

/// A countdown loop, written as data in this test: labels form a cycle, termination is a rule.
const COUNTDOWN: &str = "\
-- r0 counts down to zero; r1 accumulates r2 each pass
IF top [r0 > #0] THEN APPLY ADD r1 r1 r2 GOTO dec
IF top [r0 = #0] THEN HALT GOTO done
IF dec THEN APPLY SUB r0 r0 #1 GOTO top
";

#[test]
fn a_loop_written_as_rules_runs_exactly_at_any_length() {
    let rules = parse_rules(COUNTDOWN, PL).unwrap();
    for n in [0i64, 1, 5, 1000] {
        let mut m = machine(vec![Value::int(n), Value::int(0), Value::int(7)], 10_000);
        assert_eq!(go(&mut m, &rules, "top"), Ok("done".to_string()));
        assert_eq!(m.store().reg(Reg(1)), Ok(&Value::int(7 * n)));
        assert_eq!(m.steps_used(), 2 * n as u64 + 1);
    }
}

#[test]
fn budget_stops_a_long_loop() {
    let rules = parse_rules(COUNTDOWN, PL).unwrap();
    let mut m = machine(vec![Value::int(1000), Value::int(0), Value::int(7)], 50);
    assert_eq!(
        go(&mut m, &rules, "top"),
        Err(RunError::Step(StepError::BudgetExhausted { steps: 50 }))
    );
}

#[test]
fn no_rule_and_ambiguity_are_errors_never_guesses() {
    let gap = parse_rules("IF top [r0 > #0] THEN HALT GOTO done\n", PL).unwrap();
    let mut m = machine(vec![Value::int(0)], 10);
    assert_eq!(
        go(&mut m, &gap, "top"),
        Err(RunError::NoRule {
            label: "top".into()
        })
    );
    assert_eq!(m.steps_used(), 0);
    let both = parse_rules(
        "IF top [r0 = #0] THEN HALT GOTO a\nIF top THEN HALT GOTO b\n",
        PL,
    )
    .unwrap();
    let mut m = machine(vec![Value::int(0)], 10);
    assert_eq!(
        go(&mut m, &both, "top"),
        Err(RunError::Ambiguous {
            label: "top".into(),
            rules: vec![0, 1]
        })
    );
}

#[test]
fn comparisons_that_cannot_be_evaluated_are_reported() {
    let rules = parse_rules("IF top [r0 > #0] THEN HALT GOTO done\n", PL).unwrap();
    let mut m = machine(vec![Value::Unknown(SymbolId(3))], 10);
    assert!(matches!(
        go(&mut m, &rules, "top"),
        Err(RunError::Test { rule: 0, .. })
    ));
    let mut m = machine(vec![Value::Bool(true)], 10);
    assert!(matches!(
        go(&mut m, &rules, "top"),
        Err(RunError::Test { rule: 0, .. })
    ));
    // A missing register is its own error, with the label and rule, and no step is taken.
    let rules = parse_rules("IF top [r9 = #2] THEN HALT GOTO done\n", PL).unwrap();
    let mut m = machine(vec![Value::int(0)], 10);
    assert_eq!(
        go(&mut m, &rules, "top"),
        Err(RunError::TestRead {
            label: "top".into(),
            rule: 0,
            error: StoreError::NoRegister {
                reg: Reg(9),
                registers: 1
            }
        })
    );
    assert_eq!(m.steps_used(), 0);
}

/// Regression (independent review of PR #10): the outcome must not depend on the order of the
/// tests inside a rule.
#[test]
fn test_order_within_a_rule_does_not_change_the_outcome() {
    let regs = || vec![Value::int(1), Value::Unknown(SymbolId(0))];
    let a = parse_rules(
        "IF a [r0 = #2] [r1 = #0] THEN HALT GOTO b\nIF a [r0 = #1] THEN HALT GOTO c\n",
        PL,
    )
    .unwrap();
    let b = parse_rules(
        "IF a [r1 = #0] [r0 = #2] THEN HALT GOTO b\nIF a [r0 = #1] THEN HALT GOTO c\n",
        PL,
    )
    .unwrap();
    let ra = go(&mut machine(regs(), 5), &a, "a");
    let rb = go(&mut machine(regs(), 5), &b, "a");
    assert!(matches!(ra, Err(RunError::Test { rule: 0, .. })), "{ra:?}");
    assert!(matches!(rb, Err(RunError::Test { rule: 0, .. })), "{rb:?}");
}

/// Regression (re-review N2): which error is reported must not depend on test order either.
#[test]
fn the_reported_error_does_not_depend_on_test_order() {
    let regs = || vec![Value::int(0), Value::Unknown(SymbolId(0))];
    let a = parse_rules("IF a [r1 = #0] [r9 = #0] THEN HALT GOTO b\n", PL).unwrap();
    let b = parse_rules("IF a [r9 = #0] [r1 = #0] THEN HALT GOTO b\n", PL).unwrap();
    let ra = go(&mut machine(regs(), 5), &a, "a");
    let rb = go(&mut machine(regs(), 5), &b, "a");
    assert_eq!(ra, rb);
    assert!(matches!(ra, Err(RunError::TestRead { .. })));
}

#[test]
fn an_alu_failure_in_an_instruction_is_a_step_error_and_changes_nothing() {
    let rules = parse_rules("IF a THEN APPLY DIV r0 r0 #0 GOTO b\n", PL).unwrap();
    let mut m = machine(vec![Value::int(1)], 5);
    assert!(matches!(
        go(&mut m, &rules, "a"),
        Err(RunError::Step(StepError::Alu(_)))
    ));
    assert_eq!(m.store().reg(Reg(0)), Ok(&Value::int(1)));
}

#[test]
fn verify_run_checks_the_rule_choices_not_only_the_instructions() {
    let rules = parse_rules(COUNTDOWN, PL).unwrap();
    let initial = store(vec![Value::int(3), Value::int(0), Value::int(7)]);
    let budget = Budget {
        steps: 100,
        trace_bits: TRACE,
    };
    let mut m = Machine::new(initial.clone(), alu(), budget);
    let mut log: Vec<Selection> = Vec::new();
    let result = run(&mut m, &rules, "top", &mut log);
    assert_eq!(log.len() as u64, m.steps_used());
    let rec = Recorded {
        log: &log,
        trace: m.trace(),
        result: &result,
    };
    assert!(verify_run(initial.clone(), alu(), budget, &rules, "top", &rec).is_ok());
    // The same instructions from a different rule set (an extra condition that happens to hold)
    // are detected through the logged selections (the values read differ).
    let other = parse_rules(
        &COUNTDOWN.replace("IF dec THEN", "IF dec [r2 = #7] THEN"),
        PL,
    )
    .unwrap();
    assert!(verify_run(initial.clone(), alu(), budget, &other, "top", &rec).is_err());
    // A forged selection is detected.
    let mut forged = log.clone();
    forged[1].rule = 0;
    let rec = Recorded {
        log: &forged,
        trace: m.trace(),
        result: &result,
    };
    assert!(verify_run(initial, alu(), budget, &rules, "top", &rec).is_err());
}

#[test]
fn rule_text_round_trips_and_rejects_malformed_lines() {
    for line in COUNTDOWN.lines().filter(|l| l.starts_with("IF")) {
        assert_eq!(parse_rule(line, PL).unwrap().to_string(), line);
    }
    assert!(parse_rule("IF a [r1 < #-7/3] [r2 = r3] THEN READ r0 r1 GOTO b", PL).is_some());
    assert!(parse_rule("IF fact:MUL|0|0|1 THEN HALT GOTO halt", PL).is_some());
    for bad in [
        "IF a THEN HALT",
        "IF a [r0 >= r1] THEN HALT GOTO b",
        "IF a [r0 > r1]THEN HALT GOTO b",
        "IF a [r0 > r1] THEN FACTORIAL r0 GOTO b",
        "IF  a THEN HALT GOTO b",
        "IF a THEN HALT GOTO b c",
        "if a THEN HALT GOTO b",
        "IF a\tb THEN HALT GOTO c",
        "IF #1 THEN HALT GOTO c",
        "IF a THEN HALT GOTO b[1]",
    ] {
        assert!(parse_rule(bad, PL).is_none(), "{bad:?}");
    }
    let long = format!("IF a [r0 = #{}] THEN HALT GOTO b", "9".repeat(65));
    assert!(
        parse_rule(&long, PL).is_none(),
        "literal over the parse limit"
    );
    let err = parse_rules("IF a THEN HALT GOTO b\nnonsense\n", PL).unwrap_err();
    assert_eq!(err.line, 2);
    assert_eq!(
        parse_rules("   -- an indented comment\nIF a THEN HALT GOTO b\n", PL)
            .unwrap()
            .len(),
        1
    );
}
