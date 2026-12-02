use qlm_alu::{Alu, Limits, SymbolId, Value};
use qlm_rule::{parse_rule, parse_rules, run, RunError};
use qlm_step::{Budget, Machine, StepError};
use qlm_store::{Capacity, Reg, Store};

fn machine(regs: Vec<Value>, steps: u64) -> (Machine, Alu) {
    let alu = Alu::new(Limits::bounded(1 << 12, 1 << 13));
    (
        Machine::new(
            Store::new(
                regs,
                Capacity {
                    cells: 0,
                    bits: 1 << 16,
                },
            )
            .unwrap(),
            alu,
            Budget { steps },
        ),
        alu,
    )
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
    let rules = parse_rules(COUNTDOWN).unwrap();
    for n in [0i64, 1, 5, 1000] {
        let (mut m, alu) = machine(vec![Value::int(n), Value::int(0), Value::int(7)], 10_000);
        assert_eq!(run(&mut m, &alu, &rules, "top"), Ok("done".to_string()));
        assert_eq!(m.store().reg(Reg(1)), Ok(&Value::int(7 * n)));
        assert_eq!(m.steps_used(), 2 * n as u64 + 1);
    }
}

#[test]
fn budget_stops_a_long_loop() {
    let rules = parse_rules(COUNTDOWN).unwrap();
    let (mut m, alu) = machine(vec![Value::int(1000), Value::int(0), Value::int(7)], 50);
    assert_eq!(
        run(&mut m, &alu, &rules, "top"),
        Err(RunError::Step(StepError::BudgetExhausted { steps: 50 }))
    );
}

#[test]
fn no_rule_and_ambiguity_are_errors_never_guesses() {
    let gap = parse_rules("IF top [r0 > #0] THEN HALT GOTO done\n").unwrap();
    let (mut m, alu) = machine(vec![Value::int(0)], 10);
    assert_eq!(
        run(&mut m, &alu, &gap, "top"),
        Err(RunError::NoRule {
            label: "top".into()
        })
    );
    assert_eq!(m.steps_used(), 0);
    let both = parse_rules("IF top [r0 = #0] THEN HALT GOTO a\nIF top THEN HALT GOTO b\n").unwrap();
    let (mut m, alu) = machine(vec![Value::int(0)], 10);
    assert_eq!(
        run(&mut m, &alu, &both, "top"),
        Err(RunError::Ambiguous {
            label: "top".into(),
            rules: vec![0, 1]
        })
    );
}

#[test]
fn comparisons_the_alu_cannot_decide_are_reported() {
    let rules = parse_rules("IF top [r0 > #0] THEN HALT GOTO done\n").unwrap();
    let (mut m, alu) = machine(vec![Value::Unknown(SymbolId(3))], 10);
    assert!(matches!(
        run(&mut m, &alu, &rules, "top"),
        Err(RunError::Test { .. })
    ));
    let (mut m, alu) = machine(vec![Value::Bool(true)], 10);
    assert!(matches!(
        run(&mut m, &alu, &rules, "top"),
        Err(RunError::Test { .. })
    ));
}

#[test]
fn rule_text_round_trips_and_rejects_malformed_lines() {
    for line in COUNTDOWN.lines().filter(|l| l.starts_with("IF")) {
        assert_eq!(parse_rule(line).unwrap().to_string(), line);
    }
    assert!(parse_rule("IF a [r1 < #-7/3] [r2 = r3] THEN READ r0 r1 GOTO b").is_some());
    for bad in [
        "IF a THEN HALT",
        "IF a [r0 >= r1] THEN HALT GOTO b",
        "IF a [r0 > r1]THEN HALT GOTO b",
        "IF a [r0 > r1] THEN FACTORIAL r0 GOTO b",
        "IF  a THEN HALT GOTO b",
        "IF a THEN HALT GOTO b c",
        "if a THEN HALT GOTO b",
    ] {
        assert!(parse_rule(bad).is_none(), "{bad:?}");
    }
    let err = parse_rules("IF a THEN HALT GOTO b\nnonsense\n").unwrap_err();
    assert_eq!(err.line, 2);
}
