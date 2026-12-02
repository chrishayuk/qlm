//! `qlm-rule`: executes acquired rules. The rules are data (text, loaded at run time). Nothing in
//! this crate knows any task or algorithm.
//!
//! # Rules
//! A [`Rule`] is a pattern and a transition:
//! - **pattern:** a control label, plus zero or more comparisons `a REL b` between operands
//!   (registers or literal values), where `REL` is `<`, `=` or `>`, evaluated by the ALU's `LT`,
//!   `EQ` and `GT`;
//! - **transition:** one instruction (see `qlm-step`) and the next control label.
//!
//! Loops are cycles among labels; branches are rules that share a label and differ in their
//! comparisons; termination is a rule whose instruction is `HALT`. None of these is a construct
//! of the executor.
//!
//! # Execution ([`run`])
//! At each step exactly one rule must match the current label and state:
//! - none matches: [`RunError::NoRule`];
//! - more than one matches: [`RunError::Ambiguous`] (a rule set must be deterministic; the executor
//!   never picks one);
//! - a comparison the ALU cannot evaluate (for example an unknown operand): [`RunError::Test`];
//!   a comparison reading a missing register: [`RunError::TestRead`]. All tests of all rules with
//!   the current label are evaluated before choosing, so this does not depend on test order.
//!
//! Then the instruction runs through the `qlm-step` machine (atomic, budgeted, traced) and the label
//! moves on. Every choice is logged ([`Selection`]: step, label, rule, values read), and
//! [`verify_run`] re-executes a run to check the choices as well as the instructions. Execution ends at `HALT`, at the first error, or when the machine's step budget is
//! spent. Comparisons cost no machine steps.
//!
//! # Program graphs ([`graph`])
//! The node-and-table form in which programs are acquired; [`graph::ProgramGraph::to_rules`] gives
//! the equivalent rule set.
//!
//! # Text form
//! One rule per line: `IF <label> [<a> <rel> <b>]... THEN <instruction> GOTO <label>`. Labels use
//! `A-Z a-z 0-9 _ : | . -`. Blank lines and (optionally indented) lines starting with `--` are
//! ignored. Parsing takes caller-supplied [`ParseLimits`] (literal length is checked before any
//! arithmetic).

pub mod graph;

use std::fmt;

use qlm_alu::{AluOp, Value};
use qlm_step::{
    parse_instr, parse_operand, Budget, Instr, Machine, Operand, ParseLimits, StepError, StepRecord,
};
use qlm_store::{Reg, Store, StoreError};

/// A comparison relation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rel {
    Lt,
    Eq,
    Gt,
}

impl Rel {
    fn op(self) -> AluOp {
        match self {
            Rel::Lt => AluOp::Lt,
            Rel::Eq => AluOp::Eq,
            Rel::Gt => AluOp::Gt,
        }
    }
    fn symbol(self) -> &'static str {
        match self {
            Rel::Lt => "<",
            Rel::Eq => "=",
            Rel::Gt => ">",
        }
    }
}

/// One comparison of a pattern.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Test {
    pub a: Operand,
    pub rel: Rel,
    pub b: Operand,
}

/// An acquired rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rule {
    pub label: String,
    pub tests: Vec<Test>,
    pub instr: Instr,
    pub next: String,
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "IF {}", self.label)?;
        for t in &self.tests {
            write!(f, " [{} {} {}]", t.a, t.rel.symbol(), t.b)?;
        }
        write!(f, " THEN {} GOTO {}", self.instr, self.next)
    }
}

/// A line that is not a rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub line: usize,
    pub text: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: not a rule: {:?}", self.line, self.text)
    }
}

impl std::error::Error for ParseError {}

/// Labels: one or more of `A-Z a-z 0-9 _ : | . -` (no whitespace, brackets or `#`).
fn label_ok(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_:|.-".contains(&b))
}

/// Parses one rule line.
pub fn parse_rule(line: &str, limits: ParseLimits) -> Option<Rule> {
    let rest = line.strip_prefix("IF ")?;
    let (head, tail) = rest.split_once(" THEN ")?;
    let (instr, next) = tail.rsplit_once(" GOTO ")?;
    let (label, tests_text) = match head.split_once(' ') {
        Some((l, t)) => (l, t),
        None => (head, ""),
    };
    let mut tests = Vec::new();
    let mut t = tests_text;
    while !t.is_empty() {
        let inner = t.strip_prefix('[')?;
        let (body, after) = inner.split_once(']')?;
        let parts: Vec<&str> = body.split(' ').collect();
        let [a, rel, b] = parts.as_slice() else {
            return None;
        };
        let rel = match *rel {
            "<" => Rel::Lt,
            "=" => Rel::Eq,
            ">" => Rel::Gt,
            _ => return None,
        };
        tests.push(Test {
            a: parse_operand(a, limits)?,
            rel,
            b: parse_operand(b, limits)?,
        });
        if !after.is_empty() && !after.starts_with(' ') {
            return None;
        }
        t = after.strip_prefix(' ').unwrap_or(after);
    }
    let rule = Rule {
        label: label.to_string(),
        tests,
        instr: parse_instr(instr, limits).ok()?,
        next: next.to_string(),
    };
    (label_ok(&rule.label) && label_ok(&rule.next) && rule.to_string() == line).then_some(rule)
}

/// Parses a rule file. Blank lines and comment lines (optionally indented, starting `--`) are
/// skipped.
pub fn parse_rules(text: &str, limits: ParseLimits) -> Result<Vec<Rule>, ParseError> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty() && !l.trim_start().starts_with("--"))
        .map(|(i, l)| {
            parse_rule(l, limits).ok_or(ParseError {
                line: i + 1,
                text: l.to_string(),
            })
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunError {
    /// No rule matches this label and state.
    NoRule { label: String },
    /// More than one rule matches (indices into the rule set).
    Ambiguous { label: String, rules: Vec<usize> },
    /// A comparison could not be evaluated by the ALU.
    Test {
        label: String,
        rule: usize,
        error: qlm_alu::AluError,
    },
    /// A comparison reads a register that does not exist.
    TestRead {
        label: String,
        rule: usize,
        error: StoreError,
    },
    /// The instruction failed (including a spent budget or a halted machine).
    Step(StepError),
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RunError::NoRule { label } => write!(f, "no rule matches at {label}"),
            RunError::Ambiguous { label, rules } => {
                write!(f, "rules {rules:?} all match at {label}")
            }
            RunError::Test { label, rule, error } => write!(f, "at {label}, rule {rule}: {error}"),
            RunError::TestRead { label, rule, error } => {
                write!(f, "at {label}, rule {rule}: {error}")
            }
            RunError::Step(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for RunError {}

/// One rule selection, as logged by [`run`]: the machine step it chose, the label, the rule's
/// index, and every register value its tests read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    pub step: u64,
    pub label: String,
    pub rule: usize,
    pub reads: Vec<(Reg, Value)>,
}

/// Evaluates every test of a rule (no short-circuit, so the outcome does not depend on test
/// order). Returns whether all hold, with the registers read.
fn evaluate(m: &Machine, idx: usize, rule: &Rule) -> Result<(bool, Vec<(Reg, Value)>), RunError> {
    let mut reads = Vec::new();
    let mut all = true;
    // Errors are collected from every test, and the one reported is chosen independently of test
    // order: a missing register (TestRead) before an ALU failure (Test), then by the canonical text
    // of the failing test.
    let mut errs: Vec<(u8, String, RunError)> = Vec::new();
    for t in &rule.tests {
        let mut get = |o: &Operand| -> Result<Value, RunError> {
            match o {
                Operand::Lit(v) => Ok(v.clone()),
                Operand::Reg(r) => {
                    let v = m
                        .store()
                        .reg(*r)
                        .cloned()
                        .map_err(|error| RunError::TestRead {
                            label: rule.label.clone(),
                            rule: idx,
                            error,
                        })?;
                    reads.push((*r, v.clone()));
                    Ok(v)
                }
            }
        };
        let r = get(&t.a)
            .and_then(|a| Ok((a, get(&t.b)?)))
            .and_then(|(a, b)| {
                m.alu()
                    .apply(t.rel.op(), &[a, b])
                    .map_err(|error| RunError::Test {
                        label: rule.label.clone(),
                        rule: idx,
                        error,
                    })
            });
        match r {
            Ok(Value::Bool(true)) => {}
            Ok(_) => all = false,
            Err(e) => {
                let rank = if matches!(e, RunError::TestRead { .. }) {
                    0
                } else {
                    1
                };
                errs.push((rank, format!("{} {} {}", t.a, t.rel.symbol(), t.b), e));
            }
        }
    }
    errs.sort_by(|x, y| (x.0, &x.1).cmp(&(y.0, &y.1)));
    match errs.into_iter().next().map(|(_, _, e)| e) {
        Some(e) => Err(e),
        None => Ok((all, reads)),
    }
}

/// Runs `rules` on `machine` from control label `start` until `HALT` or an error, appending one
/// [`Selection`] per step to `log`. Returns the final label.
///
/// At each step every rule with the current label is evaluated completely; if any of their tests
/// cannot be evaluated, the step fails (the first such rule, in rule order, is reported), whatever
/// the other rules' tests give. So the result does not depend on the order of tests within a rule.
/// Comparisons use the machine's own ALU and limits and cost no machine steps.
pub fn run(
    machine: &mut Machine,
    rules: &[Rule],
    start: &str,
    log: &mut Vec<Selection>,
) -> Result<String, RunError> {
    let mut label = start.to_string();
    loop {
        let mut hits = Vec::new();
        for (i, r) in rules.iter().enumerate() {
            if r.label == label {
                let (ok, reads) = evaluate(machine, i, r)?;
                if ok {
                    hits.push((i, reads));
                }
            }
        }
        let (i, reads) = match hits.len() {
            0 => return Err(RunError::NoRule { label }),
            1 => hits.pop().expect("one hit"),
            _ => {
                return Err(RunError::Ambiguous {
                    label,
                    rules: hits.into_iter().map(|(i, _)| i).collect(),
                })
            }
        };
        let rule = &rules[i];
        log.push(Selection {
            step: machine.steps_used(),
            label: label.clone(),
            rule: i,
            reads,
        });
        machine.step(&rule.instr).map_err(RunError::Step)?;
        label = rule.next.clone();
        if machine.halted() {
            return Ok(label);
        }
    }
}

/// What a run produced: its rule selections, machine trace and result.
#[derive(Clone, Copy, Debug)]
pub struct Recorded<'a> {
    pub log: &'a [Selection],
    pub trace: &'a [StepRecord],
    pub result: &'a Result<String, RunError>,
}

/// Checks a recorded run: re-executes `rules` from `initial` under `alu` and `budget`, and
/// requires the same rule selections (labels, rules, values read), the same machine trace, and
/// the same result. Detects any rule set that would choose a different rule, read different
/// registers or values, or produce different instructions on this run, and any forged selection.
/// Two rule sets that make identical choices and reads on this run cannot be told apart by it
/// (inherent to checking by re-execution).
pub fn verify_run(
    initial: Store,
    alu: qlm_alu::Alu,
    budget: Budget,
    rules: &[Rule],
    start: &str,
    recorded: &Recorded,
) -> Result<(), String> {
    let Recorded { log, trace, result } = *recorded;
    let mut m = Machine::new(initial, alu, budget);
    let mut again = Vec::new();
    let r = run(&mut m, rules, start, &mut again);
    if again != log {
        let i = again
            .iter()
            .zip(log)
            .position(|(a, b)| a != b)
            .unwrap_or(again.len().min(log.len()));
        return Err(format!("rule selection {i} differs"));
    }
    if m.trace() != trace {
        return Err("machine trace differs".to_string());
    }
    if r != *result {
        return Err(format!("result differs: {r:?} vs {result:?}"));
    }
    Ok(())
}
