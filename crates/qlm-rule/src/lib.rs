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
//! - a comparison the ALU cannot evaluate (for example an unknown operand): [`RunError::Test`].
//!
//! Then the instruction runs through the `qlm-step` machine (atomic, budgeted, traced) and the label
//! moves on. Execution ends at `HALT`, at the first error, or when the machine's step budget is
//! spent. Comparisons cost no machine steps.
//!
//! # Text form
//! One rule per line: `IF <label> [<a> <rel> <b>]... THEN <instruction> GOTO <label>`. Labels are
//! non-empty and contain no spaces or brackets. Blank lines and lines starting with `--` are
//! ignored.

use std::fmt;

use qlm_alu::{AluOp, Value};
use qlm_step::{parse_instr, Instr, Machine, Operand, StepError};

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

fn label_ok(s: &str) -> bool {
    !s.is_empty() && !s.contains([' ', '[', ']'])
}

fn parse_operand(s: &str) -> Option<Operand> {
    // reuse the instruction parser's operand syntax via a one-operand instruction
    match parse_instr(&format!("WRITE r0 {s}")).ok()? {
        Instr::Write { src, .. } => Some(src),
        _ => None,
    }
}

/// Parses one rule line.
pub fn parse_rule(line: &str) -> Option<Rule> {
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
            a: parse_operand(a)?,
            rel,
            b: parse_operand(b)?,
        });
        t = after.strip_prefix(' ').unwrap_or(after);
        if !after.is_empty() && !after.starts_with(' ') {
            return None;
        }
    }
    let rule = Rule {
        label: label.to_string(),
        tests,
        instr: parse_instr(instr).ok()?,
        next: next.to_string(),
    };
    (label_ok(&rule.label) && label_ok(&rule.next) && rule.to_string() == line).then_some(rule)
}

/// Parses a rule file.
pub fn parse_rules(text: &str) -> Result<Vec<Rule>, ParseError> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty() && !l.starts_with("--"))
        .map(|(i, l)| {
            parse_rule(l).ok_or(ParseError {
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
    /// A comparison could not be evaluated.
    Test {
        label: String,
        error: qlm_alu::AluError,
    },
    /// The instruction failed (including a spent budget).
    Step(StepError),
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RunError::NoRule { label } => write!(f, "no rule matches at {label}"),
            RunError::Ambiguous { label, rules } => {
                write!(f, "rules {rules:?} all match at {label}")
            }
            RunError::Test { label, error } => write!(f, "at {label}: {error}"),
            RunError::Step(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for RunError {}

fn value(m: &Machine, o: &Operand) -> Result<Value, qlm_store::StoreError> {
    match o {
        Operand::Lit(v) => Ok(v.clone()),
        Operand::Reg(r) => m.store().reg(*r).cloned(),
    }
}

fn matches(m: &Machine, alu: &qlm_alu::Alu, rule: &Rule) -> Result<bool, RunError> {
    for t in &rule.tests {
        let (a, b) = match (value(m, &t.a), value(m, &t.b)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => return Err(RunError::Step(StepError::Store(e))),
        };
        match alu.apply(t.rel.op(), &[a, b]) {
            Ok(Value::Bool(true)) => {}
            Ok(_) => return Ok(false),
            Err(error) => {
                return Err(RunError::Test {
                    label: rule.label.clone(),
                    error,
                })
            }
        }
    }
    Ok(true)
}

/// Runs `rules` on `machine` from control label `start` until `HALT` or an error. Returns the
/// final label.
pub fn run(
    machine: &mut Machine,
    alu: &qlm_alu::Alu,
    rules: &[Rule],
    start: &str,
) -> Result<String, RunError> {
    let mut label = start.to_string();
    loop {
        let mut hits = Vec::new();
        for (i, r) in rules.iter().enumerate() {
            if r.label == label && matches(machine, alu, r)? {
                hits.push(i);
            }
        }
        let rule = match hits.as_slice() {
            [] => return Err(RunError::NoRule { label }),
            [i] => &rules[*i],
            _ => return Err(RunError::Ambiguous { label, rules: hits }),
        };
        machine.step(&rule.instr).map_err(RunError::Step)?;
        label = rule.next.clone();
        if machine.halted() {
            return Ok(label);
        }
    }
}
