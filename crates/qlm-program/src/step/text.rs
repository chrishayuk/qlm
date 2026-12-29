//! Canonical text forms of instructions, trace records and state snapshots.

use std::fmt;

use crate::store::{Address, Location, Reg, Store};
use qlm_alu::{AluOp, Value};

use super::{Instr, Operand, Site, StepRecord, Target};

impl fmt::Display for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Operand::Reg(r) => write!(f, "r{}", r.0),
            Operand::Lit(v) => write!(f, "#{v}"),
        }
    }
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Target::Reg(r) => write!(f, "r{}", r.0),
            Target::Mem(o) => write!(f, "[{o}]"),
        }
    }
}

impl fmt::Display for Instr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Instr::Read { dst, addr } => write!(f, "READ r{} {addr}", dst.0),
            Instr::Write { target, src } => write!(f, "WRITE {target} {src}"),
            Instr::Apply { op, dst, args } => {
                write!(f, "APPLY {op} r{}", dst.0)?;
                for a in args {
                    write!(f, " {a}")?;
                }
                Ok(())
            }
            Instr::Halt => write!(f, "HALT"),
        }
    }
}

fn site(s: &Site) -> String {
    match s {
        Site::Reg(r) => format!("r{}", r.0),
        Site::Mem(a) => addr(a),
    }
}

fn addr(a: &Address) -> String {
    match a {
        Address::Index(i) => format!("[{i}]"),
        Address::Node(n) => format!("[@{}]", n.0),
    }
}

impl fmt::Display for StepRecord {
    /// `index | instruction | reads | writes | ok-or-error`, one line.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let reads: Vec<String> = self
            .reads
            .iter()
            .map(|(s, v)| format!("{}={v}", site(s)))
            .collect();
        let writes: Vec<String> = self
            .writes
            .iter()
            .map(|w| match &w.to {
                Location::Reg(r) => format!("r{}:={}", r.0, w.value),
                Location::Mem(a) => format!("{}:={}", addr(a), w.value),
            })
            .collect();
        let status = match &self.error {
            None => "ok".to_string(),
            Some(e) => format!("error: {e}"),
        };
        write!(
            f,
            "{} | {} | {} | {} | {status}",
            self.index,
            self.instr,
            reads.join(" "),
            writes.join(" ")
        )
    }
}

/// Canonical text of a store's state: one line of registers (`r0=… r1=…`, with `!` after
/// read-only ones), then one line per written memory cell in address order.
pub fn snapshot(store: &Store) -> String {
    let regs: Vec<String> = store
        .register_values()
        .iter()
        .enumerate()
        .map(|(i, v)| {
            format!(
                "r{i}{}={v}",
                if store.is_read_only(Reg(i)).unwrap_or(false) {
                    "!"
                } else {
                    ""
                }
            )
        })
        .collect();
    let mut out = regs.join(" ");
    for (a, v) in store.memory() {
        out.push('\n');
        out.push_str(&format!("{}={v}", addr(a)));
    }
    out
}

/// An instruction that is not in canonical text form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError(pub String);

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "not an instruction in canonical text form: {:?}", self.0)
    }
}

impl std::error::Error for ParseError {}

fn reg(t: &str) -> Option<Reg> {
    let d = t.strip_prefix('r')?;
    (!d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) && (d == "0" || !d.starts_with('0')))
        .then(|| d.parse().ok().map(Reg))
        .flatten()
}

/// Limits on parsing untrusted text, supplied by the caller (no default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParseLimits {
    /// Longest literal value accepted, in characters; checked before any arithmetic.
    pub max_literal_chars: usize,
}

/// Parses one operand: `rN` or `#` followed by a canonical value.
pub fn parse_operand(t: &str, limits: ParseLimits) -> Option<Operand> {
    match t.strip_prefix('#') {
        Some(v) => Value::parse_bounded(v, limits.max_literal_chars)
            .ok()
            .map(Operand::Lit),
        None => reg(t).map(Operand::Reg),
    }
}

/// Parses the canonical text of one instruction (as produced by `Display`).
pub fn parse_instr(s: &str, limits: ParseLimits) -> Result<Instr, ParseError> {
    let operand = |t: &str| parse_operand(t, limits);
    let err = || ParseError(s.to_string());
    let toks: Vec<&str> = s.split(' ').collect();
    let instr = match toks.as_slice() {
        ["HALT"] => Instr::Halt,
        ["READ", d, a] => Instr::Read {
            dst: reg(d).ok_or_else(err)?,
            addr: operand(a).ok_or_else(err)?,
        },
        ["WRITE", t, v] => {
            let target = match t.strip_prefix('[').and_then(|x| x.strip_suffix(']')) {
                Some(inner) => Target::Mem(operand(inner).ok_or_else(err)?),
                None => Target::Reg(reg(t).ok_or_else(err)?),
            };
            Instr::Write {
                target,
                src: operand(v).ok_or_else(err)?,
            }
        }
        ["APPLY", op, d, args @ ..] => Instr::Apply {
            op: op.parse::<AluOp>().map_err(|_| err())?,
            dst: reg(d).ok_or_else(err)?,
            args: args
                .iter()
                .map(|a| operand(a).ok_or_else(err))
                .collect::<Result<_, _>>()?,
        },
        _ => return Err(err()),
    };
    // canonical: printing it back must give the same text
    if instr.to_string() != s {
        return Err(err());
    }
    Ok(instr)
}
