//! The text of instructions and trace records, for people and for messages.

use std::fmt;

use crate::store::{Address, Location};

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
