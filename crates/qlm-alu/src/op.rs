//! The instruction set: primitive operations only.

use std::fmt;
use std::str::FromStr;

/// A primitive ALU operation. This is the whole set; composite behaviour is acquired, not added
/// here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AluOp {
    /// Numeric sum.
    Add,
    /// Numeric difference.
    Sub,
    /// Numeric product.
    Mul,
    /// Exact numeric quotient (a rational in general).
    Div,
    /// Euclidean integer quotient: `q` with `a = b*q + r`, `0 <= r < |b|`.
    Quot,
    /// Euclidean integer remainder `r` (same identity as [`AluOp::Quot`]).
    Mod,
    /// Numeric negation.
    Neg,
    /// Equality of two values of the same kind.
    Eq,
    /// Numeric less-than.
    Lt,
    /// Numeric greater-than.
    Gt,
    /// Boolean conjunction.
    And,
    /// Boolean disjunction.
    Or,
    /// Boolean negation.
    Not,
}

impl AluOp {
    /// Every operation, in a fixed order.
    pub const ALL: [AluOp; 13] = [
        AluOp::Add,
        AluOp::Sub,
        AluOp::Mul,
        AluOp::Div,
        AluOp::Quot,
        AluOp::Mod,
        AluOp::Neg,
        AluOp::Eq,
        AluOp::Lt,
        AluOp::Gt,
        AluOp::And,
        AluOp::Or,
        AluOp::Not,
    ];

    /// Number of operands.
    pub fn arity(self) -> usize {
        match self {
            AluOp::Neg | AluOp::Not => 1,
            _ => 2,
        }
    }

    /// The operation's name, as written in rule files and traces.
    pub fn name(self) -> &'static str {
        match self {
            AluOp::Add => "ADD",
            AluOp::Sub => "SUB",
            AluOp::Mul => "MUL",
            AluOp::Div => "DIV",
            AluOp::Quot => "QUOT",
            AluOp::Mod => "MOD",
            AluOp::Neg => "NEG",
            AluOp::Eq => "EQ",
            AluOp::Lt => "LT",
            AluOp::Gt => "GT",
            AluOp::And => "AND",
            AluOp::Or => "OR",
            AluOp::Not => "NOT",
        }
    }
}

impl fmt::Display for AluOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// An unrecognised operation name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseOpError(pub String);

impl fmt::Display for ParseOpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown ALU operation {:?}", self.0)
    }
}

impl std::error::Error for ParseOpError {}

impl FromStr for AluOp {
    type Err = ParseOpError;

    /// Parses the name produced by [`AluOp::name`] (exact, case-sensitive).
    fn from_str(s: &str) -> Result<AluOp, ParseOpError> {
        AluOp::ALL
            .iter()
            .copied()
            .find(|op| op.name() == s)
            .ok_or_else(|| ParseOpError(s.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip_and_are_distinct() {
        let mut seen = std::collections::HashSet::new();
        for op in AluOp::ALL {
            assert_eq!(op.name().parse::<AluOp>(), Ok(op));
            assert!(seen.insert(op.name()));
        }
        assert!("add".parse::<AluOp>().is_err());
        assert!("FACTORIAL".parse::<AluOp>().is_err());
    }
}
