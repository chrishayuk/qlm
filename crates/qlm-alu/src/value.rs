//! Typed exact values.

use std::cmp::Ordering;
use std::fmt;

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

/// Identity of a node in graph memory. Opaque to the ALU: references can only be compared for
/// identity. It is the same identity as `qlm_wgraph::basics::NodeId` (a `usize` node index), converted
/// exactly by [`NodeId::from_index`] and [`NodeId::index`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub u64);

impl NodeId {
    /// From a graph node index.
    pub fn from_index(i: usize) -> NodeId {
        NodeId(i as u64)
    }

    /// The graph node index, if it fits in `usize` on this platform.
    pub fn index(self) -> Option<usize> {
        usize::try_from(self.0).ok()
    }
}

/// Identity of an unknown (a symbol whose value is not determined).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SymbolId(pub u64);

/// A rational that is in lowest terms, has a positive denominator, and is *not* an integer.
///
/// The field is private so that the canonical form is an invariant: two equal numbers always
/// have the same representation, so derived equality and hashing are numeric equality.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ratio(BigRational);

impl Ratio {
    /// The underlying rational.
    pub fn get(&self) -> &BigRational {
        &self.0
    }
}

/// A typed exact value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Value {
    /// An arbitrary-precision integer.
    Int(BigInt),
    /// A non-integral exact rational in canonical form (construct with [`Value::from_ratio`]).
    Rat(Ratio),
    /// A truth value.
    Bool(bool),
    /// A reference to a graph node.
    Ref(NodeId),
    /// An undetermined value.
    Unknown(SymbolId),
}

/// The kind of a value, used in type errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValueKind {
    Int,
    Rat,
    Bool,
    Ref,
    Unknown,
}

impl ValueKind {
    /// Every kind, in a fixed order (for exhaustive tests and tooling).
    pub const ALL: [ValueKind; 5] = [
        ValueKind::Int,
        ValueKind::Rat,
        ValueKind::Bool,
        ValueKind::Ref,
        ValueKind::Unknown,
    ];

    /// Whether values of this kind are numbers.
    pub fn is_numeric(self) -> bool {
        matches!(self, ValueKind::Int | ValueKind::Rat)
    }
}

impl fmt::Display for ValueKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ValueKind::Int => "integer",
            ValueKind::Rat => "rational",
            ValueKind::Bool => "boolean",
            ValueKind::Ref => "reference",
            ValueKind::Unknown => "unknown",
        })
    }
}

impl Value {
    /// An integer value.
    pub fn int(v: impl Into<BigInt>) -> Value {
        Value::Int(v.into())
    }

    /// The exact value `numer / denom`, in canonical form: an integer if it is integral, else a
    /// reduced [`Ratio`]. Returns `None` if `denom` is zero.
    pub fn ratio(numer: impl Into<BigInt>, denom: impl Into<BigInt>) -> Option<Value> {
        let d = denom.into();
        if d.is_zero() {
            return None;
        }
        Some(Value::from_ratio(BigRational::new(numer.into(), d)))
    }

    /// Canonical form of a rational (it is reduced by `num-rational`; integral values become
    /// [`Value::Int`]).
    pub fn from_ratio(r: BigRational) -> Value {
        if r.denom().is_one() {
            Value::Int(r.numer().clone())
        } else {
            debug_assert!(r.denom().is_positive());
            debug_assert!(r.numer().gcd(r.denom()).is_one());
            Value::Rat(Ratio(r))
        }
    }

    /// The kind of this value.
    pub fn kind(&self) -> ValueKind {
        match self {
            Value::Int(_) => ValueKind::Int,
            Value::Rat(_) => ValueKind::Rat,
            Value::Bool(_) => ValueKind::Bool,
            Value::Ref(_) => ValueKind::Ref,
            Value::Unknown(_) => ValueKind::Unknown,
        }
    }

    /// This value as a rational, if it is a number.
    pub fn as_rational(&self) -> Option<BigRational> {
        match self {
            Value::Int(i) => Some(BigRational::from_integer(i.clone())),
            Value::Rat(r) => Some(r.0.clone()),
            _ => None,
        }
    }

    /// Numeric order of two numbers; `None` unless both are numbers.
    ///
    /// Rationals are compared by cross-multiplication (`a/b` against `c/d` as `a*d` against
    /// `c*b`, denominators positive), one bounded multiplication each, never by the recursive
    /// continued-fraction comparison of `num-rational`, whose depth and memory grow with operand
    /// size.
    pub fn numeric_cmp(&self, other: &Value) -> Option<Ordering> {
        let parts = |v: &Value| -> Option<(BigInt, BigInt)> {
            match v {
                Value::Int(i) => Some((i.clone(), BigInt::one())),
                Value::Rat(r) => Some((r.0.numer().clone(), r.0.denom().clone())),
                _ => None,
            }
        };
        match (self, other) {
            (Value::Int(a), Value::Int(b)) => Some(a.cmp(b)),
            _ => {
                let ((a, b), (c, d)) = (parts(self)?, parts(other)?);
                Some((a * &d).cmp(&(c * &b)))
            }
        }
    }

    /// The largest bit length among this value's integer components (0 for non-numbers).
    pub fn bits(&self) -> u64 {
        match self {
            Value::Int(i) => i.bits(),
            Value::Rat(r) => r.0.numer().bits().max(r.0.denom().bits()),
            _ => 0,
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Int(i) => write!(f, "{i}"),
            Value::Rat(r) => write!(f, "{}/{}", r.0.numer(), r.0.denom()),
            Value::Bool(b) => write!(f, "{b}"),
            Value::Ref(n) => write!(f, "@{}", n.0),
            Value::Unknown(s) => write!(f, "?{}", s.0),
        }
    }
}

/// A string that is not a value in canonical text form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseValueError(pub String);

impl fmt::Display for ParseValueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "not a value in canonical text form: {:?}", self.0)
    }
}

impl std::error::Error for ParseValueError {}

impl Value {
    /// Parses canonical text like `FromStr`, but refuses text longer than `max_chars` before doing
    /// any arithmetic (decimal conversion and reduction cost grow faster than linearly with
    /// length). Use this for any text not produced by a trusted writer.
    pub fn parse_bounded(s: &str, max_chars: usize) -> Result<Value, ParseValueError> {
        if s.len() > max_chars {
            return Err(ParseValueError(format!(
                "{} characters, limit {max_chars}",
                s.len()
            )));
        }
        s.parse()
    }
}

impl std::str::FromStr for Value {
    type Err = ParseValueError;

    /// Parses exactly the canonical form produced by `Display`. Unbounded: see
    /// [`Value::parse_bounded`] for untrusted text. Non-canonical spellings (`4/2`,
    /// `2/-3`, `+1`, `01`, spaces) are rejected, so a stored value has one spelling.
    fn from_str(s: &str) -> Result<Value, ParseValueError> {
        let err = || ParseValueError(s.to_string());
        let int = |t: &str| -> Option<BigInt> {
            let digits = t.strip_prefix('-').unwrap_or(t);
            let canonical = !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
                && (digits == "0" || !digits.starts_with('0'))
                && t != "-0";
            if canonical {
                t.parse().ok()
            } else {
                None
            }
        };
        let id = |t: &str| -> Option<u64> {
            (!t.is_empty()
                && t.bytes().all(|b| b.is_ascii_digit())
                && (t == "0" || !t.starts_with('0')))
            .then(|| t.parse().ok())
            .flatten()
        };
        let v = match s {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ if s.starts_with('@') => Value::Ref(NodeId(id(&s[1..]).ok_or_else(err)?)),
            _ if s.starts_with('?') => Value::Unknown(SymbolId(id(&s[1..]).ok_or_else(err)?)),
            _ => match s.split_once('/') {
                Some((n, d)) => {
                    let (n, d) = (int(n).ok_or_else(err)?, int(d).ok_or_else(err)?);
                    if !d.is_positive() {
                        return Err(err());
                    }
                    let v = Value::from_ratio(BigRational::new(n.clone(), d.clone()));
                    // canonical only if already in lowest terms and not integral
                    match &v {
                        Value::Rat(r) if r.0.numer() == &n && r.0.denom() == &d => v,
                        _ => return Err(err()),
                    }
                }
                None => Value::Int(int(s).ok_or_else(err)?),
            },
        };
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ratio_is_canonical() {
        assert_eq!(Value::ratio(6, 3), Some(Value::int(2)));
        assert_eq!(Value::ratio(-6, 4), Value::ratio(3, -2));
        assert_eq!(Value::ratio(0, -5), Some(Value::int(0)));
        assert_eq!(Value::ratio(1, 0), None);
        let v = Value::ratio(4, -6).unwrap();
        assert_eq!(v.to_string(), "-2/3");
        assert_eq!(v.kind(), ValueKind::Rat);
    }

    #[test]
    fn numeric_cmp_mixes_kinds_and_rejects_non_numbers() {
        assert_eq!(
            Value::int(1).numeric_cmp(&Value::ratio(3, 2).unwrap()),
            Some(Ordering::Less)
        );
        assert_eq!(
            Value::ratio(4, 2).unwrap().numeric_cmp(&Value::int(2)),
            Some(Ordering::Equal)
        );
        assert_eq!(Value::Bool(true).numeric_cmp(&Value::int(1)), None);
        assert_eq!(
            Value::Ref(NodeId(1)).numeric_cmp(&Value::Ref(NodeId(1))),
            None
        );
    }

    #[test]
    fn text_form_round_trips_and_rejects_non_canonical() {
        for v in [
            Value::int(0),
            Value::int(-12),
            Value::ratio(-7, 3).unwrap(),
            Value::Bool(true),
            Value::Bool(false),
            Value::Ref(NodeId(5)),
            Value::Unknown(SymbolId(0)),
            Value::Int(BigInt::from(10u8).pow(50)),
        ] {
            assert_eq!(v.to_string().parse::<Value>(), Ok(v.clone()), "{v}");
        }
        for bad in [
            "4/2", "2/-3", "6/4", "+1", "01", "-0", " 1", "1 ", "", "@", "?x", "@01", "1/0", "0/5",
            "True",
        ] {
            assert!(bad.parse::<Value>().is_err(), "{bad:?} should be rejected");
        }
    }

    #[test]
    fn node_ids_convert_exactly_to_graph_indices() {
        assert_eq!(NodeId::from_index(42).index(), Some(42));
        assert_eq!(NodeId::from_index(usize::MAX).index(), Some(usize::MAX));
    }

    #[test]
    fn display() {
        assert_eq!(Value::Ref(NodeId(7)).to_string(), "@7");
        assert_eq!(Value::Unknown(SymbolId(3)).to_string(), "?3");
        assert_eq!(Value::Bool(false).to_string(), "false");
    }
}
