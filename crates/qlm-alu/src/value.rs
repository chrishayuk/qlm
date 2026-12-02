//! Typed exact values.

use std::cmp::Ordering;
use std::fmt;

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

/// Identity of a node in graph memory. Opaque to the ALU: references can only be compared for
/// identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub u64);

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
    pub fn numeric_cmp(&self, other: &Value) -> Option<Ordering> {
        match (self, other) {
            (Value::Int(a), Value::Int(b)) => Some(a.cmp(b)),
            _ => Some(self.as_rational()?.cmp(&other.as_rational()?)),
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
    fn display() {
        assert_eq!(Value::Ref(NodeId(7)).to_string(), "@7");
        assert_eq!(Value::Unknown(SymbolId(3)).to_string(), "?3");
        assert_eq!(Value::Bool(false).to_string(), "false");
    }
}
