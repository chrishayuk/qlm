//! The transformations a derivation applies: a supplied ALU operation or an acquired capability.
//!
//! A capability is a model-graph object, a promoted library operation identified by its content
//! hash ([`qlm_program::capability::Id`]), executed exactly by `qlm_program::exec` under the bounds
//! the caller states: an [`crate::invoke::Invocable`], applied only inside its declared [`Domain`]. A
//! capability whose execution fails, or exceeds its work bound, gives no derivation.

use qlm_alu::{AluOp, Value};
use qlm_program::capability::Id;

/// One transformation of two values.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Transform {
    Alu(AluOp),
    /// An acquired capability, by identity (the name is for reading traces).
    Capability {
        id: Id,
        name: String,
    },
}

impl Transform {
    /// The ALU operation name, or the capability's name.
    pub fn name(&self) -> String {
        match self {
            Transform::Alu(op) => op.name().to_string(),
            Transform::Capability { name, .. } => name.clone(),
        }
    }

    /// The ALU operation, if this is one.
    pub fn alu(&self) -> Option<AluOp> {
        match self {
            Transform::Alu(op) => Some(*op),
            Transform::Capability { .. } => None,
        }
    }
}

/// Where a capability may be applied (its acquisition domain).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    /// Integers at or above zero.
    NonNegativeIntegers,
    /// Any value the program accepts.
    Any,
}

impl Domain {
    /// Every domain, in a fixed order.
    pub const ALL: [Domain; 2] = [Domain::NonNegativeIntegers, Domain::Any];

    /// The domain's name (its text in configurations): `non_negative_integers`, `any`.
    pub fn name(self) -> &'static str {
        match self {
            Domain::NonNegativeIntegers => "non_negative_integers",
            Domain::Any => "any",
        }
    }

    /// The domain named `s` (`None`: no such domain).
    pub fn from_name(s: &str) -> Option<Domain> {
        Domain::ALL.into_iter().find(|d| d.name() == s)
    }

    /// Whether `v` is in the domain.
    pub fn admits(self, v: &Value) -> bool {
        match self {
            Domain::Any => true,
            Domain::NonNegativeIntegers => {
                matches!(v, Value::Int(i) if !num_traits::Signed::is_negative(i))
            }
        }
    }
}
