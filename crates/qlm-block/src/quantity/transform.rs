//! The transformations a derivation applies: a supplied ALU operation or an acquired capability.
//!
//! A capability is a model-graph object, a promoted library operation identified by its content
//! hash ([`qlm_program::capability::Id`]), executed exactly by [`qlm_program::exec`] under the bounds
//! the caller states. It is applied only to arguments in its declared domain (where it was acquired
//! and checked); outside it the application is refused, never guessed. A capability whose execution
//! fails, or exceeds its work bound, gives no derivation.

use qlm_alu::{Alu, AluOp, Value};
use qlm_program::capability::Id;
use qlm_program::exec::{call_one, Work};
use qlm_program::graph::Operation;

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

/// A capability offered to derivations, with every bound stated by the caller.
#[derive(Clone, Debug, PartialEq)]
pub struct CapabilityOp {
    pub id: Id,
    pub name: String,
    /// The operation (two inputs, one output), as the library returns it for `id`.
    pub op: Operation,
    pub domain: Domain,
    /// Steps one application may use (nested calls included).
    pub work: u64,
    /// Store bits of the callee.
    pub store_bits: u64,
}

impl CapabilityOp {
    pub fn check(&self) -> Result<(), String> {
        if self.op.inputs.len() != 2 || self.op.outputs.len() != 1 {
            return Err(format!(
                "capability {} is not binary with one output",
                self.name
            ));
        }
        if !self.op.is_valid() {
            return Err(format!("capability {} is not a valid operation", self.name));
        }
        Ok(())
    }

    /// op(a, b), or None outside the domain or when execution fails or runs out of work. The
    /// second value is true when the failure was a bound (work), as the ALU's resource refusals.
    pub fn apply(&self, a: &Value, b: &Value, alu: &Alu) -> (Option<Value>, bool) {
        if !self.domain.admits(a) || !self.domain.admits(b) {
            return (None, false);
        }
        let mut w = Work::new(self.work);
        match call_one(
            &self.op,
            &[a.clone(), b.clone()],
            alu,
            self.store_bits,
            None,
            &mut w,
        ) {
            Ok(v) => (Some(v), false),
            Err(_) => (None, w.used >= self.work),
        }
    }

    pub fn transform(&self) -> Transform {
        Transform::Capability {
            id: self.id,
            name: self.name.clone(),
        }
    }
}
