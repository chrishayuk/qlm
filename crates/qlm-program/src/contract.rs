//! Execution contracts for acquired programs, version 1: where a program may be run.
//!
//! A program runs on any arguments of the right number, right or not. A [`Contract`] states, for ONE program
//! (by content id, never changed by the contract), the box of integer arguments it has been qualified on, the
//! types of its results, the limits a call with everything nested in it runs under, and, for a program that
//! calls others, which contract each called program is held to. It is data: nothing here knows what any
//! program computes, and nothing is inferred from a program (no side is unbounded and there is no default).
//!
//! # Identity
//! A [`ContractId`] is the SHA-256 of the contract's canonical form ([`Contract::canonical`]), which holds
//! exactly what an executor enforces. One program may have several contracts, each with its own id; a wider
//! box is another contract. Evidence that a contract holds is a separate record naming the contract id, and is
//! not part of this module: more testing changes no contract id.
//!
//! # Canonical form
//! JSON, keys sorted by code point, no spaces, every field always written, **every integer a decimal string**
//! (bounds have no size limit, and many JSON readers round above 2^53): no `+`, no leading zeros, no `-0`.
//! A record with an unknown field, a missing field or an unknown `format` is refused ([`json`]). Limits are
//! at most 2^64 - 1 (the executor counts steps and bits in 64 bits): a larger one is refused, never clamped.
//!
//! # What is checked here, and what is not
//! - [`Contract::check`]: the contract is for this operation (its id), declares its numbers of arguments and
//!   results, and its `calls` name exactly the programs the operation calls. A program that reads its caller's
//!   memory is refused: version 1 cannot bound what it reads.
//! - [`Contracts::closed`]: the same for everything nested, each called program against the contract its
//!   caller names (never "whichever accepts"), every named contract present and for the named program.
//!   Contracts cannot form a cycle: an id is a digest of the ids it names.
//! - [`Contract::admit`]: the arguments of one call, BEFORE its first step: their number, that each is an
//!   integer, and that each lies inside its bounds.
//! - [`outcome`]: what a call gave, with the kinds of refusal told apart.
//!
//! Enforcing a contract at every call of an execution (nested calls, limits in force, remembered results) is
//! the executor's part and is not in this module.

use crate::capability::{id, CapabilityError, Id};
use crate::graph::{Memory, Operation, MAX_DEPTH};
use qlm_alu::{BigInt, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt;

pub mod json;
pub mod outcome;

pub use outcome::{Limit, Malformed, Outcome};

/// The version of the record. An unknown version is refused.
pub const FORMAT: &str = "execution-contract/1";

/// The identity of a contract: SHA-256 of its canonical form. Not a program's identity ([`Id`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ContractId([u8; 32]);

impl ContractId {
    pub fn bytes(self) -> [u8; 32] {
        self.0
    }
}

impl fmt::Display for ContractId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

impl fmt::Debug for ContractId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl std::str::FromStr for ContractId {
    type Err = ContractError;
    fn from_str(s: &str) -> Result<ContractId, ContractError> {
        // the same text form as a program id: 64 lower-case hexadecimal digits
        (s.parse::<Id>().map(|i| ContractId(i.bytes())))
            .map_err(|_| ContractError::BadId(s.to_string()))
    }
}

/// The type of an argument or a result. Version 1 has one. A truth value is an integer from 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Type {
    Integer,
}

impl Type {
    pub fn name(self) -> &'static str {
        match self {
            Type::Integer => "integer",
        }
    }

    pub fn from_name(s: &str) -> Option<Type> {
        (s == "integer").then_some(Type::Integer)
    }
}

/// One argument: its type and inclusive bounds, both required (`min <= max`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Input {
    pub kind: Type,
    pub min: BigInt,
    pub max: BigInt,
}

/// The limits a call runs under, everything nested in it included. `total_steps` is one budget shared by
/// every call of the computation ([`crate::exec::Work`]); the three bit limits bound single operations
/// (`result_bits`, `work_bits`) and one call's store (`store_bits`). A call's own step allowance is declared
/// by its program, not here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub total_steps: u64,
    pub result_bits: u64,
    pub work_bits: u64,
    pub store_bits: u64,
}

/// An execution contract (see the module documentation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contract {
    pub program: Id,
    pub inputs: Vec<Input>,
    pub outputs: Vec<Type>,
    pub limits: Limits,
    /// For each program this one calls, the contract it is held to. Empty if it calls none.
    pub calls: BTreeMap<Id, ContractId>,
}

/// Why a contract record, or a set of them, is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContractError {
    /// The record (or this part of it) is not the JSON it must be.
    Shape(String),
    /// A field the format does not have.
    UnknownField(String),
    /// A field the format requires.
    MissingField(String),
    /// A `format` other than [`FORMAT`].
    Format(String),
    /// Not a decimal integer in canonical text (`field` says where), or longer than the caller allows.
    Integer { field: String, text: String },
    /// A limit above 2^64 - 1.
    LimitTooLarge { field: String, text: String },
    /// Not 64 lower-case hexadecimal digits.
    BadId(String),
    /// A type the version does not have.
    Type(String),
    /// An argument whose `min` is above its `max`.
    EmptyRange { input: usize },
    /// The contract is for another program than the operation given.
    Program { contract: Id, operation: Id },
    /// The contract and the operation disagree on the number of arguments.
    Inputs { contract: usize, operation: usize },
    /// The contract and the operation disagree on the number of results.
    Outputs { contract: usize, operation: usize },
    /// `calls` does not name exactly the programs the operation calls.
    Calls { missing: Vec<Id>, extra: Vec<Id> },
    /// A contract that `calls` names is not in the set.
    Unresolved(ContractId),
    /// The program reads its caller's memory. Version 1 has no bounds on memory, so it can have no contract.
    ReadsMemory,
    /// Nesting deeper than a program's can be.
    TooDeep,
    /// The operation itself is refused.
    Operation(CapabilityError),
}

fn text(out: &mut String, s: &str) {
    // every string of a contract is ASCII without quotes or controls (ids, type names, decimal integers)
    debug_assert!(s
        .bytes()
        .all(|b| (0x20..0x7f).contains(&b) && b != b'"' && b != b'\\'));
    out.push('"');
    out.push_str(s);
    out.push('"');
}

fn pair(out: &mut String, key: &str, value: &str) {
    text(out, key);
    out.push(':');
    text(out, value);
}

impl Contract {
    /// The canonical form: the bytes whose digest is the contract's id.
    pub fn canonical(&self) -> String {
        let mut o = String::from("{\"calls\":{");
        for (i, (program, contract)) in self.calls.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            pair(&mut o, &program.to_string(), &contract.to_string());
        }
        o.push_str("},");
        pair(&mut o, "format", FORMAT);
        o.push_str(",\"inputs\":[");
        for (i, input) in self.inputs.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            o.push('{');
            pair(&mut o, "max", &input.max.to_string());
            o.push(',');
            pair(&mut o, "min", &input.min.to_string());
            o.push(',');
            pair(&mut o, "type", input.kind.name());
            o.push('}');
        }
        o.push_str("],\"limits\":{");
        let l = &self.limits;
        let limits = [
            ("result_bits", l.result_bits),
            ("store_bits", l.store_bits),
            ("total_steps", l.total_steps),
            ("work_bits", l.work_bits),
        ];
        for (i, (key, v)) in limits.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            pair(&mut o, key, &v.to_string());
        }
        o.push_str("},\"outputs\":[");
        for (i, t) in self.outputs.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            text(&mut o, t.name());
        }
        o.push_str("],");
        pair(&mut o, "program", &self.program.to_string());
        o.push('}');
        o
    }

    /// The contract's identity.
    pub fn id(&self) -> ContractId {
        ContractId(Sha256::digest(self.canonical().as_bytes()).into())
    }

    /// The record's own consistency: no argument with `min` above `max`.
    pub fn validate(&self) -> Result<(), ContractError> {
        match self.inputs.iter().position(|i| i.min > i.max) {
            Some(input) => Err(ContractError::EmptyRange { input }),
            None => Ok(()),
        }
    }

    /// That this is a contract for `op`: its identity, its numbers of arguments and results, and `calls`
    /// naming exactly the programs `op` calls. What `op` calls is not looked into ([`Contracts::closed`]).
    pub fn check(&self, op: &Operation) -> Result<(), ContractError> {
        self.validate()?;
        if op.memory != Memory::None {
            return Err(ContractError::ReadsMemory);
        }
        let operation = id(op).map_err(ContractError::Operation)?;
        if operation != self.program {
            return Err(ContractError::Program {
                contract: self.program,
                operation,
            });
        }
        if self.inputs.len() != op.inputs.len() {
            return Err(ContractError::Inputs {
                contract: self.inputs.len(),
                operation: op.inputs.len(),
            });
        }
        if self.outputs.len() != op.outputs.len() {
            return Err(ContractError::Outputs {
                contract: self.outputs.len(),
                operation: op.outputs.len(),
            });
        }
        let mut called = Vec::new();
        for o in &op.graph.operations {
            called.push(id(o).map_err(ContractError::Operation)?);
        }
        called.sort();
        called.dedup();
        let missing: Vec<Id> = (called.iter().copied())
            .filter(|c| !self.calls.contains_key(c))
            .collect();
        let extra: Vec<Id> = (self.calls.keys().copied())
            .filter(|c| called.binary_search(c).is_err())
            .collect();
        if missing.is_empty() && extra.is_empty() {
            Ok(())
        } else {
            Err(ContractError::Calls { missing, extra })
        }
    }

    /// Whether a call on `args` may start: [`Outcome::Malformed`] for the wrong number of arguments or an
    /// argument that is not an integer, [`Outcome::OutsideDomain`] for the first integer outside its bounds.
    /// Looks at nothing but the arguments, and is made before the first step. "Outside domain" says this
    /// contract does not cover the arguments, not that the operation has no answer on them.
    pub fn admit(&self, args: &[Value]) -> Result<(), Outcome> {
        if args.len() != self.inputs.len() {
            return Err(Outcome::Malformed(Malformed::Arity {
                expected: self.inputs.len(),
                given: args.len(),
            }));
        }
        // every argument's type before any bound: a malformed call is never reported as outside the domain
        if let Some(argument) = args.iter().position(|v| !matches!(v, Value::Int(_))) {
            return Err(Outcome::Malformed(Malformed::NotInteger { argument }));
        }
        for (argument, (v, input)) in args.iter().zip(&self.inputs).enumerate() {
            let Value::Int(i) = v else { continue };
            if *i < input.min || *i > input.max {
                return Err(Outcome::OutsideDomain { argument });
            }
        }
        Ok(())
    }
}

/// Contracts by identity.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Contracts {
    entries: BTreeMap<ContractId, Contract>,
}

impl Contracts {
    pub fn new() -> Contracts {
        Contracts::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Adds a contract (consistent in itself) and gives its identity. The same contract twice is one.
    pub fn insert(&mut self, contract: Contract) -> Result<ContractId, ContractError> {
        contract.validate()?;
        let id = contract.id();
        self.entries.insert(id, contract);
        Ok(id)
    }

    pub fn get(&self, id: ContractId) -> Option<&Contract> {
        self.entries.get(&id)
    }

    /// In order of identity.
    pub fn entries(&self) -> impl Iterator<Item = (ContractId, &Contract)> {
        self.entries.iter().map(|(id, c)| (*id, c))
    }

    /// That `contract` covers `op` and everything nested in it: `contract` is in the set and is a contract for
    /// `op` ([`Contract::check`]), and so, at every depth, is the contract each caller names for each program
    /// it calls.
    pub fn closed(&self, contract: ContractId, op: &Operation) -> Result<(), ContractError> {
        self.level(contract, op, MAX_DEPTH)
    }

    fn level(
        &self,
        contract: ContractId,
        op: &Operation,
        depth: usize,
    ) -> Result<(), ContractError> {
        if depth == 0 {
            return Err(ContractError::TooDeep);
        }
        let c = self
            .get(contract)
            .ok_or(ContractError::Unresolved(contract))?;
        c.check(op)?;
        for o in &op.graph.operations {
            let program = id(o).map_err(ContractError::Operation)?;
            // `check` has shown that `calls` names it
            let Some(inner) = c.calls.get(&program) else {
                return Err(ContractError::Calls {
                    missing: vec![program],
                    extra: Vec::new(),
                });
            };
            self.level(*inner, o, depth - 1)?;
        }
        Ok(())
    }
}
