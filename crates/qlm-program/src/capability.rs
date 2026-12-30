//! Content-addressed identity of operations, and libraries of them that merge without loss.
//!
//! **Identity is structural.** An operation's [`Id`] is the SHA-256 of its canonical form: its program,
//! interface, constants, step allowance, access to memory, the ids of the operations it calls, and the
//! version of the execution semantics ([`SEMANTICS`]). Same id: the same program. That two different
//! programs compute the same function is another claim, and nothing here makes it.
//!
//! **Canonical form** ([`canonical`]) normalises program structure:
//! - nodes are numbered in the order execution can first reach them; unreachable nodes are dropped;
//! - data registers are numbered: arguments first, in order, then by first mention; data registers
//!   never mentioned are dropped. A constant register is known by its VALUE, so the order of the
//!   constants, duplicates and unused ones do not matter;
//! - operations never called are dropped and the rest numbered by first call;
//! - a comparison of two constant registers holding the same number takes its `=` cell: it is written
//!   as `Always`. A comparison of a data register with itself is kept (it fails on a value that is not
//!   a number). The form is a fixed point: `canonical(canonical(op)) == canonical(op)`.
//!   (One exception to "same failures" below: an ALU whose work limit is smaller than such a
//!   constant's size refuses the original comparison.)
//!
//! Operand order, instruction choice and the order of nodes' work are kept: they are the program.
//!
//! **Several outputs, windows.** Output registers are numbered after the arguments, in declared
//! order, and that order is part of the identity (the same program with its outputs exchanged is
//! another operation). A call's window registers are renamed like any register it reads. These
//! enter the hashed bytes only where they are used (see `capability/bytes.rs`), so an operation
//! with one output whose calls have no window keeps the id it had under [`SEMANTICS`].
//!
//! A [`Library`] executes the canonical operation. A raw caller may have a larger
//! frame or incur comparison costs elided by canonicalisation. Resource-sensitive
//! reuse also requires the concrete [`execution_id`] at every call depth.

mod bytes;
mod form;
pub mod json;

use crate::graph::{
    Action, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound, MAX_DEPTH,
};
use crate::step::{Instr, Operand, Target};
use crate::store::Reg;
use form::skeleton;
use qlm_alu::Value;
use std::collections::BTreeMap;
use std::fmt;

/// The version of what executing a graph means (instructions, comparison cells, steps, allowances). Part
/// of every id: a change of meaning changes every identity.
pub const SEMANTICS: &str = "qlm-program/1";

/// The identity of an operation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Id([u8; 32]);

/// Identity of a promotion record, bound to the program it verifies.
/// Pass the record without its own record_id field.
pub fn provenance_id(id: Id, record: &serde_json::Value) -> Id {
    let mut h = crate::template::ContentHasher::new("qlm-program/promotion/1");
    h.id(id);
    let mut canonical = record.clone();
    canonical.sort_all_objects();
    h.text(&canonical.to_string());
    h.finish()
}

impl Id {
    /// The identity's bytes (SHA-256 of the canonical form).
    pub fn bytes(self) -> [u8; 32] {
        self.0
    }

    /// An identity from a digest computed elsewhere in this crate (a template's, [`crate::template`]).
    pub(crate) fn from_digest(bytes: [u8; 32]) -> Id {
        Id(bytes)
    }

    /// An identity from its bytes ([`Id::bytes`]'s inverse): a content id that model data computes itself (a fitted
    /// capability address table's SHA-256), carried typed. As [`std::str::FromStr`], it does not check that the
    /// bytes name anything.
    pub fn from_bytes(bytes: [u8; 32]) -> Id {
        Id(bytes)
    }
}

impl fmt::Display for Id {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

impl fmt::Debug for Id {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl std::str::FromStr for Id {
    type Err = CapabilityError;
    fn from_str(s: &str) -> Result<Id, CapabilityError> {
        let bad = || CapabilityError::BadId(s.to_string());
        if s.len() != 64 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(bad());
        }
        let mut id = [0; 32];
        for (i, b) in id.iter_mut().enumerate() {
            *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|_| bad())?;
        }
        Ok(Id(id))
    }
}

/// Why an operation or a library is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CapabilityError {
    /// The operation is not well formed ([`Operation::is_valid`]).
    Invalid,
    /// Not the text of an id.
    BadId(String),
    /// An id that no entry of the library has.
    Unresolved(Id),
    /// An entry whose content does not have the id it is stored under.
    Mismatch { stored: Id, actual: Id },
    /// Dependencies deeper than operations may nest.
    TooDeep(Id),
    /// An entry's program calls a dependency it does not list, or lists one it does not call.
    Dependencies(Id),
}

/// An operation as stored: its program without the operations it calls, which are named by id (a call
/// of operation `j` is a call of `dependencies[j]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capability {
    pub nodes: Vec<GraphNode>,
    pub dependencies: Vec<Id>,
    pub data: usize,
    pub constants: Vec<Value>,
    pub inputs: Vec<Reg>,
    pub outputs: Vec<Reg>,
    pub steps: StepBound,
    pub memory: Memory,
}

impl Capability {
    fn operation(&self, operations: Vec<Operation>) -> Operation {
        Operation {
            graph: ProgramGraph {
                nodes: self.nodes.clone(),
                operations,
            },
            data: self.data,
            constants: self.constants.clone(),
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
            steps: self.steps,
            memory: self.memory,
        }
    }
}

/// The identity of `op`.
pub fn id(op: &Operation) -> Result<Id, CapabilityError> {
    Library::new().insert(op)
}

/// Identity of the exact executable representation, including physical frame
/// layout and nested operations. For an already canonical operation it equals
/// [`id`]. Use the canonical id for model references and this additional check
/// for execution reuse. This does not change the stored capability format.
pub fn execution_id(op: &Operation) -> Result<Id, CapabilityError> {
    if !op.is_valid() {
        return Err(CapabilityError::Invalid);
    }
    Ok(bytes::raw(op))
}

/// The canonical form of `op`, its dependencies included.
pub fn canonical(op: &Operation) -> Result<Operation, CapabilityError> {
    let mut l = Library::new();
    let id = l.insert(op)?;
    l.get(id)
}

/// Operations by identity, each stored once, closed under dependency.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Library {
    entries: BTreeMap<Id, Capability>,
}

impl Library {
    pub fn new() -> Library {
        Library::default()
    }

    /// The number of distinct operations (dependencies included).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The entries, in order of id.
    pub fn entries(&self) -> impl Iterator<Item = (Id, &Capability)> {
        self.entries.iter().map(|(i, c)| (*i, c))
    }

    /// Adds `op` and everything it depends on; its identity.
    pub fn insert(&mut self, op: &Operation) -> Result<Id, CapabilityError> {
        if !op.is_valid() {
            return Err(CapabilityError::Invalid);
        }
        Ok(self.add(op))
    }

    fn add(&mut self, op: &Operation) -> Id {
        let (mut c, callees) = skeleton(op);
        let ids: Vec<Id> = callees.into_iter().map(|o| self.add(o)).collect();
        // callees that are the same operation become one dependency
        let mut kept: Vec<Id> = Vec::new();
        let map: Vec<usize> = (ids.iter())
            .map(|i| match kept.iter().position(|k| k == i) {
                Some(p) => p,
                None => {
                    kept.push(*i);
                    kept.len() - 1
                }
            })
            .collect();
        for n in &mut c.nodes {
            if let Action::Call(call) = &mut n.action {
                call.operation = map[call.operation];
            }
        }
        c.dependencies = kept;
        let id = c.id();
        self.entries.insert(id, c);
        id
    }

    /// The operation `id` names, with everything it depends on.
    pub fn get(&self, id: Id) -> Result<Operation, CapabilityError> {
        self.expand(id, MAX_DEPTH)
    }

    fn expand(&self, id: Id, depth: usize) -> Result<Operation, CapabilityError> {
        if depth == 0 {
            return Err(CapabilityError::TooDeep(id));
        }
        let c = (self.entries.get(&id)).ok_or(CapabilityError::Unresolved(id))?;
        let operations = (c.dependencies.iter())
            .map(|d| self.expand(*d, depth - 1))
            .collect::<Result<_, _>>()?;
        Ok(c.operation(operations))
    }

    /// Adds everything in `other`: nothing is renamed or rewritten, and an operation both have is one.
    /// Both are checked first; on an error nothing is added.
    pub fn merge(&mut self, other: &Library) -> Result<(), CapabilityError> {
        self.validate()?;
        other.validate()?;
        for (id, c) in &other.entries {
            self.entries.entry(*id).or_insert_with(|| c.clone());
        }
        Ok(())
    }

    /// A library read from elsewhere: refused unless every entry is canonical, has the id it is stored
    /// under, and finds everything it depends on.
    pub fn from_entries(
        entries: impl IntoIterator<Item = (Id, Capability)>,
    ) -> Result<Library, CapabilityError> {
        let l = Library {
            entries: entries.into_iter().collect(),
        };
        l.validate()?;
        Ok(l)
    }

    /// Checks every entry (see [`Library::from_entries`]).
    pub fn validate(&self) -> Result<(), CapabilityError> {
        for (stored, c) in &self.entries {
            let actual = c.id();
            if actual != *stored {
                return Err(CapabilityError::Mismatch {
                    stored: *stored,
                    actual,
                });
            }
            for d in &c.dependencies {
                if !self.entries.contains_key(d) {
                    return Err(CapabilityError::Unresolved(*d));
                }
            }
        }
        let mut levels = BTreeMap::new();
        for (id, c) in &self.entries {
            self.level(*id, &mut levels, MAX_DEPTH)?;
            // each entry against its direct dependencies' interfaces; their own are checked in turn
            let shallow = (c.dependencies.iter())
                .map(|d| self.entries[d].stand_in())
                .collect();
            let op = c.operation(shallow);
            if !op.is_valid() {
                return Err(CapabilityError::Invalid);
            }
            let (mut again, callees) = skeleton(&op);
            again.dependencies.clone_from(&c.dependencies);
            if callees.len() != c.dependencies.len() || again != *c {
                return Err(CapabilityError::Dependencies(*id));
            }
        }
        Ok(())
    }

    /// How deep the operations below `id` nest, remembering what is known.
    fn level(
        &self,
        id: Id,
        known: &mut BTreeMap<Id, usize>,
        left: usize,
    ) -> Result<usize, CapabilityError> {
        if left == 0 {
            return Err(CapabilityError::TooDeep(id));
        }
        if let Some(n) = known.get(&id) {
            return Ok(*n);
        }
        let mut n = 0;
        for d in &self.entries[&id].dependencies {
            n = n.max(1 + self.level(*d, known, left - 1)?);
        }
        if n >= MAX_DEPTH {
            return Err(CapabilityError::TooDeep(id));
        }
        known.insert(id, n);
        Ok(n)
    }
}

impl Capability {
    /// A valid operation with this one's interface and memory access, for checking its callers.
    fn stand_in(&self) -> Operation {
        // (an entry with no output is refused when it is checked itself)
        let first = self.outputs.first().copied().unwrap_or(Reg(0));
        let read = Action::Instr(match self.memory {
            Memory::ReadOnly | Memory::Window => Instr::Read {
                dst: first,
                addr: Operand::Reg(first),
            },
            Memory::None => Instr::Write {
                target: Target::Reg(first),
                src: Operand::Reg(first),
            },
        });
        Operation {
            graph: ProgramGraph::new(vec![GraphNode {
                action: read,
                control: Control::Always(Some(Next::Halt)),
            }]),
            data: self.data,
            constants: self.constants.clone(),
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
            steps: self.steps,
            memory: self.memory,
        }
    }
}
