//! `qlm-store`: the *store* of the Q-LM compute engine.
//!
//! Working state for exact computation, holding [`qlm_alu::Value`]s:
//! - a **register file** whose size is chosen by the caller (no fixed register architecture);
//!   individual registers can be made read-only (for example, constants supplied as inputs);
//! - **memory**: a map from addresses to values. An address is an integer or a graph-node
//!   reference ([`Address`]), so the same store can hold arrays and graph-attached data. Its
//!   capacity (number of cells) is supplied by the caller.
//!
//! # Semantics
//! - Every register starts holding a value given by the caller; there is no implicit zero.
//! - Reading a memory cell that has never been written is [`StoreError::Unset`]: an absence of
//!   data, distinct from a cell that holds an unknown value (`Value::Unknown`).
//! - Writes are applied in **atomic batches** ([`Store::commit`]): every write in a batch is checked
//!   first, and either all apply or none do. A failed batch leaves the store exactly as it was, so
//!   a wrong learned program cannot corrupt the state it was given.
//! - Within a batch, later writes to the same location win, and reads are not part of a batch (a
//!   step reads first, then commits).
//!
//! This crate contains no instructions, control flow, or programs.

use std::collections::BTreeMap;
use std::fmt;

use qlm_alu::{NodeId, Value};

/// A register index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Reg(pub usize);

/// A memory address: an integer cell index or a graph node.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Address {
    Index(qlm_alu::BigInt),
    Node(NodeId),
}

impl Address {
    /// The address a value denotes, if it can denote one (an integer or a node reference).
    pub fn from_value(v: &Value) -> Option<Address> {
        match v {
            Value::Int(i) => Some(Address::Index(i.clone())),
            Value::Ref(n) => Some(Address::Node(*n)),
            _ => None,
        }
    }
}

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Address::Index(i) => write!(f, "[{i}]"),
            Address::Node(n) => write!(f, "[@{}]", n.0),
        }
    }
}

/// A location a write can target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Location {
    Reg(Reg),
    Mem(Address),
}

/// One write of a batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Write {
    pub to: Location,
    pub value: Value,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreError {
    /// No such register.
    NoRegister { reg: Reg, registers: usize },
    /// The register is read-only.
    ReadOnly { reg: Reg },
    /// A memory cell that has never been written.
    Unset { address: Address },
    /// A value that cannot be an address (only integers and node references can).
    NotAnAddress { value: Value },
    /// The batch would make memory hold more cells than its capacity.
    CapacityExceeded { cells: usize, capacity: usize },
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreError::NoRegister { reg, registers } => write!(
                f,
                "register {} does not exist ({registers} registers)",
                reg.0
            ),
            StoreError::ReadOnly { reg } => write!(f, "register {} is read-only", reg.0),
            StoreError::Unset { address } => {
                write!(f, "memory cell {address} has never been written")
            }
            StoreError::NotAnAddress { value } => write!(f, "{value} cannot be used as an address"),
            StoreError::CapacityExceeded { cells, capacity } => {
                write!(f, "memory would hold {cells} cells, capacity {capacity}")
            }
        }
    }
}

impl std::error::Error for StoreError {}

/// Registers and memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Store {
    regs: Vec<Value>,
    read_only: Vec<bool>,
    mem: BTreeMap<Address, Value>,
    capacity: usize,
}

impl Store {
    /// A store whose registers hold `registers` (their number is the register count), with memory
    /// of at most `capacity` cells, initially empty.
    pub fn new(registers: Vec<Value>, capacity: usize) -> Store {
        let n = registers.len();
        Store {
            regs: registers,
            read_only: vec![false; n],
            mem: BTreeMap::new(),
            capacity,
        }
    }

    /// Makes a register read-only (for inputs such as constants). Returns an error if it does not
    /// exist.
    pub fn protect(&mut self, reg: Reg) -> Result<(), StoreError> {
        self.check_reg(reg)?;
        self.read_only[reg.0] = true;
        Ok(())
    }

    /// Number of registers.
    pub fn registers(&self) -> usize {
        self.regs.len()
    }

    /// Memory capacity in cells.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of memory cells written.
    pub fn cells(&self) -> usize {
        self.mem.len()
    }

    /// Whether a register is read-only.
    pub fn is_read_only(&self, reg: Reg) -> Result<bool, StoreError> {
        self.check_reg(reg)?;
        Ok(self.read_only[reg.0])
    }

    fn check_reg(&self, reg: Reg) -> Result<(), StoreError> {
        if reg.0 < self.regs.len() {
            Ok(())
        } else {
            Err(StoreError::NoRegister {
                reg,
                registers: self.regs.len(),
            })
        }
    }

    /// The value in a register.
    pub fn reg(&self, reg: Reg) -> Result<&Value, StoreError> {
        self.check_reg(reg)?;
        Ok(&self.regs[reg.0])
    }

    /// The value in a memory cell.
    pub fn load(&self, address: &Address) -> Result<&Value, StoreError> {
        self.mem.get(address).ok_or_else(|| StoreError::Unset {
            address: address.clone(),
        })
    }

    /// The value in the memory cell that `value` denotes.
    pub fn load_at(&self, value: &Value) -> Result<&Value, StoreError> {
        let a = Address::from_value(value).ok_or_else(|| StoreError::NotAnAddress {
            value: value.clone(),
        })?;
        self.load(&a)
    }

    /// All registers, in order.
    pub fn register_values(&self) -> &[Value] {
        &self.regs
    }

    /// All written memory cells, in address order.
    pub fn memory(&self) -> impl Iterator<Item = (&Address, &Value)> {
        self.mem.iter()
    }

    /// Applies a batch of writes atomically: all are validated first (register exists and is
    /// writable; resulting cell count within capacity); then all apply, in order. On error the
    /// store is unchanged.
    pub fn commit(&mut self, batch: &[Write]) -> Result<(), StoreError> {
        let mut new_cells = std::collections::BTreeSet::new();
        for w in batch {
            match &w.to {
                Location::Reg(r) => {
                    self.check_reg(*r)?;
                    if self.read_only[r.0] {
                        return Err(StoreError::ReadOnly { reg: *r });
                    }
                }
                Location::Mem(a) => {
                    if !self.mem.contains_key(a) {
                        new_cells.insert(a.clone());
                    }
                }
            }
        }
        let cells = self.mem.len() + new_cells.len();
        if cells > self.capacity {
            return Err(StoreError::CapacityExceeded {
                cells,
                capacity: self.capacity,
            });
        }
        for w in batch {
            match &w.to {
                Location::Reg(r) => self.regs[r.0] = w.value.clone(),
                Location::Mem(a) => {
                    self.mem.insert(a.clone(), w.value.clone());
                }
            }
        }
        Ok(())
    }
}
