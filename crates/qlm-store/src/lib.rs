//! `qlm-store`: the *store* of the Q-LM compute engine.
//!
//! Working state for exact computation, holding [`qlm_alu::Value`]s:
//! - a **register file** whose size is chosen by the caller (no fixed register architecture);
//!   individual registers can be made read-only (for example, constants supplied as inputs);
//! - **memory**: a map from addresses to values. An address is an integer or a graph-node
//!   reference ([`Address`]), so the same store can hold arrays and graph-attached data.
//! - a **capacity** ([`Capacity`]) supplied by the caller: a maximum number of memory cells and a
//!   maximum total size in bits of everything held (register values, memory values and memory
//!   addresses), so arbitrarily large integers or addresses cannot exhaust memory.
//!
//! Size accounting ([`size_bits`]): an integer counts its bit length (at least 1), a rational its
//! numerator plus denominator, a boolean 1, a node reference or unknown 64; an integer address
//! counts its bit length, a node address 64.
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
//! # Views
//! A store may view another's memory read-only, without copying it ([`Store::viewing`]), and the
//! view may be confined to a WINDOW of it ([`Store::viewing_window`], see [`window`]): the cells
//! `base + stride * i` for `0 <= i < len`, read at address `i`, and nothing else.
//!
//! This crate contains no instructions, control flow, or programs.

mod window;

pub use window::Window;

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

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
    /// A write to memory through a read-only view ([`Store::viewing`]).
    ReadOnlyMemory,
    /// A memory cell that has never been written.
    Unset { address: Address },
    /// A value that cannot be an address (only integers and node references can).
    NotAnAddress { value: Value },
    /// A read through a windowed view ([`Store::viewing_window`]) at an address that is not one of
    /// the window's: an index outside `0..len` (at any level of nested windows), or a graph node.
    OutsideWindow { address: Address },
    /// A window whose length is negative.
    WindowLength { len: qlm_alu::BigInt },
    /// The batch would make memory hold more cells than its capacity.
    CapacityExceeded { cells: usize, capacity: usize },
    /// The batch would make the store's total size exceed its bit capacity.
    SizeExceeded { bits: u64, capacity: u64 },
}

/// Capacity of a store, always supplied by the caller (there is no default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capacity {
    /// Maximum number of memory cells.
    pub cells: usize,
    /// Maximum total size in bits of register values, memory values and memory addresses.
    pub bits: u64,
}

/// Accounted size of a value, in bits.
pub fn size_bits(v: &Value) -> u64 {
    match v {
        Value::Int(i) => i.bits().max(1),
        Value::Rat(r) => r.get().numer().bits().max(1) + r.get().denom().bits(),
        Value::Bool(_) => 1,
        Value::Ref(_) | Value::Unknown(_) => 64,
    }
}

/// Accounted size of an address, in bits.
pub fn address_bits(a: &Address) -> u64 {
    match a {
        Address::Index(i) => i.bits().max(1),
        Address::Node(_) => 64,
    }
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreError::NoRegister { reg, registers } => write!(
                f,
                "register {} does not exist ({registers} registers)",
                reg.0
            ),
            StoreError::ReadOnlyMemory => write!(f, "memory is a read-only view"),
            StoreError::ReadOnly { reg } => write!(f, "register {} is read-only", reg.0),
            StoreError::Unset { address } => {
                write!(f, "memory cell {address} has never been written")
            }
            StoreError::NotAnAddress { value } => write!(f, "{value} cannot be used as an address"),
            StoreError::OutsideWindow { address } => {
                write!(f, "memory cell {address} is outside the window")
            }
            StoreError::WindowLength { len } => write!(f, "a window of negative length {len}"),
            StoreError::CapacityExceeded { cells, capacity } => {
                write!(f, "memory would hold {cells} cells, capacity {capacity}")
            }
            StoreError::SizeExceeded { bits, capacity } => {
                write!(f, "store would hold {bits} bits, capacity {capacity}")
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
    /// Shared with the stores that view it; copied only if written while shared.
    mem: Arc<BTreeMap<Address, Value>>,
    /// Whether `mem` is a read-only view of another store's memory (not counted in `bits`).
    view: bool,
    /// The windows a view reads through, outermost first (empty: the whole memory). Counted in
    /// `bits`.
    windows: Vec<Window>,
    capacity: Capacity,
    bits: u64,
}

impl Store {
    /// A store whose registers hold `registers` (their number is the register count), with empty
    /// memory and the given capacity. Fails if the registers alone exceed the bit capacity.
    pub fn new(registers: Vec<Value>, capacity: Capacity) -> Result<Store, StoreError> {
        let bits: u64 = registers.iter().map(size_bits).sum();
        if bits > capacity.bits {
            return Err(StoreError::SizeExceeded {
                bits,
                capacity: capacity.bits,
            });
        }
        let n = registers.len();
        Ok(Store {
            regs: registers,
            read_only: vec![false; n],
            mem: Arc::default(),
            view: false,
            windows: Vec::new(),
            capacity,
            bits,
        })
    }

    /// A store with its own `registers` and a READ-ONLY VIEW of `owner`'s memory: nothing is copied,
    /// a write to memory is [`StoreError::ReadOnlyMemory`], and the viewed memory does not count
    /// towards this store's `bits` (it is the owner's). The view sees what `owner` sees: if `owner`
    /// is itself a windowed view, so is this one, through the same windows (which it holds, and
    /// which count towards its `bits`).
    pub fn viewing(owner: &Store, registers: Vec<Value>, bits: u64) -> Result<Store, StoreError> {
        Store::view_through(owner, owner.windows.clone(), registers, bits)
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

    /// The capacity this store was created with.
    pub fn capacity(&self) -> Capacity {
        self.capacity
    }

    /// Number of memory cells written (for a view: of the memory it shares, whatever its windows).
    pub fn cells(&self) -> usize {
        self.mem.len()
    }

    /// Current accounted size in bits (registers, memory values and memory addresses).
    pub fn size(&self) -> u64 {
        self.bits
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

    /// The value in a memory cell. Through a windowed view, `address` is the window's (see
    /// [`Store::viewing_window`]), and so is the address an error names.
    pub fn load(&self, address: &Address) -> Result<&Value, StoreError> {
        let unset = || StoreError::Unset {
            address: address.clone(),
        };
        if self.windows.is_empty() {
            return self.mem.get(address).ok_or_else(unset);
        }
        self.mem
            .get(&self.owner_address(address)?)
            .ok_or_else(unset)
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

    /// All written memory cells, in address order. For a view this is the memory it SHARES, at the
    /// owner's addresses, whatever its windows: an inspection for the host, not what a read through
    /// the view can reach ([`Store::load`] is).
    pub fn memory(&self) -> impl Iterator<Item = (&Address, &Value)> {
        self.mem.iter()
    }

    /// Applies a batch of writes atomically. Every write is validated first (the register exists
    /// and is writable; the resulting cell count and total size are within capacity); then all
    /// apply, in order, later writes to the same location winning. On error the store is
    /// unchanged.
    pub fn commit(&mut self, batch: &[Write]) -> Result<(), StoreError> {
        // The final value of each location the batch touches.
        let mut regs: BTreeMap<usize, &Value> = BTreeMap::new();
        let mut mem: BTreeMap<&Address, &Value> = BTreeMap::new();
        for w in batch {
            match &w.to {
                Location::Reg(r) => {
                    self.check_reg(*r)?;
                    if self.read_only[r.0] {
                        return Err(StoreError::ReadOnly { reg: *r });
                    }
                    regs.insert(r.0, &w.value);
                }
                Location::Mem(_) if self.view => return Err(StoreError::ReadOnlyMemory),
                Location::Mem(a) => {
                    mem.insert(a, &w.value);
                }
            }
        }
        let new_cells = mem.keys().filter(|a| !self.mem.contains_key(**a)).count();
        let cells = self.mem.len() + new_cells;
        if !self.view && cells > self.capacity.cells {
            return Err(StoreError::CapacityExceeded {
                cells,
                capacity: self.capacity.cells,
            });
        }
        let mut bits = self.bits as i128;
        for (&r, v) in &regs {
            bits += size_bits(v) as i128 - size_bits(&self.regs[r]) as i128;
        }
        for (a, v) in &mem {
            bits += size_bits(v) as i128;
            match self.mem.get(*a) {
                Some(old) => bits -= size_bits(old) as i128,
                None => bits += address_bits(a) as i128,
            }
        }
        let bits = bits as u64;
        if bits > self.capacity.bits {
            return Err(StoreError::SizeExceeded {
                bits,
                capacity: self.capacity.bits,
            });
        }
        for w in batch {
            match &w.to {
                Location::Reg(r) => self.regs[r.0] = w.value.clone(),
                Location::Mem(a) => {
                    Arc::make_mut(&mut self.mem).insert(a.clone(), w.value.clone());
                }
            }
        }
        self.bits = bits;
        debug_assert_eq!(self.bits, self.recount());
        Ok(())
    }

    /// The accounted size recomputed from scratch (for checking the incremental count).
    pub fn recount(&self) -> u64 {
        let own = !self.view;
        self.regs.iter().map(size_bits).sum::<u64>()
            + self.windows.iter().map(Window::bits).sum::<u64>()
            + self
                .mem
                .iter()
                .filter(|_| own)
                .map(|(a, v)| address_bits(a) + size_bits(v))
                .sum::<u64>()
    }
}
