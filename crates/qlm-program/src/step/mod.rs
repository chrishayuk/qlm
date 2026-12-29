//! Executes one instruction at a time over a [`crate::store::Store`], atomically, within
//! a caller-supplied budget, recording a replayable trace.
//!
//! # Instructions
//! The vocabulary is deliberately minimal ([`Instr`]):
//! - `READ dst addr`: register `dst` := memory cell at the address `addr` denotes;
//! - `WRITE target src`: a register, or the memory cell at an address, := `src`;
//! - `APPLY op dst args…`: register `dst` := the ALU applied to `args`;
//! - `HALT`.
//!
//! Operands are registers or literal values. There is no jump, branch or loop: *which* instruction
//! runs next is decided outside this crate (by acquired rules, in a separate component).
//!
//! # Guarantees
//! - **Atomic:** a step reads everything it needs, computes, then commits all its writes in one
//!   store batch. If any part fails (ALU error, unset cell, read-only register, capacity), the
//!   store is unchanged.
//! - **Budgeted:** every step that is executed, successful or not, consumes one unit of the
//!   caller's step budget ([`Budget`]) and is recorded. A step refused because the budget is spent
//!   ([`StepError::BudgetExhausted`]) or the machine has halted ([`StepError::Halted`]) is not
//!   executed: it reads nothing, uses no budget and is not recorded.
//! - **Trace memory:** bounded by the caller's [`Budget::trace_bits`]. Each record's size
//!   ([`record_bits`]) is computed before the step commits; a step that would not fit is refused
//!   ([`StepError::TraceFull`]) without executing, using budget or being recorded. Draining with
//!   [`Machine::take_trace`] frees the space.
//! - **Deterministic:** the same initial state and instructions give the same trace, and the trace
//!   has a canonical text form ([`StepRecord`]'s `Display`).
//!   A projected READ additionally requires the same external memory view.
//! - **Replayable:** [`replay`] re-executes a trace from its initial state and checks every
//!   recorded read, write and outcome.
//!
//! # Text form
//! Registers `r0`, `r1`, …; literal values `#` + the `qlm-alu` canonical value (`#-7/3`, `#@5`);
//! memory targets `[r1]` or `[#12]`. A state snapshot ([`snapshot`]) lists registers then
//! written memory cells in address order. Versioned by [`TEXT_FORMAT`].

mod text;

use std::fmt;

use crate::store::{Address, Location, Reg, Store, StoreError, Write};
use qlm_alu::{Alu, AluError, AluOp, Value};

pub use text::{parse_instr, parse_operand, snapshot, ParseError, ParseLimits};

/// Version of the instruction, trace and snapshot text forms (includes the ALU's value form).
pub const TEXT_FORMAT: &str = "qlm-step/1 (qlm-alu/1)";

/// A register or a literal value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Operand {
    Reg(Reg),
    Lit(Value),
}

/// Where a `WRITE` puts its value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    Reg(Reg),
    /// The memory cell at the address the operand denotes.
    Mem(Operand),
}

/// One instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Instr {
    Read {
        dst: Reg,
        addr: Operand,
    },
    Write {
        target: Target,
        src: Operand,
    },
    Apply {
        op: AluOp,
        dst: Reg,
        args: Vec<Operand>,
    },
    Halt,
}

/// Resource budget of a machine, supplied by the caller (no default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// Steps that may be executed.
    pub steps: u64,
    /// Bits the retained trace may hold ([`record_bits`] per record). A step whose record would
    /// exceed it is refused before it executes. Draining with [`Machine::take_trace`] frees it.
    pub trace_bits: u64,
}

/// Accounted size of a trace record: 64 bits of overhead per record and per site, plus the sizes
/// of every value read or written (as `crate::store::size_bits`) and of every memory address.
pub fn record_bits(reads: &[(Site, Value)], writes: &[Write]) -> u64 {
    let site = |s: &Site| match s {
        Site::Reg(_) => 64,
        Site::Mem(a) => 64 + crate::store::address_bits(a),
    };
    let loc = |l: &Location| match l {
        Location::Reg(_) => 64,
        Location::Mem(a) => 64 + crate::store::address_bits(a),
    };
    64 + reads
        .iter()
        .map(|(s, v)| site(s) + crate::store::size_bits(v))
        .sum::<u64>()
        + writes
            .iter()
            .map(|w| loc(&w.to) + crate::store::size_bits(&w.value))
            .sum::<u64>()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepError {
    Alu(AluError),
    Store(StoreError),
    /// An operand used as an address is not an integer or node reference.
    NotAnAddress(Value),
    /// The step budget is spent.
    BudgetExhausted {
        steps: u64,
    },
    /// The machine has halted; no further steps run.
    Halted,
    /// Recording this step would exceed the trace budget (the step was not executed).
    TraceFull {
        bits: u64,
    },
}

impl fmt::Display for StepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StepError::Alu(e) => write!(f, "alu: {e}"),
            StepError::Store(e) => write!(f, "store: {e}"),
            StepError::NotAnAddress(v) => write!(f, "{v} cannot be used as an address"),
            StepError::BudgetExhausted { steps } => write!(f, "step budget of {steps} spent"),
            StepError::Halted => write!(f, "machine has halted"),
            StepError::TraceFull { bits } => write!(f, "trace budget of {bits} bits full"),
        }
    }
}

impl std::error::Error for StepError {}

impl From<AluError> for StepError {
    fn from(e: AluError) -> StepError {
        StepError::Alu(e)
    }
}

impl From<StoreError> for StepError {
    fn from(e: StoreError) -> StepError {
        StepError::Store(e)
    }
}

/// What a step read: a register, or a memory cell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Site {
    Reg(Reg),
    Mem(Address),
}

/// One executed (or failed) step, as recorded in a trace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepRecord {
    /// 0-based index of the step (counting failed steps).
    pub index: u64,
    pub instr: Instr,
    /// Every value read, in the order read.
    pub reads: Vec<(Site, Value)>,
    /// The writes committed (empty if the step failed or halted).
    pub writes: Vec<Write>,
    /// `None` if the step succeeded, else the error.
    pub error: Option<StepError>,
}

/// A store, an ALU, a budget, and the trace so far.
#[derive(Clone, Debug)]
pub struct Machine {
    store: Store,
    alu: Alu,
    budget: Budget,
    used: u64,
    halted: bool,
    trace: Vec<StepRecord>,
    trace_used: u64,
}

impl Machine {
    pub fn new(store: Store, alu: Alu, budget: Budget) -> Machine {
        Machine {
            store,
            alu,
            budget,
            used: 0,
            halted: false,
            trace: Vec::new(),
            trace_used: 0,
        }
    }

    /// Bits currently held by the retained trace.
    pub fn trace_bits_used(&self) -> u64 {
        self.trace_used
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    pub fn halted(&self) -> bool {
        self.halted
    }

    /// The budget the machine was given.
    pub fn budget(&self) -> Budget {
        self.budget
    }

    /// Steps attempted so far (including failed steps).
    pub fn steps_used(&self) -> u64 {
        self.used
    }

    pub fn trace(&self) -> &[StepRecord] {
        &self.trace
    }

    /// Removes and returns the trace recorded so far (step indices keep counting).
    pub fn take_trace(&mut self) -> Vec<StepRecord> {
        self.trace_used = 0;
        std::mem::take(&mut self.trace)
    }

    /// The ALU this machine applies (and that anything deciding its next instruction should use).
    pub fn alu(&self) -> &Alu {
        &self.alu
    }

    /// Executes one instruction atomically. Returns `Ok(())` on success (including `HALT`).
    pub fn step(&mut self, instr: &Instr) -> Result<(), StepError> {
        self.step_with_read(instr, |store, addr| store.load(addr).cloned())
    }

    /// Execute one instruction with an explicit source for READ. The machine
    /// resolves its address and retains the normal store, trace and step checks.
    /// A projection must be stable for the call. The caller owns the cost of
    /// inspecting it even if the trace is full and no record can be committed.
    /// Replay with the original source via [`replay_with_read`].
    pub fn step_with_read(
        &mut self,
        instr: &Instr,
        load: impl FnOnce(&Store, &Address) -> Result<Value, StoreError>,
    ) -> Result<(), StepError> {
        if self.halted {
            return Err(StepError::Halted);
        }
        if self.used >= self.budget.steps {
            return Err(StepError::BudgetExhausted {
                steps: self.budget.steps,
            });
        }
        let mut reads = Vec::new();
        let planned = self.plan(instr, &mut reads, load);
        // The record's size is known before anything is committed: refuse if it would not fit.
        let need = record_bits(&reads, planned.as_deref().unwrap_or(&[]));
        if self.trace_used + need > self.budget.trace_bits {
            return Err(StepError::TraceFull {
                bits: self.budget.trace_bits,
            });
        }
        let index = self.used;
        self.used += 1;
        let result = planned.and_then(|writes| {
            self.store.commit(&writes)?;
            Ok(writes)
        });
        let (writes, error) = match result {
            Ok(w) => (w, None),
            Err(e) => (Vec::new(), Some(e)),
        };
        if error.is_none() && *instr == Instr::Halt {
            self.halted = true;
        }
        self.trace_used += record_bits(&reads, &writes);
        self.trace.push(StepRecord {
            index,
            instr: instr.clone(),
            reads,
            writes,
            error: error.clone(),
        });
        match error {
            None => Ok(()),
            Some(e) => Err(e),
        }
    }

    fn operand(&self, o: &Operand, reads: &mut Vec<(Site, Value)>) -> Result<Value, StepError> {
        match o {
            Operand::Lit(v) => Ok(v.clone()),
            Operand::Reg(r) => {
                let v = self.store.reg(*r)?.clone();
                reads.push((Site::Reg(*r), v.clone()));
                Ok(v)
            }
        }
    }

    fn address(&self, o: &Operand, reads: &mut Vec<(Site, Value)>) -> Result<Address, StepError> {
        let v = self.operand(o, reads)?;
        Address::from_value(&v).ok_or(StepError::NotAnAddress(v))
    }

    /// Reads and computes, returning the writes to commit. Touches nothing.
    fn plan(
        &self,
        instr: &Instr,
        reads: &mut Vec<(Site, Value)>,
        load: impl FnOnce(&Store, &Address) -> Result<Value, StoreError>,
    ) -> Result<Vec<Write>, StepError> {
        Ok(match instr {
            Instr::Halt => Vec::new(),
            Instr::Read { dst, addr } => {
                let a = self.address(addr, reads)?;
                let v = load(&self.store, &a)?;
                reads.push((Site::Mem(a), v.clone()));
                vec![Write {
                    to: Location::Reg(*dst),
                    value: v,
                }]
            }
            Instr::Write { target, src } => {
                let to = match target {
                    Target::Reg(r) => Location::Reg(*r),
                    Target::Mem(a) => Location::Mem(self.address(a, reads)?),
                };
                vec![Write {
                    to,
                    value: self.operand(src, reads)?,
                }]
            }
            Instr::Apply { op, dst, args } => {
                let vals = args
                    .iter()
                    .map(|a| self.operand(a, reads))
                    .collect::<Result<Vec<_>, _>>()?;
                vec![Write {
                    to: Location::Reg(*dst),
                    value: self.alu.apply(*op, &vals)?,
                }]
            }
        })
    }
}

/// Mismatch found by [`replay`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayMismatch {
    pub index: u64,
    pub expected: String,
    pub got: String,
}

/// Re-executes `trace` from `initial` (with the given ALU and a budget of the trace's length) and
/// checks that every step reads, writes and fails exactly as recorded. Returns the final store.
///
/// `trace` may be a segment that does not start at step 0 (one drained by [`Machine::take_trace`]),
/// with `initial` the store when its first step began: indices are counted from the first record's,
/// and must follow on from it.
pub fn replay(initial: Store, alu: Alu, trace: &[StepRecord]) -> Result<Store, ReplayMismatch> {
    replay_with_read(initial, alu, trace, |store, addr| store.load(addr).cloned())
}

/// [`replay`] with the same independent projection used by
/// [`Machine::step_with_read`]. Never supply answers from the trace itself.
pub fn replay_with_read(
    initial: Store,
    alu: Alu,
    trace: &[StepRecord],
    mut load: impl FnMut(&Store, &Address) -> Result<Value, StoreError>,
) -> Result<Store, ReplayMismatch> {
    let first = trace.first().map_or(0, |r| r.index);
    let mut m = Machine::new(
        initial,
        alu,
        Budget {
            steps: trace.len() as u64,
            trace_bits: u64::MAX,
        },
    );
    for (offset, rec) in trace.iter().enumerate() {
        let mismatch = |why: &str| ReplayMismatch {
            index: rec.index,
            expected: rec.to_string(),
            got: why.to_owned(),
        };
        // An index is the number of steps before this record. There
        // must be room for the step itself in the original machine.
        if first.checked_add(offset as u64) != Some(rec.index) || rec.index == u64::MAX {
            return Err(mismatch("non-contiguous or exhausted step index"));
        }
        let _ = m.step_with_read(&rec.instr, &mut load);
        // A refusal after HALT appends no record. Never compare an older
        // record again, even when it has the requested instruction.
        let got = m
            .trace
            .get_mut(offset)
            .ok_or_else(|| mismatch("no step recorded"))?;
        got.index = rec.index;
        if got != rec {
            return Err(ReplayMismatch {
                index: rec.index,
                expected: rec.to_string(),
                got: got.to_string(),
            });
        }
    }
    Ok(m.store)
}
